"""실제 책상에 맞춘 시뮬레이션에서, 시범으로 학습한 정책들을 같은 평가 에피소드로 비교한다.

평가 에피소드는 두 구역에서 300개씩이다. near는 시범에서 블록이 놓여 있던 위치의 바로 주변(1cm, 15도 이내)이고,
wide는 시범의 위치들 사이(방향은 무작위)다. wide에는 시범에 없던 위치와 방향이 많다.

비교하는 방법은 여섯 가지다. 아래의 이름을 결과 표에 그대로 쓴다.
- replay: 블록이 가장 가까이 있던 시범의 명령을 그대로 재생한다. 학습한 것이 없는 비교 기준이다.
- imitation: 시범을 모방하도록 학습한 정책(ACT).
- corrected: imitation의 출력에 강화학습으로 학습한 보정을 더한 정책. 보상은 성공했을 때만 준다.
- follower: 시범을 따라갈수록 많이 받는 보상으로 학습한 정책. 블록이 가장 가까이 있던 시범을 기준 동작으로 쓴다.
- scratch_success: corrected에서 모방 정책만 뺀 것. 보상도 같고,
  에피소드의 절반을 시범의 중간 상태에서 시작하는 것도 같다.
- scratch_stages: 시범을 전혀 쓰지 않고, 사람이 다섯 단계로 설계한 보상으로 학습한 정책.
  에피소드의 절반을 과제의 중간 상태에서
  시작하고, 그 상태는 역기구학으로 미리 만들어 둔 동작에서 얻는다.

정책 폴더의 구조:
    <정책 폴더>/imitation/seed_1/act.pt
    <정책 폴더>/corrected/seed_1/correction.pt   (seed_1의 imitation에 더하는 보정)
    <정책 폴더>/follower/seed_1/follower.pt
    <정책 폴더>/scratch_success/seed_1/correction.pt
    <정책 폴더>/scratch_stages/seed_1/correction.pt

    python evaluate_policies_on_real_table.py --scene <장면 json> --motors <모터 json> \
        --policies <정책 폴더> --output <결과 폴더>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
from act_imitation_policy import ActImitationPolicy, load_imitation_policy
from action_chunk_queue import ActionChunkQueue
from demonstration_replay import (
    DemonstrationReplayer,
    compute_actions_toward,
    load_real_arm_demonstrations,
)
from demonstration_selection import collect_successful_demonstrations
from demonstration_tracking_environment import (
    ReferenceMotions,
    TrackingPolicyOnNearestReference,
    build_reference_motions,
)
from motors_of_the_so101 import MotorValues, load_the_motors
from normalized_policy import NormalizedPolicy, load_policy
from real_table_environment import (
    BLOCK_POSITION_COUNT,
    EPISODES_PER_POSITION,
    EVALUATION_AREAS,
    MIN_SUCCESS_RATE,
    MIN_SUCCESS_RATE_PER_POSITION,
    EvaluatedPolicy,
    EvaluationEpisode,
    EvaluationEpisodeResult,
    RealTable,
    TableEvaluation,
    build_real_table,
    compute_success_rate,
    compute_success_rate_per_position,
    load_scene,
    make_evaluation_episodes,
    meets_criteria,
)
from residual_action import ImitationWithResidual
from train_act_on_demonstrations import IMITATION_FILE_NAME
from train_residual_policy_with_ppo import RESIDUAL_POLICY_FILE_NAME
from train_tracking_policy_with_ppo import TRACKING_POLICY_FILE_NAME

REPLAY_NAME = "replay"
IMITATION_POLICY_NAME = "imitation"
RESIDUAL_POLICY_NAME = "corrected"
TRACKING_POLICY_NAME = "follower"
FROM_SCRATCH_POLICY_NAMES = ("scratch_success", "scratch_stages")
SUMMARY_CSV_NAME = "policies_on_the_real_desk.csv"
EPISODE_CSV_NAME = "trials_on_the_real_desk.csv"
PERCENT = 100.0


@dataclass(frozen=True)
class SummaryRow:
    """정책 하나를 한 구역에서 평가한 결과. 비율은 0에서 1 사이의 값이다."""

    area: str
    policy: str
    seed: int
    episodes: int
    success_rate: float
    min_success_rate_per_position: float
    median_success_duration_s: float
    never_grasped: int
    grasped_not_lifted: int
    lifted_not_in_box: int
    meets_criteria: bool


class NearestDemonstrationReplay(EvaluatedPolicy):
    """에피소드마다, 블록이 가장 가까이 있던 시범의 명령을 처음부터 그대로 재생한다."""

    def __init__(self, real_table: RealTable, episodes: list[EvaluationEpisode], motors: MotorValues) -> None:
        replayer = DemonstrationReplayer(load_real_arm_demonstrations(), motors, thread_count=1)
        targets, _ = replayer.get_recorded_targets(real_table.scene)
        block_centers = numpy.array(
            [(block_pose.forward_m, block_pose.left_m) for block_pose in real_table.block_poses]
        )
        nearest_indices = []
        for episode in episodes:
            distances = numpy.linalg.norm(
                block_centers - (episode.block_pose.forward_m, episode.block_pose.left_m), axis=1
            )
            nearest_indices.append(int(numpy.argmin(distances)))
        self.targets = targets[:, nearest_indices]
        self.step_index = 0

    def reset(self, is_resetting: numpy.ndarray) -> None:
        if not is_resetting.all():
            raise ValueError("시범의 재생은 모든 에피소드를 동시에 시작할 때만 쓸 수 있습니다.")
        self.step_index = 0

    def select_actions(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        del observations
        targets = self.targets[min(self.step_index, len(self.targets) - 1)]
        self.step_index += 1
        return compute_actions_toward(targets, current_targets)


def find_seeds(directory: Path, file_name: str) -> list[int]:
    seeds = []
    for path in directory.glob(f"seed_*/{file_name}"):
        seeds.append(int(path.parent.name.removeprefix("seed_")))
    return sorted(seeds)


def summarize_results(area: str, policy_name: str, seed: int, results: list[EvaluationEpisodeResult]) -> SummaryRow:
    success_durations_s = [result.duration_s for result in results if result.is_success]
    median_duration_s = 0.0
    if success_durations_s:
        median_duration_s = float(numpy.median(success_durations_s))
    progress_labels = [result.progress for result in results]
    return SummaryRow(
        area=area,
        policy=policy_name,
        seed=seed,
        episodes=len(results),
        success_rate=round(compute_success_rate(results), 4),
        min_success_rate_per_position=round(min(compute_success_rate_per_position(results).values()), 4),
        median_success_duration_s=round(median_duration_s, 2),
        never_grasped=progress_labels.count("never grasped"),
        grasped_not_lifted=progress_labels.count("grasped, never lifted"),
        lifted_not_in_box=progress_labels.count("lifted, not in the box"),
        meets_criteria=meets_criteria(results),
    )


# 평가 에피소드들을 받아, 그 에피소드들을 실행할 정책을 만드는 함수.
PolicyFactory = Callable[[list[EvaluationEpisode]], EvaluatedPolicy]


class PolicyComparison:
    """정책들을 두 구역에서 차례로 평가하고 결과를 표로 모은다."""

    def __init__(
        self, real_table: RealTable, motors: MotorValues, episodes_per_position: int, thread_count: int | None
    ) -> None:
        self.evaluations = {}
        for area in EVALUATION_AREAS:
            episodes = make_evaluation_episodes(real_table, area, episodes_per_position)
            self.evaluations[area] = TableEvaluation(real_table, episodes, motors, thread_count)
        self.summary_rows: list[SummaryRow] = []
        self.episode_rows: list[dict[str, object]] = []

    def add(self, policy_name: str, seed: int, create_policy: PolicyFactory) -> None:
        for area, evaluation in self.evaluations.items():
            results = evaluation.run(create_policy(evaluation.episodes))
            row = summarize_results(area, policy_name, seed, results)
            self.summary_rows.append(row)
            for result in results:
                self.episode_rows.append({"area": area, "policy": policy_name, "seed": seed, **asdict(result)})
            print(
                f"  {area} | {policy_name} 시드 {seed}: 성공률 {row.success_rate * PERCENT:.1f}% | "
                f"성공률이 가장 낮은 위치 "
                f"{row.min_success_rate_per_position * PERCENT:.0f}% | "
                f"성공까지 걸린 시간의 중앙값 {row.median_success_duration_s:.1f}초",
                flush=True,
            )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_rows_as_csv([asdict(row) for row in self.summary_rows], directory / SUMMARY_CSV_NAME)
        save_rows_as_csv(self.episode_rows, directory / EPISODE_CSV_NAME)


def save_rows_as_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_imitation_policies(directory: Path, device: str) -> dict[int, ActImitationPolicy]:
    imitation_policies = {}
    for seed in find_seeds(directory / IMITATION_POLICY_NAME, IMITATION_FILE_NAME):
        path = directory / IMITATION_POLICY_NAME / f"seed_{seed}" / IMITATION_FILE_NAME
        imitation_policies[seed] = load_imitation_policy(path, device)
    return imitation_policies


def make_imitation_policy_factory(
    imitation_policy: ActImitationPolicy | None, residual_policy: NormalizedPolicy | None
) -> PolicyFactory:
    def create_policy(episodes: list[EvaluationEpisode]) -> EvaluatedPolicy:
        chunk_queue = None
        if imitation_policy is not None:
            chunk_queue = ActionChunkQueue(imitation_policy, len(episodes))
        return ImitationWithResidual(chunk_queue, residual_policy, len(episodes))

    return create_policy


def make_replay_policy_factory(real_table: RealTable, motors: MotorValues) -> PolicyFactory:
    def create_policy(episodes: list[EvaluationEpisode]) -> EvaluatedPolicy:
        return NearestDemonstrationReplay(real_table, episodes, motors)

    return create_policy


def make_tracking_policy_factory(policy: NormalizedPolicy, references: ReferenceMotions) -> PolicyFactory:
    def create_policy(episodes: list[EvaluationEpisode]) -> EvaluatedPolicy:
        block_positions = numpy.array(
            [(episode.block_pose.forward_m, episode.block_pose.left_m) for episode in episodes]
        )
        return TrackingPolicyOnNearestReference(policy, references, block_positions)

    return create_policy


def add_tracking_policies(
    comparison: PolicyComparison, directory: Path, real_table: RealTable, motors: MotorValues
) -> None:
    seeds = find_seeds(directory, TRACKING_POLICY_FILE_NAME)
    if not seeds:
        return
    references = build_reference_motions(collect_successful_demonstrations(real_table.scene, motors))
    for seed in seeds:
        policy, _ = load_policy(directory / f"seed_{seed}" / TRACKING_POLICY_FILE_NAME)
        comparison.add(TRACKING_POLICY_NAME, seed, make_tracking_policy_factory(policy, references))


def load_residual_policies(directory: Path) -> dict[int, NormalizedPolicy]:
    residual_policies = {}
    for seed in find_seeds(directory, RESIDUAL_POLICY_FILE_NAME):
        residual_policies[seed], _ = load_policy(directory / f"seed_{seed}" / RESIDUAL_POLICY_FILE_NAME)
    return residual_policies


def main() -> None:
    parser = argparse.ArgumentParser(description="시범으로 학습한 정책들을 같은 평가 에피소드로 비교한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes-per-position", type=int, default=EPISODES_PER_POSITION)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    comparison = PolicyComparison(real_table, motors, arguments.episodes_per_position, arguments.threads)
    print(
        f"두 구역(near, wide)에서 에피소드 {arguments.episodes_per_position * BLOCK_POSITION_COUNT}개씩 평가합니다. "
        f"합격 기준: 전체 성공률 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상, "
        f"위치마다 성공률 {MIN_SUCCESS_RATE_PER_POSITION * PERCENT:.0f}% 이상",
        flush=True,
    )
    comparison.add(REPLAY_NAME, 0, make_replay_policy_factory(real_table, motors))
    imitation_policies = load_imitation_policies(arguments.policies, arguments.device)
    for seed, imitation_policy in imitation_policies.items():
        comparison.add(IMITATION_POLICY_NAME, seed, make_imitation_policy_factory(imitation_policy, None))
    for seed, residual_policy in load_residual_policies(arguments.policies / RESIDUAL_POLICY_NAME).items():
        comparison.add(
            RESIDUAL_POLICY_NAME, seed, make_imitation_policy_factory(imitation_policies[seed], residual_policy)
        )
    add_tracking_policies(comparison, arguments.policies / TRACKING_POLICY_NAME, real_table, motors)
    for policy_name in FROM_SCRATCH_POLICY_NAMES:
        for seed, residual_policy in load_residual_policies(arguments.policies / policy_name).items():
            comparison.add(policy_name, seed, make_imitation_policy_factory(None, residual_policy))
    comparison.save(arguments.output)
    print(f"[정책 비교] 저장: {arguments.output}")


if __name__ == "__main__":
    main()
