"""손의 정책들을 같은 시작 상태에서 에피소드 1,024개씩 실행해서, 돌린 바퀴 수와 떨어뜨린 비율을 평가한다.

비교하는 것: 가만히 있는 손(처음 자세를 유지), 무작위로 움직이는 손, 학습한 정책들. 에피소드 하나는 25초(500스텝)다.
모든 정책을 세 조건에서 실행한다.
  - 원래 모델.
  - 물리 계산의 시간 간격을 절반으로: 모델은 그대로 두고 시간 간격만 줄인다. 학습한 동작이 시뮬레이션의 계산 오차를
    이용한 것인지 구분한다. 정육면체를 실제로 밀어서 돌리는 손이면 결과가 달라지지 않는다.
  - 값을 바꾼 모델: 마찰과 무게와 모터의 값을 에피소드마다 바꾼다. 범위는 학습할 때와 같다.

합격 기준은 학습하기 전에 정했고, 두 손에 똑같이 적용한다. 앞의 두 조건에서 모두 만족해야 통과다.
  1. 떨어뜨린 비율이 10% 이하다.
  2. 25초 동안 돌린 바퀴 수의 중앙값이 2바퀴 이상이다.
     한 바퀴를 넘게 돌리려면, 손가락을 떼었다가 다시 대는 동작을 반복해야 한다.

실행: python evaluate_cube_rotation_policies.py --hand <leap 또는 allex> --policies <정책 폴더> [...]
      --output-directory <폴더>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy
from cube_rotation_environment import CONTROL_PERIOD_S, EPISODE_LENGTH_STEPS, ParallelCubeRotationEnvironment
from hand_options import add_hand_options, load_selected_hand
from hand_policy import POLICY_FILE_NAME, load_policy
from rotation_hand import RotationHand

STILL_HAND_NAME = "still hand"
RANDOM_HAND_NAME = "random hand"
CONDITION_NOMINAL = "as it is"
CONDITION_FINER_PHYSICS = "finer physics"
CONDITION_RANDOMIZED = "randomized"
CONDITION_LABELS = {
    CONDITION_NOMINAL: "원래 모델",
    CONDITION_FINER_PHYSICS: "물리 계산의 시간 간격을 절반으로",
    CONDITION_RANDOMIZED: "값을 바꾼 모델",
}
CONDITION_RANDOMIZATION_SCALES = {CONDITION_NOMINAL: 0.0, CONDITION_FINER_PHYSICS: 0.0, CONDITION_RANDOMIZED: 1.0}
JUDGED_CONDITIONS = (CONDITION_NOMINAL, CONDITION_FINER_PHYSICS)
EPISODE_DURATION_S = EPISODE_LENGTH_STEPS * CONTROL_PERIOD_S
MAX_DROP_RATE = 0.10
MIN_REVOLUTIONS = 2.0
DEFAULT_EPISODE_COUNT = 1024
RECORDED_EPISODE_COUNT = 8
INITIAL_STATE_SEED = 20261230
RANDOM_HAND_SEED = 7
RESULTS_TABLE_NAME = "hand_policies.csv"
EPISODE_TABLE_NAME = "hand_trials.csv"
MOTIONS_FILE_NAME = "movements_for_the_video.npz"
PERCENT = 100.0

ActionFunction = Callable[[numpy.ndarray], numpy.ndarray]


@dataclass(frozen=True)
class PolicyResultRow:
    policy: str
    condition: str
    episode_count: int
    drop_rate: float
    median_revolutions: float
    revolutions_percentile_10: float
    revolutions_percentile_90: float
    meets_criteria: bool


@dataclass(frozen=True)
class EpisodeResults:
    """에피소드마다의 결과와, 영상에 쓸 처음 몇 에피소드의 움직임."""

    revolutions: numpy.ndarray
    episode_durations_s: numpy.ndarray
    is_dropped: numpy.ndarray
    motions: numpy.ndarray


class StillHandPolicy:
    def __init__(self, motor_count: int) -> None:
        self.motor_count = motor_count

    def __call__(self, observations: numpy.ndarray) -> numpy.ndarray:
        return numpy.zeros((len(observations), self.motor_count))


class RandomHandPolicy:
    def __init__(self, motor_count: int) -> None:
        self.motor_count = motor_count
        self.random_generator = numpy.random.default_rng(RANDOM_HAND_SEED)

    def __call__(self, observations: numpy.ndarray) -> numpy.ndarray:
        return self.random_generator.uniform(-1.0, 1.0, (len(observations), self.motor_count))


def run_episodes(
    hand: RotationHand, action_function: ActionFunction, condition: str, episode_count: int
) -> EpisodeResults:
    """모든 에피소드를 끝까지 실행한다. 떨어뜨린 뒤에 돈 것은 세지 않는다."""
    if condition == CONDITION_FINER_PHYSICS:
        hand = replace(hand, physics_timestep_s=hand.physics_timestep_s / 2)
    environment = ParallelCubeRotationEnvironment(
        hand,
        episode_count,
        INITIAL_STATE_SEED,
        randomization_scale=CONDITION_RANDOMIZATION_SCALES[condition],
    )
    is_holding = numpy.ones(episode_count, dtype=bool)
    revolutions = numpy.zeros(episode_count)
    held_steps = numpy.zeros(episode_count, dtype=numpy.int64)
    motions = []
    for _ in range(EPISODE_LENGTH_STEPS):
        step_result = environment.step(action_function(environment.build_observations()))
        revolutions[is_holding] = step_result.revolutions[is_holding]
        held_steps += is_holding
        is_holding &= ~step_result.is_dropped
        motions.append(environment.states[:RECORDED_EPISODE_COUNT, environment.qpos_columns])
    return EpisodeResults(revolutions, held_steps * CONTROL_PERIOD_S, ~is_holding, numpy.array(motions))


def make_result_row(policy: str, condition: str, episode_results: EpisodeResults) -> PolicyResultRow:
    drop_rate = float(episode_results.is_dropped.mean())
    median_revolutions = float(numpy.median(episode_results.revolutions))
    return PolicyResultRow(
        policy=policy,
        condition=condition,
        episode_count=len(episode_results.revolutions),
        drop_rate=round(drop_rate, 4),
        median_revolutions=round(median_revolutions, 3),
        revolutions_percentile_10=round(float(numpy.percentile(episode_results.revolutions, 10)), 3),
        revolutions_percentile_90=round(float(numpy.percentile(episode_results.revolutions, 90)), 3),
        meets_criteria=drop_rate <= MAX_DROP_RATE and median_revolutions >= MIN_REVOLUTIONS,
    )


def print_result_row(row: PolicyResultRow) -> None:
    print(
        f"  [{CONDITION_LABELS[row.condition]}] {row.policy}: {EPISODE_DURATION_S:.0f}초에 돌린 바퀴 수의 "
        f"중앙값 {row.median_revolutions:.2f}(10~90%: {row.revolutions_percentile_10:.2f}~"
        f"{row.revolutions_percentile_90:.2f}), 떨어뜨린 비율 {row.drop_rate * PERCENT:.1f}%",
        flush=True,
    )


def save_rows_as_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def make_episode_rows(policy: str, condition: str, episode_results: EpisodeResults) -> list[dict[str, object]]:
    return [
        {
            "policy": policy,
            "condition": condition,
            "episode_index": episode_index,
            "revolutions": round(float(revolutions), 4),
            "episode_duration_s": round(float(duration_s), 2),
            "is_dropped": bool(is_dropped),
        }
        for episode_index, (revolutions, duration_s, is_dropped) in enumerate(
            zip(
                episode_results.revolutions,
                episode_results.episode_durations_s,
                episode_results.is_dropped,
                strict=True,
            )
        )
    ]


def find_passing_policies(rows: list[PolicyResultRow]) -> list[str]:
    """합격 여부를 판정하는 두 조건에서 모두 기준을 통과한 정책들을 찾는다."""
    names = []
    for name in dict.fromkeys(row.policy for row in rows):
        judged_results = [
            row.meets_criteria for row in rows if row.policy == name and row.condition in JUDGED_CONDITIONS
        ]
        if all(judged_results):
            names.append(name)
    return names


def print_verdicts(rows: list[PolicyResultRow]) -> None:
    print(
        "[판정] 원래 모델에서도, 물리 계산의 시간 간격을 절반으로 줄여도, 돌린 바퀴 수의 중앙값이 "
        f"{MIN_REVOLUTIONS:.0f}바퀴 이상이고 떨어뜨린 비율이 {MAX_DROP_RATE * PERCENT:.0f}% 이하이면 통과"
    )
    passing_policies = find_passing_policies(rows)
    for name in dict.fromkeys(row.policy for row in rows):
        if name in (STILL_HAND_NAME, RANDOM_HAND_NAME):
            continue
        verdict = "기준에 못 미침"
        if name in passing_policies:
            verdict = "통과"
        print(f"  {name}: {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="손의 정책들이 정육면체를 얼마나 돌리는지 평가한다.")
    add_hand_options(parser)
    parser.add_argument("--policies", type=Path, nargs="*", default=[], help="정책 폴더들")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODE_COUNT)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    hand = load_selected_hand(arguments)
    action_functions: dict[str, ActionFunction] = {
        STILL_HAND_NAME: StillHandPolicy(hand.motor_count),
        RANDOM_HAND_NAME: RandomHandPolicy(hand.motor_count),
    }
    for directory in arguments.policies:
        action_functions[directory.name] = load_policy(directory / POLICY_FILE_NAME).compute_actions
    rows = []
    episode_rows = []
    motions = {}
    for condition in CONDITION_LABELS:
        for name, action_function in action_functions.items():
            episode_results = run_episodes(hand, action_function, condition, arguments.episodes)
            rows.append(make_result_row(name, condition, episode_results))
            print_result_row(rows[-1])
            episode_rows += make_episode_rows(name, condition, episode_results)
            if condition == CONDITION_NOMINAL:
                motions[name] = episode_results.motions
    print_verdicts(rows)
    save_rows_as_csv([asdict(row) for row in rows], arguments.output_directory / RESULTS_TABLE_NAME)
    save_rows_as_csv(episode_rows, arguments.output_directory / EPISODE_TABLE_NAME)
    numpy.savez_compressed(arguments.output_directory / MOTIONS_FILE_NAME, **motions)


if __name__ == "__main__":
    main()
