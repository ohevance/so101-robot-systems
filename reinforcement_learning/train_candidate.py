"""에이전트가 쓴 후보(보상과 환경 설정) 하나로 PPO를 학습시키고 평가해서, 다음 후보를 쓰는 데 참고할 숫자를 저장한다.

신경망, PPO의 설정, 평가 방법은 사람이 설계한 보상으로 학습할 때와 같다. 다른 것은 보상과 환경 설정뿐이다.
후보마다 별도의 프로세스에서 실행한다. 후보 하나가 잘못되어도 다른 후보와 실험의 기록에는 영향이 없다.

저장하는 것(--output 폴더):
    policy.pt         학습한 정책
    training_log.csv  업데이트마다의 기록과, 보상의 항마다의 평균
    result.json       에피소드 100개의 평가 결과, 다섯 구간으로 나눈 학습 기록, 실패한 에피소드의 마지막 상태

    python train_candidate.py --candidate <reward.py와 settings.json이 있는 폴더> --scene <장면 json> \
        --motors <모터 json> --output <폴더> --steps 6000000 --seed 1
"""

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from candidate_environment import CandidateEnvironment, load_settings
from candidate_reward import compute_reward_observation, load_reward
from demonstration_selection import collect_states_before_reaching_box, collect_successful_demonstrations
from motors_of_the_so101 import MotorValues, load_the_motors
from normalized_policy import NormalizedPolicy, load_policy, save_policy
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    PROGRESS_IN_BOX,
    EpisodeProgressTracker,
    RealTable,
    TableEvaluation,
    build_real_table,
    compute_success_rate,
    load_scene,
    make_evaluation_episodes,
)
from residual_action import ImitationWithResidual, make_residual_policy
from residual_policy_training import STAGE_REWARD, STEPS_PER_ROLLOUT, ResidualPolicyTrainer
from reward_along_demonstrations import PHASES, classify_phases

REWARD_FILE_NAME = "reward.py"
SETTINGS_FILE_NAME = "settings.json"
POLICY_FILE_NAME = "policy.pt"
TRAINING_LOG_NAME = "training_log.csv"
RESULT_FILE_NAME = "result.json"

ENVIRONMENT_COUNT = 256
DEFAULT_TRAINING_STEPS = 6_000_000
CANDIDATE_EPISODES_PER_POSITION = 20
UPDATES_BETWEEN_LOG_LINES = 20
TRAINING_PHASE_COUNT = 5
MILLION = 1_000_000
PERCENT = 100.0


@dataclass(frozen=True)
class TrainingLogRow:
    """업데이트 한 번의 기록. term_means는 보상의 항마다 한 스텝에 평균 얼마였는지다."""

    environment_steps: int
    elapsed_s: float
    grasped_fraction: float
    lifted_fraction: float
    in_box_fraction: float
    term_means: dict[str, float]


def print_log_row(row: TrainingLogRow) -> None:
    print(
        f"  {row.environment_steps / MILLION:5.2f}M 스텝 {row.elapsed_s:6.0f}초 | "
        f"블록을 쥔 환경 {row.grasped_fraction * PERCENT:5.1f}% | "
        f"들어 올린 환경 {row.lifted_fraction * PERCENT:5.1f}% | "
        f"상자에 넣은 환경 {row.in_box_fraction * PERCENT:5.1f}%",
        flush=True,
    )


def save_training_log(rows: list[TrainingLogRow], path: Path) -> None:
    term_names = list(rows[0].term_means)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["environment_steps", "elapsed_s", "grasped_fraction", "lifted_fraction", "in_box_fraction", *term_names]
        )
        for row in rows:
            term_values = [round(row.term_means[name], 5) for name in term_names]
            fractions = [
                round(fraction, 4) for fraction in (row.grasped_fraction, row.lifted_fraction, row.in_box_fraction)
            ]
            writer.writerow([row.environment_steps, row.elapsed_s, *fractions, *term_values])


def summarize_training_phases(rows: list[TrainingLogRow]) -> list[dict[str, object]]:
    """학습을 다섯 구간으로 나눠, 구간마다의 평균을 계산한다. 에이전트에게는 이 짧은 표를 보여 준다."""
    training_phases = []
    for row_indices in numpy.array_split(numpy.arange(len(rows)), min(TRAINING_PHASE_COUNT, len(rows))):
        phase_rows = [rows[index] for index in row_indices]
        term_means = {}
        for name in phase_rows[0].term_means:
            term_means[name] = float(numpy.mean([row.term_means[name] for row in phase_rows]))
        training_phases.append(
            {
                "environment_steps": phase_rows[-1].environment_steps,
                "grasped_fraction": float(numpy.mean([row.grasped_fraction for row in phase_rows])),
                "lifted_fraction": float(numpy.mean([row.lifted_fraction for row in phase_rows])),
                "in_box_fraction": float(numpy.mean([row.in_box_fraction for row in phase_rows])),
                "terms": term_means,
            }
        )
    return training_phases


def evaluate_candidate_policy(
    real_table: RealTable, motors: MotorValues, policy: NormalizedPolicy
) -> dict[str, object]:
    """에피소드 100개를 평가한다.

    성공률, 실패한 에피소드가 어디까지 진행했는지, 실패한 에피소드가 끝났을 때의 값의 평균과
    그때 머물러 있던 단계를 돌려준다.
    """
    episodes = make_evaluation_episodes(real_table, AREA_BETWEEN_DEMONSTRATIONS, CANDIDATE_EPISODES_PER_POSITION)
    evaluation = TableEvaluation(real_table, episodes, motors)
    last_observations: list[numpy.ndarray] = []

    def keep_last_observations(_: EpisodeProgressTracker) -> None:
        last_observations[:] = [evaluation.environment.observations()]

    results = evaluation.run(ImitationWithResidual(None, policy, len(episodes)), keep_last_observations)
    progress_counts = Counter(result.progress for result in results)
    has_failed = numpy.array([not result.is_success for result in results])
    last_failure_observation = {}
    failure_phase_counts = {}
    if has_failed.any():
        observations = last_observations[0][has_failed]
        zero_actions = numpy.zeros((len(observations), 6))
        box_limits = evaluation.environment.limits_of_the_box
        reward_observation = compute_reward_observation(
            observations, zero_actions, numpy.zeros(len(observations)), box_limits
        )
        for name in (
            "distance_from_the_hand_to_the_block",
            "height_of_the_block_above_the_desk",
            "distance_from_the_block_to_above_the_box",
            "how_open_the_jaws_are",
            "block_is_between_the_walls_of_the_box",
        ):
            last_failure_observation[name] = round(float(getattr(reward_observation, name).mean()), 3)
        for phase_index, count in sorted(Counter(classify_phases(reward_observation).tolist()).items()):
            failure_phase_counts[PHASES[phase_index]] = count
    durations_s = [result.duration_s for result in results if result.is_success]
    median_duration_s = None
    if durations_s:
        median_duration_s = float(numpy.median(durations_s))
    failure_counts = {progress: count for progress, count in progress_counts.items() if progress != PROGRESS_IN_BOX}
    return {
        "episodes": len(results),
        "success_rate": compute_success_rate(results),
        "median_success_duration_s": median_duration_s,
        "failure_counts": failure_counts,
        "last_failure_observation": last_failure_observation,
        "failure_phase_counts": failure_phase_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 쓴 후보 하나로 PPO를 학습시킨다.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="물리 계산에 쓸 CPU 스레드 수")
    parser.add_argument("--start-from", type=Path, default=None, help="이 정책(policy.pt)에서 시작해 추가로 학습한다")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    environment = CandidateEnvironment(
        ENVIRONMENT_COUNT,
        arguments.seed,
        real_table,
        motors,
        load_reward(arguments.candidate / REWARD_FILE_NAME),
        load_settings(arguments.candidate / SETTINGS_FILE_NAME),
        arguments.threads,
    )
    demonstrations = collect_successful_demonstrations(real_table.scene, motors, arguments.threads)
    environment.set_mid_task_start_states(
        collect_states_before_reaching_box(demonstrations, environment.limits_of_the_box)
    )
    policy = make_residual_policy(has_imitation=False)
    if arguments.start_from is not None:
        policy, _ = load_policy(arguments.start_from)
    update_count = arguments.steps // (ENVIRONMENT_COUNT * STEPS_PER_ROLLOUT)
    trainer = ResidualPolicyTrainer(policy, environment, None, STAGE_REWARD, update_count, arguments.seed)

    rows: list[TrainingLogRow] = []
    start_time_s = time.monotonic()
    for update in range(1, update_count + 1):
        environment.set_training_progress(training_progress=(update - 1) / update_count)
        _, rollout_statistics = trainer.update()
        rows.append(
            TrainingLogRow(
                environment_steps=update * trainer.get_steps_per_update(),
                elapsed_s=round(time.monotonic() - start_time_s, 1),
                grasped_fraction=float(numpy.mean(rollout_statistics.grasped_fractions)),
                lifted_fraction=float(numpy.mean(rollout_statistics.lifted_fractions)),
                in_box_fraction=float(numpy.mean(rollout_statistics.in_box_fractions)),
                term_means=environment.take_term_means(),
            )
        )
        if update % UPDATES_BETWEEN_LOG_LINES == 0 or update == update_count:
            print_log_row(rows[-1])
            save_training_log(rows, arguments.output / TRAINING_LOG_NAME)
    result = evaluate_candidate_policy(real_table, motors, policy)
    result["seed"] = arguments.seed
    result["environment_steps"] = rows[-1].environment_steps
    result["training_duration_s"] = rows[-1].elapsed_s
    result["training_phases"] = summarize_training_phases(rows)
    save_policy(
        policy,
        arguments.output / POLICY_FILE_NAME,
        {"seed": arguments.seed, "environment_steps": rows[-1].environment_steps},
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (arguments.output / RESULT_FILE_NAME).write_text(text + "\n", encoding="utf-8")
    print(f"[후보] 에피소드 {result['episodes']}개 가운데 {result['success_rate'] * PERCENT:.0f}% 성공", flush=True)


if __name__ == "__main__":
    main()
