"""모방 정책에 더할 보정(residual)을 PPO로 학습한다(모방학습 정책의 강화학습 post-training).

모방 정책이 과제의 앞 단계들을 이미 할 수 있으므로, 성공했을 때만 주는 보상만으로도 학습이 된다.
에피소드의 절반은 시범이 지나간 중간 상태에서 시작한다.
그러면 블록을 쥐고 옮겨서 놓는 뒤쪽 단계도 학습 초기부터 경험한다.

비교 실험을 위해 네 가지를 바꿀 수 있다.
- --imitation을 지정하지 않으면 모방 정책 없이 처음부터 학습한다.
- --reward stages로 하면 사람이 다섯 단계로 설계한 보상을 쓴다.
- --mid-task-states-from scripted_motion으로 하면, 중간 상태를 시범이 아니라
  역기구학으로 미리 만들어 둔 동작에서 얻는다.
  위의 두 옵션과 함께 쓰면 시범을 전혀 쓰지 않는 학습이 된다(starting_states_of_the_pick_task.py).
- --mid-task-start-fraction 0으로 하면 에피소드를 항상 시작 자세에서 시작한다.

    python train_residual_policy_with_ppo.py --scene <장면 json> --motors <모터 json> --imitation <act.pt> \
        --output <결과 폴더> --seed 1
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from act_imitation_policy import ActImitationPolicy, load_imitation_policy
from action_chunk_queue import ActionChunkQueue
from demonstration_selection import collect_states_before_reaching_box, collect_successful_demonstrations
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues, load_the_motors
from normalized_policy import save_policy
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    RealTable,
    RealTablePickEnvironment,
    TableEvaluation,
    build_real_table,
    compute_success_rate,
    load_scene,
    make_evaluation_episodes,
)
from residual_action import ImitationWithResidual, make_residual_policy
from residual_policy_training import (
    REWARD_NAMES,
    STEPS_PER_ROLLOUT,
    SUCCESS_REWARD,
    ResidualPolicyTrainer,
)
from so101_pick_environments import StartingStates
from so101_table_judgment import inner_limits_of_the_box
from starting_states_of_the_pick_task import collect_scripted_motion_states

ENVIRONMENT_COUNT = 256
DEFAULT_TRAINING_STEPS = 10_000_000
UPDATES_BETWEEN_EVALUATIONS = 40
UPDATES_BETWEEN_LOG_LINES = 10
TRAINING_EVALUATION_EPISODES_PER_POSITION = 20
RESIDUAL_POLICY_FILE_NAME = "correction.pt"
TRAINING_LOG_NAME = "training_log.csv"
DEFAULT_MID_TASK_START_FRACTION = 0.5
MID_TASK_STATES_FROM_DEMONSTRATIONS = "demonstrations"
MID_TASK_STATES_FROM_SCRIPTED_MOTION = "scripted_motion"
SCRIPTED_MOTION_ATTEMPTS = 200
SCRIPTED_MOTION_SEED = 5
MILLION = 1_000_000
PERCENT = 100.0


@dataclass(frozen=True)
class TrainingLogRow:
    """갱신 한 번의 기록. 평가를 하지 않은 갱신에서는 마지막 열이 비어 있다."""

    update: int
    environment_steps: int
    elapsed_s: float
    grasped_fraction: float
    lifted_fraction: float
    in_box_fraction: float
    action_standard_deviation: float
    approximate_kl_divergence: float
    evaluation_success_rate: float | None


def save_training_log(log_rows: list[TrainingLogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TrainingLogRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in log_rows:
            writer.writerow(asdict(row))


def print_log_row(row: TrainingLogRow) -> None:
    line = (
        f"  {row.environment_steps / MILLION:5.2f}M 스텝 {row.elapsed_s:6.0f}초 | "
        f"블록을 쥔 환경 {row.grasped_fraction * PERCENT:5.1f}% | "
        f"블록을 든 환경 {row.lifted_fraction * PERCENT:5.1f}% | "
        f"블록이 상자 안에 있는 환경 {row.in_box_fraction * PERCENT:5.1f}%"
    )
    if row.evaluation_success_rate is not None:
        line += f" | 평가 에피소드 100개의 성공률 {row.evaluation_success_rate * PERCENT:5.1f}%"
    print(line, flush=True)


def make_action_chunk_queue(
    imitation_policy: ActImitationPolicy | None, environment_count: int
) -> ActionChunkQueue | None:
    if imitation_policy is None:
        return None
    return ActionChunkQueue(imitation_policy, environment_count)


def collect_mid_task_states(
    source: str, real_table: RealTable, motors: MotorValues, thread_count: int | None
) -> StartingStates:
    """에피소드를 시작할 수 있는 과제의 중간 상태들. 블록이 아직 상자에 들어가지 않은 상태만 모은다."""
    if source == MID_TASK_STATES_FROM_SCRIPTED_MOTION:
        scripted_environment = RealTablePickEnvironment(
            SCRIPTED_MOTION_ATTEMPTS,
            SCRIPTED_MOTION_SEED,
            real_table,
            MotorsOfTheTraining(motors),
            thread_count=thread_count,
        )
        states, scripted_success_rate = collect_scripted_motion_states(scripted_environment)
        text = f"미리 만들어 둔 동작 {SCRIPTED_MOTION_ATTEMPTS}번(성공률 {scripted_success_rate * PERCENT:.0f}%)"
    else:
        demonstrations = collect_successful_demonstrations(real_table.scene, motors, thread_count)
        states = collect_states_before_reaching_box(
            demonstrations, inner_limits_of_the_box(real_table.task_table.box_center_m)
        )
        text = f"시범 {len(demonstrations)}개"
    print(f"에피소드를 시작할 중간 상태 {len(states.states):,}개를 다음에서 얻었습니다: {text}", flush=True)
    return states


def main() -> None:
    parser = argparse.ArgumentParser(description="모방 정책에 더할 보정을 PPO로 학습한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--imitation", type=Path, default=None, help="지정하지 않으면 모방 정책 없이 처음부터 학습한다")
    parser.add_argument("--reward", choices=REWARD_NAMES, default=SUCCESS_REWARD)
    parser.add_argument("--mid-task-start-fraction", type=float, default=DEFAULT_MID_TASK_START_FRACTION)
    parser.add_argument(
        "--mid-task-states-from",
        choices=(MID_TASK_STATES_FROM_DEMONSTRATIONS, MID_TASK_STATES_FROM_SCRIPTED_MOTION),
        default=MID_TASK_STATES_FROM_DEMONSTRATIONS,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="물리 시뮬레이션에 쓸 CPU 스레드의 수")
    parser.add_argument("--device", default="cuda", help="모방 정책을 실행할 장치. 보정 정책은 항상 CPU에서 실행한다")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    imitation_policy = None
    if arguments.imitation is not None:
        imitation_policy = load_imitation_policy(arguments.imitation, arguments.device)
    environment = RealTablePickEnvironment(
        ENVIRONMENT_COUNT,
        arguments.seed,
        real_table,
        MotorsOfTheTraining(motors),
        thread_count=arguments.threads,
    )
    mid_task_start_fraction = arguments.mid_task_start_fraction
    if mid_task_start_fraction > 0.0:
        environment.starting_states = collect_mid_task_states(
            arguments.mid_task_states_from, real_table, motors, arguments.threads
        )
        environment.share_of_the_starts_in_the_middle = mid_task_start_fraction
    residual_policy = make_residual_policy(has_imitation=imitation_policy is not None)
    update_count = arguments.steps // (ENVIRONMENT_COUNT * STEPS_PER_ROLLOUT)
    trainer = ResidualPolicyTrainer(
        residual_policy,
        environment,
        make_action_chunk_queue(imitation_policy, ENVIRONMENT_COUNT),
        arguments.reward,
        update_count,
        arguments.seed,
    )
    episodes = make_evaluation_episodes(
        real_table, AREA_BETWEEN_DEMONSTRATIONS, TRAINING_EVALUATION_EPISODES_PER_POSITION
    )
    evaluation = TableEvaluation(real_table, episodes, motors, arguments.threads)
    evaluated_policy = ImitationWithResidual(
        make_action_chunk_queue(imitation_policy, len(episodes)), residual_policy, len(episodes)
    )

    log_rows: list[TrainingLogRow] = []
    start_time_s = time.monotonic()
    for update in range(1, update_count + 1):
        result, statistics = trainer.update()
        evaluation_success_rate = None
        if update % UPDATES_BETWEEN_EVALUATIONS == 0 or update == update_count:
            evaluation_success_rate = compute_success_rate(evaluation.run(evaluated_policy))
        log_standard_deviation = residual_policy.networks.logarithm_of_the_standard_deviation.detach()
        log_rows.append(
            TrainingLogRow(
                update=update,
                environment_steps=update * trainer.get_steps_per_update(),
                elapsed_s=round(time.monotonic() - start_time_s, 1),
                grasped_fraction=float(numpy.mean(statistics.grasped_fractions)),
                lifted_fraction=float(numpy.mean(statistics.lifted_fractions)),
                in_box_fraction=float(numpy.mean(statistics.in_box_fractions)),
                action_standard_deviation=float(torch.exp(log_standard_deviation).mean()),
                approximate_kl_divergence=result.approximate_divergence,
                evaluation_success_rate=evaluation_success_rate,
            )
        )
        if update % UPDATES_BETWEEN_LOG_LINES == 0 or update == update_count:
            print_log_row(log_rows[-1])
            save_training_log(log_rows, arguments.output / TRAINING_LOG_NAME)
    facts = {
        "seed": arguments.seed,
        "environment_steps": update_count * trainer.get_steps_per_update(),
        "reward": arguments.reward,
        "uses_imitation": imitation_policy is not None,
        "mid_task_start_fraction": mid_task_start_fraction,
        "mid_task_states_from": arguments.mid_task_states_from,
        "elapsed_s": log_rows[-1].elapsed_s,
    }
    save_policy(residual_policy, arguments.output / RESIDUAL_POLICY_FILE_NAME, facts)
    print(f"[보정 정책] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
