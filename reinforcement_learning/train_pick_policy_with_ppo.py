"""블록 집어 넣기를 PPO(ppo.py)로 학습한다.

환경 256개를 한꺼번에 48스텝씩 실행해 경험 12,288개를 모으고, 그 경험으로 신경망을 업데이트하는 일을 반복한다.
에피소드의 절반은 과제의 중간 상태(블록 바로 위, 쥔 상태, 든 상태)에서 시작한다(starting_states_of_the_pick_task.py).
일정한 간격마다 탐색 잡음 없이 과제 환경에서 에피소드 50번을 실행해 성공률을 적는다. 이 에피소드는 항상 처음부터
시작한다.

팔의 모터는 로봇 모델의 값이 기본이다. --motors로 다른 값(실제 팔의 기록에서 찾은 값)을 주고, --motor-spread로
에피소드마다 값을 바꾼다(도메인 랜덤화). 학습 도중의 평가는 중심값의 모터로 한다.

실행: python train_pick_policy_with_ppo.py --output <결과를 저장할 폴더> [--steps 6000000] [--seed 1]
      [--share-of-the-starts-in-the-middle 0.5] [--threads 4]
      [--motors <모터 값의 json>] [--motor-spread 1.0] [--max-delay-physics-steps 8]
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy
import torch
from motors_of_the_so101 import add_motor_arguments, get_requested_motors, make_motor_facts
from ppo import (
    ExperienceBatch,
    PpoSettings,
    RewardScaler,
    compute_advantages_and_returns,
    make_optimizer,
    set_learning_rate,
    update_networks,
)
from so101_pick_environments import NUMBER_OF_JOINTS, OBSERVATION_SIZE, So101PickEnvironments
from so101_pick_policy import (
    NAME_OF_THE_POLICY_FILE,
    PickPolicy,
    PolicyInTheTableEnvironment,
    compute_success_rate,
    make_pick_policy,
    save_policy,
    trials_of_the_evaluation,
)
from starting_states_of_the_pick_task import make_starting_states

ENVIRONMENT_COUNT = 256
STEPS_PER_ROLLOUT = 48
STEPS_PER_UPDATE = ENVIRONMENT_COUNT * STEPS_PER_ROLLOUT
DEFAULT_STEP_COUNT = 6_000_000
DEFAULT_MID_TASK_START_FRACTION = 0.5
STARTING_STATE_ATTEMPT_COUNT = 128
STARTING_STATE_SEED = 5
SETTINGS = PpoSettings(minibatch_count=6, epoch_count=5, entropy_weight=0.002)
EVALUATION_INTERVAL_UPDATES = 40
TRAINING_EVALUATION_EPISODES_PER_POSITION = 10
PRINT_INTERVAL_UPDATES = 10
LOG_FILE_NAME = "training_log.csv"
MILLION = 1_000_000
PERCENT = 100.0


@dataclass
class RolloutRecord:
    """경험을 모으는 동안, 스텝마다 블록을 쥐거나 들거나 상자에 넣은 환경의 비율."""

    grasped_fractions: list[float] = field(default_factory=list)
    lifted_fractions: list[float] = field(default_factory=list)
    in_box_fractions: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class LogRow:
    """업데이트 한 번의 기록. 평가하지 않은 업데이트에서는 마지막 열이 비어 있다."""

    update: int
    environment_steps: int
    elapsed_s: float
    mean_reward: float
    grasped_fraction: float
    lifted_fraction: float
    in_box_fraction: float
    action_standard_deviation: float
    approximate_kl_divergence: float
    evaluation_success_rate: float | None


def make_tensor(values: numpy.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


def collect_experience(
    policy: PickPolicy, environments: So101PickEnvironments, reward_scaler: RewardScaler
) -> tuple[ExperienceBatch, RolloutRecord]:
    """지금의 정책으로 모든 환경을 48스텝 실행해 경험을 모은다."""
    shape = (STEPS_PER_ROLLOUT, ENVIRONMENT_COUNT)
    observations = numpy.zeros((*shape, OBSERVATION_SIZE), dtype=numpy.float32)
    actions = numpy.zeros((*shape, NUMBER_OF_JOINTS), dtype=numpy.float32)
    log_probabilities = numpy.zeros(shape)
    values = numpy.zeros(shape)
    rewards = numpy.zeros(shape)
    is_episode_ended = numpy.zeros(shape, dtype=bool)
    rollout_record = RolloutRecord()
    observation_statistics = policy.observation_statistics
    current_observations = environments.make_observations()
    for step in range(STEPS_PER_ROLLOUT):
        observation_statistics.update(current_observations)
        observations[step] = observation_statistics.normalize(current_observations)
        with torch.no_grad():
            distribution = policy.networks.make_action_distribution(make_tensor(observations[step]))
            sampled_actions = distribution.sample()
            log_probabilities[step] = distribution.log_prob(sampled_actions).sum(dim=1).numpy()
            values[step] = policy.networks.predict_value(make_tensor(observations[step])).numpy()
        actions[step] = sampled_actions.numpy()
        result = environments.step(actions[step])
        rewards[step] = reward_scaler.scale(result.rewards, result.is_episode_ended)
        is_episode_ended[step] = result.is_episode_ended
        if numpy.any(result.is_episode_ended):
            # 시간이 다 되어 끝난 것이므로, 계속했다면 받았을 값(크리틱의 예측)을 마지막 보상에 더한다.
            truncated_final_observations = observation_statistics.normalize(
                result.final_observations[result.is_episode_ended]
            )
            with torch.no_grad():
                next_values = policy.networks.predict_value(make_tensor(truncated_final_observations)).numpy()
            rewards[step, result.is_episode_ended] += SETTINGS.discount * next_values
        rollout_record.grasped_fractions.append(float(result.is_grasped.mean()))
        rollout_record.lifted_fractions.append(float(result.is_lifted.mean()))
        rollout_record.in_box_fractions.append(float(result.is_in_box.mean()))
        rollout_record.rewards.append(float(result.rewards.mean()))
        current_observations = environments.make_observations()
    with torch.no_grad():
        final_values = policy.networks.predict_value(
            make_tensor(observation_statistics.normalize(current_observations))
        ).numpy()
    advantages, returns = compute_advantages_and_returns(rewards, values, final_values, is_episode_ended, SETTINGS)
    experience = ExperienceBatch(
        observations=make_tensor(observations.reshape(STEPS_PER_UPDATE, OBSERVATION_SIZE)),
        actions=make_tensor(actions.reshape(STEPS_PER_UPDATE, NUMBER_OF_JOINTS)),
        log_probabilities=make_tensor(log_probabilities.reshape(STEPS_PER_UPDATE)),
        values=make_tensor(values.reshape(STEPS_PER_UPDATE)),
        advantages=make_tensor(advantages.reshape(STEPS_PER_UPDATE)),
        returns=make_tensor(returns.reshape(STEPS_PER_UPDATE)),
    )
    return experience, rollout_record


def evaluate_success_rate(runner: PolicyInTheTableEnvironment) -> float:
    results = []
    for episode in trials_of_the_evaluation(TRAINING_EVALUATION_EPISODES_PER_POSITION):
        results.append(runner.run(episode))
    return compute_success_rate(results)


def save_log(rows: list[LogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(LogRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_row(row: LogRow) -> None:
    line = (
        f"  {row.environment_steps / MILLION:5.2f}M 스텝 {row.elapsed_s:6.0f}초"
        f" | 블록을 쥔 비율 {row.grasped_fraction * PERCENT:5.1f}% | "
        f"든 비율 {row.lifted_fraction * PERCENT:5.1f}% | 상자에 넣은 비율 {row.in_box_fraction * PERCENT:5.1f}%"
    )
    if row.evaluation_success_rate is not None:
        line += f" | 처음부터 시작한 에피소드 50번의 성공 {row.evaluation_success_rate * PERCENT:5.1f}%"
    print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기를 PPO로 학습한다.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEP_COUNT)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mid-task-start-fraction", type=float, default=DEFAULT_MID_TASK_START_FRACTION)
    parser.add_argument("--threads", type=int, default=None, help="물리를 계산할 CPU 스레드의 수")
    add_motor_arguments(parser)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    # 스레드의 수가 다르면 덧셈의 순서가 달라져서, 같은 시드로도 학습 결과가 달라진다. 어느 PC에서나 1로 한다.
    torch.set_num_threads(1)
    motors = get_requested_motors(arguments)
    environments = So101PickEnvironments(
        ENVIRONMENT_COUNT, arguments.seed, thread_count=arguments.threads, motors=motors
    )
    mid_task_start_fraction = arguments.mid_task_start_fraction
    if mid_task_start_fraction > 0.0:
        starting_states, usable_fraction = make_starting_states(
            STARTING_STATE_ATTEMPT_COUNT, STARTING_STATE_SEED, motors
        )
        environments.starting_states = starting_states
        environments.mid_task_start_fraction = mid_task_start_fraction
        print(
            f"중간 상태 {len(starting_states.states)}개를 만들었습니다. "
            f"미리 정한 동작 {STARTING_STATE_ATTEMPT_COUNT}번의 성공 {usable_fraction * PERCENT:.0f}%",
            flush=True,
        )
    policy = make_pick_policy()
    optimizer = make_optimizer(policy.networks, SETTINGS)
    reward_scaler = RewardScaler(ENVIRONMENT_COUNT, SETTINGS.discount)
    sample_order = torch.Generator()
    sample_order.manual_seed(arguments.seed)
    runner = PolicyInTheTableEnvironment(policy, motors=motors.center)

    rows: list[LogRow] = []
    update_count = arguments.steps // STEPS_PER_UPDATE
    start_time_s = time.monotonic()
    for update in range(1, update_count + 1):
        set_learning_rate(optimizer, SETTINGS.learning_rate * (1.0 - (update - 1) / update_count))
        experience, rollout_record = collect_experience(policy, environments, reward_scaler)
        result = update_networks(policy.networks, optimizer, experience, SETTINGS, sample_order)
        evaluation_success_rate = None
        if update % EVALUATION_INTERVAL_UPDATES == 0 or update == update_count:
            evaluation_success_rate = evaluate_success_rate(runner)
        row = LogRow(
            update=update,
            environment_steps=update * STEPS_PER_UPDATE,
            elapsed_s=round(time.monotonic() - start_time_s, 1),
            mean_reward=float(numpy.mean(rollout_record.rewards)),
            grasped_fraction=float(numpy.mean(rollout_record.grasped_fractions)),
            lifted_fraction=float(numpy.mean(rollout_record.lifted_fractions)),
            in_box_fraction=float(numpy.mean(rollout_record.in_box_fractions)),
            action_standard_deviation=float(torch.exp(policy.networks.log_standard_deviation.detach()).mean()),
            approximate_kl_divergence=result.approximate_kl_divergence,
            evaluation_success_rate=evaluation_success_rate,
        )
        rows.append(row)
        if update % PRINT_INTERVAL_UPDATES == 0 or update == update_count:
            print_row(row)
            save_log(rows, arguments.output / LOG_FILE_NAME)
    training_facts = {
        "seed": arguments.seed,
        "environment_steps": update_count * STEPS_PER_UPDATE,
        "mid_task_start_fraction": mid_task_start_fraction,
        **make_motor_facts(motors),
        "training_time_s": rows[-1].elapsed_s,
    }
    save_policy(policy, arguments.output / NAME_OF_THE_POLICY_FILE, training_facts)
    print(f"[학습] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
