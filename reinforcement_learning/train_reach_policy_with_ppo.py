"""팔 뻗기(so101_reach_environment.py)를 PPO(ppo.py)로 학습한다.

환경 8개를 순서대로 실행해 경험을 모으고(한 번에 8개 x 256스텝 = 2,048스텝), 그 경험으로 신경망을 업데이트하는 일을
반복한다. 경험을 모을 때마다 학습 기록 표(training_log.csv)에 한 줄씩 적고, 일정한 간격마다 탐색 잡음 없이 평가한
오차도 적는다.
끝나면 정책을 파일(policy.pt)로 저장한다.

설정값(하이퍼파라미터)은 --setting 이름=값 으로 바꾼다. 이름은 ppo.py의 PpoSettings에 있다.
과제(보상, 명령, 관측, 목표의 범위)는 --task 이름=값 으로 바꾼다. 이름은 so101_reach_environment.py의
ReachTaskSettings에 있다. 무엇을 바꿔도 평가의 목표와 합격 기준은 같다.

실제 팔에서 쓸 정책은 --motors로 실제 팔의 기록에서 찾은 모터 값을 주고, --motor-spread로 에피소드마다 값을 바꾸고,
--task is_joint_measurement_realistic=true로 실제 팔에서 읽을 수 있는 값만 쓰게 한다.
--task is_gap_keeping_enabled=true를 더하면 안전 장치에서 틈을 지키는 부분을 켠 채로 학습한다.
학습 도중의 평가는 중심값의 모터로 한다.

실행: python train_reach_policy_with_ppo.py --output <결과를 저장할 폴더> [--steps 1000000] [--seed 1]
      [--setting discount=0.9] [--task nearness_weight=0]
      [--motors <모터 값의 json>] [--motor-spread 1.0] [--max-delay-physics-steps 8]
"""

import argparse
import csv
import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import torch
from command_line_settings import (
    add_settings_argument,
    add_task_argument,
    apply_setting_changes,
    describe_settings,
    make_settings_record,
    save_settings_records,
)
from motors_of_the_so101 import (
    ROBOT_FILE_TRAINING_MOTORS,
    TrainingMotors,
    add_motor_arguments,
    get_requested_motors,
    make_motor_facts,
)
from ppo import (
    ExperienceBatch,
    PpoSettings,
    RewardScaler,
    UpdateResult,
    compute_advantages_and_returns,
    make_optimizer,
    set_learning_rate,
    update_networks,
)
from so101_reach_environment import (
    DEFAULT_TASK,
    FULL_TARGET_RANGE_FRACTION,
    INITIAL_TARGET_RANGE_FRACTION,
    REACHING_JOINT_COUNT,
    ReachTaskSettings,
    So101ReachEnvironment,
    observation_size,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    ReachPolicy,
    evaluate_without_noise,
    make_reach_environment,
    make_reach_policy,
    save_policy,
    summarize_results,
)

ENVIRONMENT_COUNT = 8
STEPS_PER_ROLLOUT = 256
STEPS_PER_UPDATE = ENVIRONMENT_COUNT * STEPS_PER_ROLLOUT
DEFAULT_STEP_COUNT = 1_000_000
DEFAULT_SEED = 1
# PyTorch가 계산에 쓰는 스레드의 수. 스레드의 수가 다르면 덧셈의 순서가 달라져서, 같은 시드로도 학습 결과가 달라진다.
# 어느 PC에서나 같은 조건으로 학습하도록 1로 정한다.
TORCH_THREAD_COUNT = 1
EVALUATION_INTERVAL_UPDATES = 10
TRAINING_EVALUATION_EPISODE_COUNT = 10
PRINT_INTERVAL_UPDATES = 10
LOG_FILE_NAME = "training_log.csv"
CENTIMETERS_PER_METER = 100.0
LOG_COLUMNS = (
    "update",
    "environment_steps",
    "elapsed_s",
    "steps_per_second",
    "learning_rate",
    "mean_episode_return",
    "mean_final_error_with_noise_cm",
    "success_rate_with_noise",
    "action_standard_deviation",
    "policy_loss",
    "value_loss",
    "entropy",
    "approximate_kl_divergence",
    "clipped_fraction",
    "evaluation_mean_error_cm",
    "evaluation_max_error_cm",
    "evaluation_success_rate",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기를 PPO로 학습한다.")
    parser.add_argument("--output", type=Path, required=True, help="표와 정책 파일을 저장할 폴더")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEP_COUNT, help="학습에 쓸 환경 스텝의 수")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="난수의 시드")
    add_settings_argument(parser)
    add_task_argument(parser)
    add_motor_arguments(parser)
    return parser.parse_args()


@dataclass
class RolloutRecord:
    """경험을 모으는 동안 끝난 에피소드와 목표의 결과."""

    episode_returns: list[float] = field(default_factory=list)
    final_distances_m: list[float] = field(default_factory=list)
    target_successes: list[bool] = field(default_factory=list)


class SequentialEnvironments:
    """환경 여러 개를 순서대로 한 스텝씩 실행한다. 에피소드가 끝난 환경은 바로 새 에피소드를 시작한다."""

    def __init__(self, environment_count: int, seed: int, task: ReachTaskSettings, motors: TrainingMotors) -> None:
        self.environments = []
        observations_shape = (environment_count, observation_size(task))
        self.observations = numpy.zeros(observations_shape, dtype=numpy.float32)
        self.episode_reward_sums = numpy.zeros(environment_count, dtype=numpy.float64)
        for index in range(environment_count):
            environment = make_reach_environment(task, motors)
            environment.target_range_fraction = compute_target_range_fraction(task, 0.0)
            self.observations[index], _ = environment.reset(seed=seed + index)
            self.environments.append(environment)

    def set_target_range_fraction(self, fraction: float) -> None:
        """다음 에피소드부터, 전체 범위에서 각 변을 fraction배로 줄인 범위 안에서 목표를 고르게 한다."""
        for environment in self.environments:
            environment.target_range_fraction = fraction

    def step_all(
        self, actions: numpy.ndarray, rollout_record: RolloutRecord
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[int, numpy.ndarray]]:
        """모든 환경에 명령을 하나씩 준다.

        환경마다의 보상, 에피소드가 끝났는지, 그리고 시간이 다 되어 끝난(truncated) 환경의 마지막 관측을 돌려준다.
        self.observations는 다음 스텝에 쓸 관측으로 바뀐다(끝난 환경은 새 에피소드의 첫 관측).
        """
        rewards = numpy.zeros(len(self.environments), dtype=numpy.float64)
        is_episode_ended = numpy.zeros(len(self.environments), dtype=bool)
        truncated_final_observations = {}
        for index, environment in enumerate(self.environments):
            observation, reward, terminated, truncated, information = environment.step(actions[index])
            rewards[index] = reward
            self.episode_reward_sums[index] += reward
            if information["time_for_this_target_is_over"]:
                rollout_record.final_distances_m.append(information["distance_m"])
                rollout_record.target_successes.append(information["is_success"])
            if terminated or truncated:
                is_episode_ended[index] = True
                rollout_record.episode_returns.append(float(self.episode_reward_sums[index]))
                self.episode_reward_sums[index] = 0.0
                if truncated and not terminated:
                    truncated_final_observations[index] = observation
                observation, _ = environment.reset()
            self.observations[index] = observation
        return rewards, is_episode_ended, truncated_final_observations


class RolloutStorage:
    """한 번 모으는 동안의 값을 (스텝, 환경)의 표로 저장한다."""

    def __init__(self, observation_size: int) -> None:
        shape = (STEPS_PER_ROLLOUT, ENVIRONMENT_COUNT)
        self.observations = numpy.zeros((*shape, observation_size), dtype=numpy.float32)
        self.actions = numpy.zeros((*shape, REACHING_JOINT_COUNT), dtype=numpy.float32)
        self.log_probabilities = numpy.zeros(shape, dtype=numpy.float32)
        self.values = numpy.zeros(shape, dtype=numpy.float64)
        self.rewards = numpy.zeros(shape, dtype=numpy.float64)
        self.is_episode_ended = numpy.zeros(shape, dtype=bool)


def collect_experience(
    policy: ReachPolicy,
    environments: SequentialEnvironments,
    reward_scaler: RewardScaler,
    settings: PpoSettings,
    rollout_record: RolloutRecord,
) -> ExperienceBatch:
    """지금의 정책으로 환경들을 256스텝 실행해 경험을 모으고, 어드밴티지까지 계산해 돌려준다.

    시간이 다 되어 끝난 에피소드는 과제에 실패해서 끝난 것이 아니므로, 마지막 관측의 가치를 할인해 그 스텝의 보상에
    더한다.
    """
    observation_size = environments.observations.shape[1]
    rollout_storage = RolloutStorage(observation_size)
    for step in range(STEPS_PER_ROLLOUT):
        policy.observation_statistics.update(environments.observations)
        normalized_observations = policy.observation_statistics.normalize(environments.observations)
        observation_tensor = torch.as_tensor(normalized_observations, dtype=torch.float32)
        with torch.no_grad():
            distribution = policy.networks.make_action_distribution(observation_tensor)
            actions = distribution.sample()
            log_probabilities = distribution.log_prob(actions).sum(dim=1)
            values = policy.networks.predict_value(observation_tensor)

        rewards, is_episode_ended, truncated_final_observations = environments.step_all(actions.numpy(), rollout_record)
        scaled_rewards = reward_scaler.scale(rewards, is_episode_ended)
        for index, final_observation in truncated_final_observations.items():
            final_value = predict_single_value(policy, final_observation)
            scaled_rewards[index] += settings.discount * final_value

        rollout_storage.observations[step] = normalized_observations
        rollout_storage.actions[step] = actions.numpy()
        rollout_storage.log_probabilities[step] = log_probabilities.numpy()
        rollout_storage.values[step] = values.numpy()
        rollout_storage.rewards[step] = scaled_rewards
        rollout_storage.is_episode_ended[step] = is_episode_ended

    normalized_observations = policy.observation_statistics.normalize(environments.observations)
    with torch.no_grad():
        final_values = policy.networks.predict_value(
            torch.as_tensor(normalized_observations, dtype=torch.float32)
        ).numpy()
    advantages, returns = compute_advantages_and_returns(
        rollout_storage.rewards, rollout_storage.values, final_values, rollout_storage.is_episode_ended, settings
    )
    return ExperienceBatch(
        observations=torch.as_tensor(rollout_storage.observations.reshape(STEPS_PER_UPDATE, observation_size)),
        actions=torch.as_tensor(rollout_storage.actions.reshape(STEPS_PER_UPDATE, REACHING_JOINT_COUNT)),
        log_probabilities=torch.as_tensor(rollout_storage.log_probabilities.reshape(STEPS_PER_UPDATE)),
        values=torch.as_tensor(rollout_storage.values.reshape(STEPS_PER_UPDATE), dtype=torch.float32),
        advantages=torch.as_tensor(advantages.reshape(STEPS_PER_UPDATE), dtype=torch.float32),
        returns=torch.as_tensor(returns.reshape(STEPS_PER_UPDATE), dtype=torch.float32),
    )


def predict_single_value(policy: ReachPolicy, observation: numpy.ndarray) -> float:
    """관측 하나의 가치를 예측한 값."""
    normalized_observation = policy.observation_statistics.normalize(observation)
    with torch.no_grad():
        value = policy.networks.predict_value(torch.as_tensor(normalized_observation, dtype=torch.float32).unsqueeze(0))
    return float(value[0])


def compute_mean_or_blank(values: list[float]) -> float | str:
    """값이 있으면 평균을, 없으면 빈 글자를 돌려준다(표의 칸을 비워 두기 위해서다)."""
    if not values:
        return ""
    return float(numpy.mean(values))


def make_log_row(
    update_number: int,
    elapsed_s: float,
    learning_rate: float,
    policy: ReachPolicy,
    rollout_record: RolloutRecord,
    result: UpdateResult,
) -> dict[str, object]:
    """학습 기록 표의 한 줄. 평가의 열은 비워 두고, 평가한 업데이트에서만 나중에 채운다."""
    completed_steps = update_number * STEPS_PER_UPDATE
    standard_deviations = torch.exp(policy.networks.log_standard_deviation.detach())
    final_errors_cm = [distance * CENTIMETERS_PER_METER for distance in rollout_record.final_distances_m]
    successes = [float(success) for success in rollout_record.target_successes]
    return {
        "update": update_number,
        "environment_steps": completed_steps,
        "elapsed_s": round(elapsed_s, 2),
        "steps_per_second": round(completed_steps / elapsed_s, 1),
        "learning_rate": learning_rate,
        "mean_episode_return": compute_mean_or_blank(rollout_record.episode_returns),
        "mean_final_error_with_noise_cm": compute_mean_or_blank(final_errors_cm),
        "success_rate_with_noise": compute_mean_or_blank(successes),
        "action_standard_deviation": float(standard_deviations.mean()),
        "policy_loss": result.policy_loss,
        "value_loss": result.value_loss,
        "entropy": result.entropy,
        "approximate_kl_divergence": result.approximate_kl_divergence,
        "clipped_fraction": result.clipped_fraction,
        "evaluation_mean_error_cm": "",
        "evaluation_max_error_cm": "",
        "evaluation_success_rate": "",
    }


def add_evaluation_results(
    row: dict[str, object], policy: ReachPolicy, evaluation_environment: So101ReachEnvironment
) -> None:
    """탐색 잡음 없이 미리 정한 목표 30개로 평가하고, 그 결과를 표의 줄에 채운다."""
    results = evaluate_without_noise(policy, evaluation_environment, TRAINING_EVALUATION_EPISODE_COUNT)
    summary = summarize_results(results)
    row["evaluation_mean_error_cm"] = summary.mean_distance_m * CENTIMETERS_PER_METER
    row["evaluation_max_error_cm"] = summary.max_distance_m * CENTIMETERS_PER_METER
    row["evaluation_success_rate"] = summary.success_rate


def print_row(row: dict[str, object]) -> None:
    """표의 한 줄에서 몇 가지를 골라 화면에 출력한다."""
    line = (
        f"  업데이트 {row['update']:>4} | 스텝 {row['environment_steps']:>9,}"
        f" | {row['elapsed_s']:>7.1f}초 | 1초에 {row['steps_per_second']:>7,.0f}스텝"
        f" | 명령의 표준편차 {row['action_standard_deviation']:.3f}"
    )
    if row["evaluation_mean_error_cm"] != "":
        line += (
            f" | 평가: 평균 오차 {row['evaluation_mean_error_cm']:.2f} cm,"
            f" 최대 오차 {row['evaluation_max_error_cm']:.2f} cm,"
            f" 성공 {row['evaluation_success_rate'] * 100:.0f}%"
        )
    print(line, flush=True)


def compute_learning_rate(settings: PpoSettings, update_number: int, update_count: int) -> float:
    """이번 업데이트에 쓸 학습률. 줄이는 설정이면 업데이트마다 같은 만큼씩 줄여서, 마지막 업데이트 다음에 0이 되게
    한다."""
    if not settings.is_learning_rate_annealed:
        return settings.learning_rate
    remaining_fraction = 1.0 - (update_number - 1) / update_count
    return settings.learning_rate * remaining_fraction


def compute_target_range_fraction(task: ReachTaskSettings, training_fraction: float) -> float:
    """학습의 이 비율이 지났을 때 목표를 무작위로 고를 범위(전체 범위의 각 변에 대한 비율).

    범위를 넓혀 가는 설정이면 1/10에서 시작해 일정하게 넓히고, 정한 시점이 지나면 전체다. 아니면 처음부터 전체다.
    """
    full_range_fraction = task.target_widening_fraction
    if training_fraction >= full_range_fraction:
        return FULL_TARGET_RANGE_FRACTION
    progress = training_fraction / full_range_fraction
    range_to_add = FULL_TARGET_RANGE_FRACTION - INITIAL_TARGET_RANGE_FRACTION
    return INITIAL_TARGET_RANGE_FRACTION + progress * range_to_add


def train(
    step_count: int,
    seed: int,
    output_directory: Path,
    settings: PpoSettings,
    task: ReachTaskSettings = DEFAULT_TASK,
    motors: TrainingMotors = ROBOT_FILE_TRAINING_MOTORS,
) -> None:
    """정해진 스텝만큼 학습하고, 표와 정책 파일과 설정값을 폴더에 저장한다."""
    torch.set_num_threads(TORCH_THREAD_COUNT)
    torch.manual_seed(seed)
    update_random_generator = torch.Generator().manual_seed(seed)
    policy = make_reach_policy(observation_size(task))
    optimizer = make_optimizer(policy.networks, settings)
    environments = SequentialEnvironments(ENVIRONMENT_COUNT, seed, task, motors)
    evaluation_environment = make_reach_environment(task, TrainingMotors(motors.center))
    reward_scaler = RewardScaler(ENVIRONMENT_COUNT, settings.discount)
    update_count = step_count // STEPS_PER_UPDATE
    output_directory.mkdir(parents=True, exist_ok=True)
    records = {
        "PPO": make_settings_record(PpoSettings(), settings),
        "task": make_settings_record(DEFAULT_TASK, task),
    }
    save_settings_records(records, output_directory)

    rollout_description = f"환경 {ENVIRONMENT_COUNT}개 x {STEPS_PER_ROLLOUT}스텝"
    print(f"[학습] PPO, {rollout_description} = 한 번에 {STEPS_PER_UPDATE:,}스텝")
    print(f"  업데이트 {update_count}번 = {update_count * STEPS_PER_UPDATE:,}스텝, 시드 {seed}")
    print(f"  PyTorch의 스레드 {torch.get_num_threads()}개")
    print(f"  PPO의 {describe_settings(PpoSettings(), settings)}")
    print(f"  과제의 {describe_settings(DEFAULT_TASK, task)}")
    print(
        f"  모터: 버티는 힘(강성) 평균 {numpy.mean(motors.center.stiffness):.1f}Nm/rad,"
        f" 값을 바꾸는 범위 {motors.spread}배"
    )
    start_time_s = time.monotonic()
    with (output_directory / LOG_FILE_NAME).open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        for update_number in range(1, update_count + 1):
            learning_rate = compute_learning_rate(settings, update_number, update_count)
            set_learning_rate(optimizer, learning_rate)
            completed_fraction = (update_number - 1) / update_count
            environments.set_target_range_fraction(compute_target_range_fraction(task, completed_fraction))

            rollout_record = RolloutRecord()
            experience = collect_experience(policy, environments, reward_scaler, settings, rollout_record)
            result = update_networks(policy.networks, optimizer, experience, settings, update_random_generator)

            elapsed_s = time.monotonic() - start_time_s
            row = make_log_row(update_number, elapsed_s, learning_rate, policy, rollout_record, result)
            is_last_update = update_number == update_count
            if update_number % EVALUATION_INTERVAL_UPDATES == 0 or is_last_update:
                add_evaluation_results(row, policy, evaluation_environment)
            writer.writerow(row)
            log_file.flush()
            if update_number % PRINT_INTERVAL_UPDATES == 0 or is_last_update:
                print_row(row)

    training_facts = {
        "algorithm": "PPO",
        "environment_steps": update_count * STEPS_PER_UPDATE,
        "seed": seed,
        "training_time_s": round(time.monotonic() - start_time_s, 1),
        "torch_version": str(torch.__version__),
        "task": dataclasses.asdict(task),
        **make_motor_facts(motors),
    }
    policy_file = output_directory / NAME_OF_THE_POLICY_FILE
    save_policy(policy, policy_file, training_facts)
    print(f"[학습] 끝: {training_facts['training_time_s']}초. 정책 {policy_file}")
    print(f"  표 {output_directory / LOG_FILE_NAME}")


def main() -> None:
    arguments = parse_arguments()
    settings = apply_setting_changes(PpoSettings(), arguments.setting_changes)
    task = apply_setting_changes(DEFAULT_TASK, arguments.task_changes)
    train(arguments.steps, arguments.seed, arguments.output, settings, task, get_requested_motors(arguments))


if __name__ == "__main__":
    main()
