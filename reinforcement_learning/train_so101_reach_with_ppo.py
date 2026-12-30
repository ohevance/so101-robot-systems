"""팔 뻗기(so101_reach_environment.py)를 PPO(ppo.py)로 학습한다.

환경 8개를 차례로 돌려 경험을 모으고(한 번에 8개 x 256스텝 = 2,048스텝), 그 경험으로 신경망을 고치기를 되풀이한다.
모을 때마다 학습의 진행을 표(training_log.csv)에 한 줄씩 적고, 정해 둔 간격마다 탐색 잡음 없이 평가한 오차도 적는다.
끝나면 정책을 파일(policy.pt)로 저장한다.

설정값(하이퍼파라미터)은 --setting 이름=값 으로 바꾼다. 이름은 ppo.py의 SettingsOfPpo에 있다.
과제(보상, 행동, 관측, 목표의 범위)는 --task 이름=값 으로 바꾼다. 이름은 so101_reach_environment.py의
SettingsOfTheReachTask에 있다. 무엇을 바꿔도 평가의 목표와 성공의 기준은 같다.

실제 팔로 옮길 정책은 --motors로 실제 팔의 기록에서 찾은 모터를 주고, --spread-of-the-motors로 에피소드마다 값을
바꾸고, --task joints_are_measured_as_on_the_real_arm=true로 실제 팔에서 읽을 수 있는 값만 보게 한다.
학습 도중의 평가는 가운데 값의 모터로 한다.

실행: python train_so101_reach_with_ppo.py --output <결과를 둘 폴더> [--steps 1000000] [--seed 1]
      [--setting discount=0.9] [--task weight_of_being_near=0]
      [--motors <모터 값의 json>] [--spread-of-the-motors 1.0] [--longest-delay 8]
"""

import argparse
import csv
import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import torch
from motors_of_the_so101 import (
    TRAINING_WITH_THE_ROBOT_FILE,
    MotorsOfTheTraining,
    add_the_arguments_of_the_motors,
    facts_about_the_motors,
    motors_asked_by,
)
from ppo import (
    CollectedExperience,
    ResultOfAnUpdate,
    ScaleOfTheRewards,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from settings_from_the_command import (
    add_the_argument_of_the_settings,
    add_the_argument_of_the_task,
    line_about_the_settings,
    record_of_the_settings,
    save_the_records_of_the_settings,
    settings_with_the_changes,
)
from so101_reach_environment import (
    DEFAULT_TASK,
    FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS,
    NUMBER_OF_REACHING_JOINTS,
    WHOLE_RANGE_OF_THE_TARGETS,
    SettingsOfTheReachTask,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
    number_of_observed_values,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    ReachPolicy,
    evaluate_without_noise,
    new_reach_policy,
    save_the_policy,
    summary_of,
)

NUMBER_OF_ENVIRONMENTS = 8
STEPS_PER_COLLECTION = 256
STEPS_OF_ONE_UPDATE = NUMBER_OF_ENVIRONMENTS * STEPS_PER_COLLECTION
DEFAULT_NUMBER_OF_STEPS = 1_000_000
DEFAULT_SEED = 1
# PyTorch가 계산에 쓰는 스레드의 수. 스레드의 수가 다르면 더하는 순서가 달라져, 같은 시드로도 학습이 다르게 흘러간다.
# 어느 PC에서나 같은 조건으로 돌도록 1로 정한다.
NUMBER_OF_THREADS_OF_TORCH = 1
UPDATES_BETWEEN_EVALUATIONS = 10
EPISODES_OF_AN_EVALUATION_DURING_TRAINING = 10
UPDATES_BETWEEN_PRINTED_LINES = 10
NAME_OF_THE_LOG = "training_log.csv"
CENTIMETERS_PER_METER = 100.0
COLUMNS_OF_THE_LOG = (
    "number_of_the_update",
    "steps_done",
    "seconds_since_the_start",
    "steps_per_second",
    "learning_rate",
    "mean_sum_of_rewards_of_an_episode",
    "mean_distance_at_the_end_of_a_target_with_noise_cm",
    "fraction_of_successes_with_noise",
    "mean_standard_deviation_of_the_actions",
    "loss_of_the_policy",
    "loss_of_the_value",
    "entropy",
    "approximate_divergence",
    "fraction_of_clipped_ratios",
    "mean_distance_of_the_evaluation_cm",
    "largest_distance_of_the_evaluation_cm",
    "fraction_of_successes_of_the_evaluation",
)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기를 PPO로 학습한다.")
    parser.add_argument("--output", type=Path, required=True, help="표와 정책 파일을 둘 폴더")
    parser.add_argument("--steps", type=int, default=DEFAULT_NUMBER_OF_STEPS, help="학습에 쓸 환경 스텝의 수")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="난수의 시드")
    add_the_argument_of_the_settings(parser)
    add_the_argument_of_the_task(parser)
    add_the_arguments_of_the_motors(parser)
    return parser.parse_args()


@dataclass
class WhatHappenedWhileCollecting:
    """경험을 모으는 동안 끝난 에피소드와 목표의 기록."""

    sums_of_rewards_of_the_episodes: list[float] = field(default_factory=list)
    distances_at_the_end_of_the_targets: list[float] = field(default_factory=list)
    successes_of_the_targets: list[bool] = field(default_factory=list)


class EnvironmentsInARow:
    """환경 여러 개를 차례로 한 스텝씩 돌린다. 에피소드가 끝난 환경은 바로 새 에피소드를 시작한다."""

    def __init__(
        self, number_of_environments: int, seed: int, task: SettingsOfTheReachTask, motors: MotorsOfTheTraining
    ) -> None:
        self.environments = []
        shape_of_the_observations = (number_of_environments, number_of_observed_values(task))
        self.observations = numpy.zeros(shape_of_the_observations, dtype=numpy.float32)
        self.sums_of_rewards = numpy.zeros(number_of_environments, dtype=numpy.float64)
        for index in range(number_of_environments):
            environment = So101ReachEnvironment(
                build_the_model_of_the_reach_environment(), settings=task, motors=motors
            )
            environment.share_of_the_range_of_the_targets = share_of_the_range_at(task, 0.0)
            self.observations[index], _ = environment.reset(seed=seed + index)
            self.environments.append(environment)

    def set_the_range_of_the_targets(self, share: float) -> None:
        """다음 에피소드부터, 목표를 전체 범위의 각 변의 share배 안에서 뽑게 한다."""
        for environment in self.environments:
            environment.share_of_the_range_of_the_targets = share

    def step_all(
        self, actions: numpy.ndarray, happened: WhatHappenedWhileCollecting
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict[int, numpy.ndarray]]:
        """모든 환경에 행동을 하나씩 준다.

        환경마다의 보상, 에피소드가 끝났는지, 그리고 시간이 다 되어 끝난(truncated) 환경의 마지막 관측을 돌려준다.
        self.observations는 다음 스텝에 쓸 관측으로 바뀐다(끝난 환경은 새 에피소드의 첫 관측).
        """
        rewards = numpy.zeros(len(self.environments), dtype=numpy.float64)
        episode_ended = numpy.zeros(len(self.environments), dtype=bool)
        last_observations_of_the_truncated = {}
        for index, environment in enumerate(self.environments):
            observation, reward, terminated, truncated, information = environment.step(actions[index])
            rewards[index] = reward
            self.sums_of_rewards[index] += reward
            if information["time_for_this_target_is_over"]:
                happened.distances_at_the_end_of_the_targets.append(information["distance_in_meters"])
                happened.successes_of_the_targets.append(information["is_success"])
            if terminated or truncated:
                episode_ended[index] = True
                happened.sums_of_rewards_of_the_episodes.append(float(self.sums_of_rewards[index]))
                self.sums_of_rewards[index] = 0.0
                if truncated and not terminated:
                    last_observations_of_the_truncated[index] = observation
                observation, _ = environment.reset()
            self.observations[index] = observation
        return rewards, episode_ended, last_observations_of_the_truncated


class StoredSteps:
    """한 번 모으는 동안의 값을 (스텝, 환경)의 표로 쌓아 둔다."""

    def __init__(self, number_of_values_in_an_observation: int) -> None:
        shape = (STEPS_PER_COLLECTION, NUMBER_OF_ENVIRONMENTS)
        self.observations = numpy.zeros((*shape, number_of_values_in_an_observation), dtype=numpy.float32)
        self.actions = numpy.zeros((*shape, NUMBER_OF_REACHING_JOINTS), dtype=numpy.float32)
        self.logarithms_of_the_probabilities = numpy.zeros(shape, dtype=numpy.float32)
        self.values = numpy.zeros(shape, dtype=numpy.float64)
        self.rewards = numpy.zeros(shape, dtype=numpy.float64)
        self.episode_ended = numpy.zeros(shape, dtype=bool)


def collect_experience(
    policy: ReachPolicy,
    environments: EnvironmentsInARow,
    scale_of_the_rewards: ScaleOfTheRewards,
    settings: SettingsOfPpo,
    happened: WhatHappenedWhileCollecting,
) -> CollectedExperience:
    """지금의 정책으로 환경들을 256스텝 돌려 경험을 모으고, 이득까지 계산해 돌려준다.

    시간이 다 되어 끝난 에피소드는 실패해서 끝난 것이 아니므로, 마지막 관측의 가치를 할인해 그 스텝의 보상에 더한다.
    """
    number_of_values_in_an_observation = environments.observations.shape[1]
    stored = StoredSteps(number_of_values_in_an_observation)
    for step in range(STEPS_PER_COLLECTION):
        policy.average_of_the_observations.add(environments.observations)
        normalized_observations = policy.average_of_the_observations.normalized(environments.observations)
        tensor_of_the_observations = torch.as_tensor(normalized_observations, dtype=torch.float32)
        with torch.no_grad():
            distribution = policy.networks.distribution_of_the_actions(tensor_of_the_observations)
            actions = distribution.sample()
            logarithms = distribution.log_prob(actions).sum(dim=1)
            values = policy.networks.value_of(tensor_of_the_observations)

        rewards, episode_ended, last_observations = environments.step_all(actions.numpy(), happened)
        scaled_rewards = scale_of_the_rewards.scaled(rewards, episode_ended)
        for index, last_observation in last_observations.items():
            value_of_the_last_observation = value_of_one_observation(policy, last_observation)
            scaled_rewards[index] += settings.discount * value_of_the_last_observation

        stored.observations[step] = normalized_observations
        stored.actions[step] = actions.numpy()
        stored.logarithms_of_the_probabilities[step] = logarithms.numpy()
        stored.values[step] = values.numpy()
        stored.rewards[step] = scaled_rewards
        stored.episode_ended[step] = episode_ended

    normalized_observations = policy.average_of_the_observations.normalized(environments.observations)
    with torch.no_grad():
        values_after_the_last_step = policy.networks.value_of(
            torch.as_tensor(normalized_observations, dtype=torch.float32)
        ).numpy()
    advantages, returns = advantages_and_returns(
        stored.rewards, stored.values, values_after_the_last_step, stored.episode_ended, settings
    )
    return CollectedExperience(
        observations=torch.as_tensor(
            stored.observations.reshape(STEPS_OF_ONE_UPDATE, number_of_values_in_an_observation)
        ),
        actions=torch.as_tensor(stored.actions.reshape(STEPS_OF_ONE_UPDATE, NUMBER_OF_REACHING_JOINTS)),
        logarithms_of_the_probabilities=torch.as_tensor(
            stored.logarithms_of_the_probabilities.reshape(STEPS_OF_ONE_UPDATE)
        ),
        values=torch.as_tensor(stored.values.reshape(STEPS_OF_ONE_UPDATE), dtype=torch.float32),
        advantages=torch.as_tensor(advantages.reshape(STEPS_OF_ONE_UPDATE), dtype=torch.float32),
        returns=torch.as_tensor(returns.reshape(STEPS_OF_ONE_UPDATE), dtype=torch.float32),
    )


def value_of_one_observation(policy: ReachPolicy, observation: numpy.ndarray) -> float:
    """관측 하나의 가치의 예측."""
    normalized_observation = policy.average_of_the_observations.normalized(observation)
    with torch.no_grad():
        value = policy.networks.value_of(torch.as_tensor(normalized_observation, dtype=torch.float32).unsqueeze(0))
    return float(value[0])


def mean_or_nothing(values: list[float]) -> float | str:
    """값이 있으면 평균을, 없으면 빈 글자를 돌려준다(표의 칸을 비워 두기 위해서다)."""
    if not values:
        return ""
    return float(numpy.mean(values))


def row_of_the_log(
    number_of_the_update: int,
    seconds_since_the_start: float,
    learning_rate: float,
    policy: ReachPolicy,
    happened: WhatHappenedWhileCollecting,
    result: ResultOfAnUpdate,
) -> dict[str, object]:
    """표의 한 줄. 평가의 칸은 비워 두고, 평가한 갱신에서만 뒤에 채운다."""
    steps_done = number_of_the_update * STEPS_OF_ONE_UPDATE
    standard_deviations = torch.exp(policy.networks.logarithm_of_the_standard_deviation.detach())
    distances_in_centimeters = [
        distance * CENTIMETERS_PER_METER for distance in happened.distances_at_the_end_of_the_targets
    ]
    successes = [float(success) for success in happened.successes_of_the_targets]
    return {
        "number_of_the_update": number_of_the_update,
        "steps_done": steps_done,
        "seconds_since_the_start": round(seconds_since_the_start, 2),
        "steps_per_second": round(steps_done / seconds_since_the_start, 1),
        "learning_rate": learning_rate,
        "mean_sum_of_rewards_of_an_episode": mean_or_nothing(happened.sums_of_rewards_of_the_episodes),
        "mean_distance_at_the_end_of_a_target_with_noise_cm": mean_or_nothing(distances_in_centimeters),
        "fraction_of_successes_with_noise": mean_or_nothing(successes),
        "mean_standard_deviation_of_the_actions": float(standard_deviations.mean()),
        "loss_of_the_policy": result.loss_of_the_policy,
        "loss_of_the_value": result.loss_of_the_value,
        "entropy": result.entropy,
        "approximate_divergence": result.approximate_divergence,
        "fraction_of_clipped_ratios": result.fraction_of_clipped_ratios,
        "mean_distance_of_the_evaluation_cm": "",
        "largest_distance_of_the_evaluation_cm": "",
        "fraction_of_successes_of_the_evaluation": "",
    }


def add_the_evaluation_to(
    row: dict[str, object], policy: ReachPolicy, environment_of_the_evaluation: So101ReachEnvironment
) -> None:
    """탐색 잡음 없이 정해 둔 목표 30개로 평가하고, 그 결과를 표의 줄에 채운다."""
    results = evaluate_without_noise(policy, environment_of_the_evaluation, EPISODES_OF_AN_EVALUATION_DURING_TRAINING)
    summary = summary_of(results)
    row["mean_distance_of_the_evaluation_cm"] = summary.mean_distance * CENTIMETERS_PER_METER
    row["largest_distance_of_the_evaluation_cm"] = summary.largest_distance * CENTIMETERS_PER_METER
    row["fraction_of_successes_of_the_evaluation"] = summary.fraction_of_successes


def print_the_row(row: dict[str, object]) -> None:
    """표의 한 줄에서 몇 가지를 골라 화면에 적는다."""
    line = (
        f"  갱신 {row['number_of_the_update']:>4} | 스텝 {row['steps_done']:>9,}"
        f" | {row['seconds_since_the_start']:>7.1f}초 | 1초에 {row['steps_per_second']:>7,.0f}스텝"
        f" | 행동의 표준편차 {row['mean_standard_deviation_of_the_actions']:.3f}"
    )
    if row["mean_distance_of_the_evaluation_cm"] != "":
        line += (
            f" | 평가: 평균 오차 {row['mean_distance_of_the_evaluation_cm']:.2f} cm,"
            f" 가장 큰 오차 {row['largest_distance_of_the_evaluation_cm']:.2f} cm,"
            f" 성공 {row['fraction_of_successes_of_the_evaluation'] * 100:.0f}%"
        )
    print(line, flush=True)


def learning_rate_at(settings: SettingsOfPpo, number_of_the_update: int, number_of_updates: int) -> float:
    """이번 갱신에 쓸 학습률. 줄이는 설정이면 갱신마다 같은 만큼씩 줄여, 마지막 갱신의 다음에 0이 되게 한다."""
    if not settings.learning_rate_goes_down_to_zero:
        return settings.learning_rate
    fraction_left = 1.0 - (number_of_the_update - 1) / number_of_updates
    return settings.learning_rate * fraction_left


def share_of_the_range_at(task: SettingsOfTheReachTask, fraction_of_the_training: float) -> float:
    """학습의 이만큼이 지났을 때 목표를 뽑을 범위(전체 범위의 각 변에 견준 비율).

    범위를 넓혀 가는 설정이면 1/10에서 시작해 고르게 넓히고, 정한 때가 지나면 전체다. 아니면 처음부터 전체다.
    """
    fraction_when_it_is_whole = task.fraction_of_the_training_that_widens_the_targets
    if fraction_of_the_training >= fraction_when_it_is_whole:
        return WHOLE_RANGE_OF_THE_TARGETS
    progress = fraction_of_the_training / fraction_when_it_is_whole
    width_to_add = WHOLE_RANGE_OF_THE_TARGETS - FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS
    return FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS + progress * width_to_add


def train(
    number_of_steps: int,
    seed: int,
    folder_of_the_output: Path,
    settings: SettingsOfPpo,
    task: SettingsOfTheReachTask = DEFAULT_TASK,
    motors: MotorsOfTheTraining = TRAINING_WITH_THE_ROBOT_FILE,
) -> None:
    """정해 둔 스텝만큼 학습하고, 표와 정책 파일과 설정값을 폴더에 남긴다."""
    torch.set_num_threads(NUMBER_OF_THREADS_OF_TORCH)
    torch.manual_seed(seed)
    random_numbers_of_the_update = torch.Generator().manual_seed(seed)
    policy = new_reach_policy(number_of_observed_values(task))
    optimizer = optimizer_for(policy.networks, settings)
    environments = EnvironmentsInARow(NUMBER_OF_ENVIRONMENTS, seed, task, motors)
    environment_of_the_evaluation = So101ReachEnvironment(
        build_the_model_of_the_reach_environment(), settings=task, motors=MotorsOfTheTraining(motors.center)
    )
    scale_of_the_rewards = ScaleOfTheRewards(NUMBER_OF_ENVIRONMENTS, settings.discount)
    number_of_updates = number_of_steps // STEPS_OF_ONE_UPDATE
    folder_of_the_output.mkdir(parents=True, exist_ok=True)
    records = {
        "PPO": record_of_the_settings(SettingsOfPpo(), settings),
        "task": record_of_the_settings(DEFAULT_TASK, task),
    }
    save_the_records_of_the_settings(records, folder_of_the_output)

    size_of_a_collection = f"환경 {NUMBER_OF_ENVIRONMENTS}개 x {STEPS_PER_COLLECTION}스텝"
    print(f"[학습] PPO, {size_of_a_collection} = 한 번에 {STEPS_OF_ONE_UPDATE:,}스텝")
    print(f"  갱신 {number_of_updates}번 = {number_of_updates * STEPS_OF_ONE_UPDATE:,}스텝, 시드 {seed}")
    print(f"  PyTorch의 스레드 {torch.get_num_threads()}개")
    print(f"  PPO의 {line_about_the_settings(SettingsOfPpo(), settings)}")
    print(f"  과제의 {line_about_the_settings(DEFAULT_TASK, task)}")
    print(f"  모터: 버티는 힘(강성) 평균 {numpy.mean(motors.center.stiffness):.1f}Nm/rad, 바꾸는 폭 {motors.spread}배")
    started_at = time.monotonic()
    with (folder_of_the_output / NAME_OF_THE_LOG).open("w", newline="", encoding="utf-8") as file_of_the_log:
        writer = csv.DictWriter(file_of_the_log, fieldnames=COLUMNS_OF_THE_LOG)
        writer.writeheader()
        for number_of_the_update in range(1, number_of_updates + 1):
            learning_rate = learning_rate_at(settings, number_of_the_update, number_of_updates)
            set_the_learning_rate(optimizer, learning_rate)
            fraction_done = (number_of_the_update - 1) / number_of_updates
            environments.set_the_range_of_the_targets(share_of_the_range_at(task, fraction_done))

            happened = WhatHappenedWhileCollecting()
            experience = collect_experience(policy, environments, scale_of_the_rewards, settings, happened)
            result = update_the_networks(policy.networks, optimizer, experience, settings, random_numbers_of_the_update)

            seconds_since_the_start = time.monotonic() - started_at
            row = row_of_the_log(number_of_the_update, seconds_since_the_start, learning_rate, policy, happened, result)
            is_the_last_update = number_of_the_update == number_of_updates
            if number_of_the_update % UPDATES_BETWEEN_EVALUATIONS == 0 or is_the_last_update:
                add_the_evaluation_to(row, policy, environment_of_the_evaluation)
            writer.writerow(row)
            file_of_the_log.flush()
            if number_of_the_update % UPDATES_BETWEEN_PRINTED_LINES == 0 or is_the_last_update:
                print_the_row(row)

    facts_of_the_training = {
        "algorithm": "PPO",
        "steps_done": number_of_updates * STEPS_OF_ONE_UPDATE,
        "seed": seed,
        "seconds_of_the_training": round(time.monotonic() - started_at, 1),
        "version_of_torch": str(torch.__version__),
        "task": dataclasses.asdict(task),
        **facts_about_the_motors(motors),
    }
    file_of_the_policy = folder_of_the_output / NAME_OF_THE_POLICY_FILE
    save_the_policy(policy, file_of_the_policy, facts_of_the_training)
    print(f"[학습] 끝: {facts_of_the_training['seconds_of_the_training']}초. 정책 {file_of_the_policy}")
    print(f"  표 {folder_of_the_output / NAME_OF_THE_LOG}")


def main() -> None:
    arguments = parsed_arguments()
    settings = settings_with_the_changes(SettingsOfPpo(), arguments.changes_of_the_settings)
    task = settings_with_the_changes(DEFAULT_TASK, arguments.changes_of_the_task)
    train(arguments.steps, arguments.seed, arguments.output, settings, task, motors_asked_by(arguments))


if __name__ == "__main__":
    main()
