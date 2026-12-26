"""팔 뻗기(so101_reach_environment.py)를 SAC(sac.py)로 학습한다.

환경 하나를 한 스텝씩 돌리며 겪은 것을 모아 두고, 모아 둔 것에서 256개를 뽑아 스텝마다 신경망을 고친다.
처음 5,000스텝은 고르게 뽑은 행동으로 경험만 모은다.
2,048스텝마다 학습의 진행을 표(training_log.csv)에 한 줄씩 적고, 정해 둔 간격마다 탐색 잡음 없이 평가한 오차도 적는다.
끝나면 정책을 파일(policy.pt)로 저장한다.

설정값(하이퍼파라미터)은 --setting 이름=값 으로 바꾼다. 이름은 sac.py의 SettingsOfSac에 있다.

실행: python train_so101_reach_with_sac.py --output <결과를 둘 폴더> [--steps 307200] [--seed 1] [--device cpu]
      [--setting discount=0.9]
"""

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import torch
from sac import (
    MemoryOfExperience,
    NetworksOfSac,
    ResultOfAnUpdate,
    SettingsOfSac,
    hold_the_entropy_coefficient_at,
    optimizers_for,
    set_the_learning_rates,
    update_the_networks,
)
from settings_from_the_command import (
    add_the_argument_of_the_settings,
    line_about_the_settings,
    record_of_the_settings,
    save_the_records_of_the_settings,
    settings_with_the_changes,
)
from so101_reach_environment import (
    NUMBER_OF_OBSERVED_VALUES,
    NUMBER_OF_REACHING_JOINTS,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import (
    NAME_OF_SAC,
    NAME_OF_THE_POLICY_FILE,
    SacReachPolicy,
    evaluate_without_noise,
    save_the_sac_policy,
    summary_of,
)
from so101_table_environment import HIGHEST_ACTION, LOWEST_ACTION

DEFAULT_NUMBER_OF_STEPS = 307_200
DEFAULT_SEED = 1
NAME_OF_THE_CPU = "cpu"
# PyTorch가 CPU에서 계산에 쓰는 스레드의 수. PPO의 학습과 같은 조건으로 1로 정한다.
NUMBER_OF_THREADS_OF_TORCH = 1
# 표의 한 줄에 해당하는 스텝의 수. PPO의 갱신 한 번(환경 8개 x 256스텝)과 같게 해서 두 표를 같은 눈금으로 견준다.
STEPS_OF_ONE_ROW = 2_048
ROWS_BETWEEN_EVALUATIONS = 10
EPISODES_OF_AN_EVALUATION_DURING_TRAINING = 10
ROWS_BETWEEN_PRINTED_LINES = 5
NAME_OF_THE_LOG = "training_log.csv"
CENTIMETERS_PER_METER = 100.0
SECONDS_PER_MINUTE = 60.0
COLUMNS_OF_THE_LOG = (
    "number_of_the_row",
    "steps_done",
    "seconds_since_the_start",
    "steps_per_second",
    "mean_sum_of_rewards_of_an_episode",
    "mean_distance_at_the_end_of_a_target_with_noise_cm",
    "fraction_of_successes_with_noise",
    "entropy_coefficient",
    "entropy_of_the_policy",
    "loss_of_the_action_values",
    "mean_action_value",
    "loss_of_the_policy",
    "mean_distance_of_the_evaluation_cm",
    "largest_distance_of_the_evaluation_cm",
    "fraction_of_successes_of_the_evaluation",
)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기를 SAC로 학습한다.")
    parser.add_argument("--output", type=Path, required=True, help="표와 정책 파일을 둘 폴더")
    parser.add_argument("--steps", type=int, default=DEFAULT_NUMBER_OF_STEPS, help="학습에 쓸 환경 스텝의 수")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="난수의 시드")
    parser.add_argument("--device", default=NAME_OF_THE_CPU, help="신경망을 계산할 곳: cpu 또는 cuda")
    add_the_argument_of_the_settings(parser)
    return parser.parse_args()


@dataclass
class WhatHappenedSinceTheLastRow:
    """표의 앞 줄을 적은 뒤로 끝난 에피소드와 목표의 기록."""

    sums_of_rewards_of_the_episodes: list[float] = field(default_factory=list)
    distances_at_the_end_of_the_targets: list[float] = field(default_factory=list)
    successes_of_the_targets: list[bool] = field(default_factory=list)


@dataclass
class OneStepOfExperience:
    """환경을 한 스텝 돌려 겪은 것. 모아 두는 곳에 그대로 넣는다."""

    observation: numpy.ndarray
    action: numpy.ndarray
    reward: float
    next_observation: numpy.ndarray
    ended_by_itself: bool


class EnvironmentThatKeepsGoing:
    """환경 하나를 한 스텝씩 돌린다. 에피소드가 끝나면 바로 새 에피소드를 시작한다."""

    def __init__(self, seed: int) -> None:
        self.environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
        self.observation, _ = self.environment.reset(seed=seed)
        self.sum_of_rewards = 0.0

    def step(self, action: numpy.ndarray, happened: WhatHappenedSinceTheLastRow) -> OneStepOfExperience:
        """행동 하나를 주고, 겪은 것을 돌려준다. self.observation은 다음 스텝에 쓸 관측으로 바뀐다.

        돌려주는 '다음 관측'은 에피소드가 끝난 스텝에서도 그 에피소드의 마지막 관측이다(새 에피소드의 첫 관측이 아니다).
        """
        observation_before = self.observation
        next_observation, reward, terminated, truncated, information = self.environment.step(action)
        self.sum_of_rewards += reward
        if information["time_for_this_target_is_over"]:
            happened.distances_at_the_end_of_the_targets.append(information["distance_in_meters"])
            happened.successes_of_the_targets.append(information["is_success"])
        self.observation = next_observation
        if terminated or truncated:
            happened.sums_of_rewards_of_the_episodes.append(self.sum_of_rewards)
            self.sum_of_rewards = 0.0
            self.observation, _ = self.environment.reset()
        return OneStepOfExperience(observation_before, action, float(reward), next_observation, bool(terminated))


def action_with_noise(networks: NetworksOfSac, observation: numpy.ndarray, device: torch.device) -> numpy.ndarray:
    """지금의 정책에서 잡음을 넣어 뽑은 행동 하나."""
    observations = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        actions, _ = networks.policy.sampled_actions(observations)
    return actions.squeeze(0).cpu().numpy()


def mean_or_nothing(values: list[float]) -> float | str:
    """값이 있으면 평균을, 없으면 빈 글자를 돌려준다(표의 칸을 비워 두기 위해서다)."""
    if not values:
        return ""
    return float(numpy.mean(values))


def row_of_the_log(
    number_of_the_row: int,
    seconds_since_the_start: float,
    happened: WhatHappenedSinceTheLastRow,
    result: ResultOfAnUpdate,
) -> dict[str, object]:
    """표의 한 줄. 평가의 칸은 비워 두고, 평가한 줄에서만 뒤에 채운다."""
    steps_done = number_of_the_row * STEPS_OF_ONE_ROW
    distances_in_centimeters = [
        distance * CENTIMETERS_PER_METER for distance in happened.distances_at_the_end_of_the_targets
    ]
    successes = [float(success) for success in happened.successes_of_the_targets]
    return {
        "number_of_the_row": number_of_the_row,
        "steps_done": steps_done,
        "seconds_since_the_start": round(seconds_since_the_start, 2),
        "steps_per_second": round(steps_done / seconds_since_the_start, 1),
        "mean_sum_of_rewards_of_an_episode": mean_or_nothing(happened.sums_of_rewards_of_the_episodes),
        "mean_distance_at_the_end_of_a_target_with_noise_cm": mean_or_nothing(distances_in_centimeters),
        "fraction_of_successes_with_noise": mean_or_nothing(successes),
        "entropy_coefficient": result.entropy_coefficient,
        "entropy_of_the_policy": result.entropy_of_the_policy,
        "loss_of_the_action_values": result.loss_of_the_action_values,
        "mean_action_value": result.mean_action_value,
        "loss_of_the_policy": result.loss_of_the_policy,
        "mean_distance_of_the_evaluation_cm": "",
        "largest_distance_of_the_evaluation_cm": "",
        "fraction_of_successes_of_the_evaluation": "",
    }


def add_the_evaluation_to(
    row: dict[str, object], policy: SacReachPolicy, environment_of_the_evaluation: So101ReachEnvironment
) -> None:
    """탐색 잡음 없이 정해 둔 목표 30개로 평가하고, 그 결과를 표의 줄에 채운다."""
    results = evaluate_without_noise(policy, environment_of_the_evaluation, EPISODES_OF_AN_EVALUATION_DURING_TRAINING)
    summary = summary_of(results)
    row["mean_distance_of_the_evaluation_cm"] = summary.mean_distance * CENTIMETERS_PER_METER
    row["largest_distance_of_the_evaluation_cm"] = summary.largest_distance * CENTIMETERS_PER_METER
    row["fraction_of_successes_of_the_evaluation"] = summary.fraction_of_successes


def minutes_that_are_left(
    row: dict[str, object], row_printed_before: dict[str, object] | None, number_of_steps_in_all: int
) -> float:
    """앞에 찍은 줄부터 이 줄까지의 속도가 이어진다고 보고, 남은 스텝에 걸릴 시간(분)을 셈한다.

    앞에 찍은 줄이 없으면 처음부터 이 줄까지의 속도로 셈한다.
    """
    steps_before = 0
    seconds_before = 0.0
    if row_printed_before is not None:
        steps_before = int(row_printed_before["steps_done"])
        seconds_before = float(row_printed_before["seconds_since_the_start"])
    steps_done = int(row["steps_done"])
    seconds_of_one_step = (float(row["seconds_since_the_start"]) - seconds_before) / (steps_done - steps_before)
    return (number_of_steps_in_all - steps_done) * seconds_of_one_step / SECONDS_PER_MINUTE


def print_the_row(row: dict[str, object], minutes_left: float) -> None:
    """표의 한 줄에서 몇 가지를 골라 화면에 적는다."""
    line = (
        f"  줄 {row['number_of_the_row']:>4} | 스텝 {row['steps_done']:>9,}"
        f" | {row['seconds_since_the_start']:>7.1f}초 | 1초에 {row['steps_per_second']:>7,.0f}스텝"
        f" | 남은 시간 약 {minutes_left:>3.0f}분"
        f" | 엔트로피 계수 {row['entropy_coefficient']:.4f}"
    )
    if row["mean_distance_of_the_evaluation_cm"] != "":
        line += (
            f" | 평가: 평균 오차 {row['mean_distance_of_the_evaluation_cm']:.2f} cm,"
            f" 가장 큰 오차 {row['largest_distance_of_the_evaluation_cm']:.2f} cm,"
            f" 성공 {row['fraction_of_successes_of_the_evaluation'] * 100:.0f}%"
        )
    print(line, flush=True)


def result_before_the_first_update() -> ResultOfAnUpdate:
    """아직 한 번도 고치지 않았을 때 표에 적을 값(숫자가 아님)."""
    not_a_number = float("nan")
    return ResultOfAnUpdate(not_a_number, not_a_number, not_a_number, not_a_number, not_a_number)


def train(
    number_of_steps: int, seed: int, folder_of_the_output: Path, name_of_the_device: str, settings: SettingsOfSac
) -> None:
    """정해 둔 스텝만큼 학습하고, 표와 정책 파일과 설정값을 폴더에 남긴다."""
    torch.set_num_threads(NUMBER_OF_THREADS_OF_TORCH)
    torch.manual_seed(seed)
    random_numbers = numpy.random.default_rng(seed)
    device = torch.device(name_of_the_device)
    networks = NetworksOfSac(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS, device)
    optimizers = optimizers_for(networks, settings)
    if settings.fixed_entropy_coefficient is not None:
        hold_the_entropy_coefficient_at(networks, settings.fixed_entropy_coefficient)
    capacity = min(settings.size_of_the_memory, number_of_steps)
    memory = MemoryOfExperience(capacity, NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS)
    environment = EnvironmentThatKeepsGoing(seed)
    environment_of_the_evaluation = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    policy = SacReachPolicy(networks.policy)
    number_of_rows = number_of_steps // STEPS_OF_ONE_ROW
    number_of_steps_in_all = number_of_rows * STEPS_OF_ONE_ROW
    folder_of_the_output.mkdir(parents=True, exist_ok=True)
    records = {NAME_OF_SAC: record_of_the_settings(SettingsOfSac(), settings)}
    save_the_records_of_the_settings(records, folder_of_the_output)

    print(f"[학습] SAC, 환경 1개, 스텝마다 묶음 {settings.size_of_a_batch}개로 갱신, 계산하는 곳 {device}")
    print(f"  표의 줄 {number_of_rows}개 = {number_of_steps_in_all:,}스텝, 시드 {seed}")
    print(f"  처음 {settings.steps_before_the_updates:,}스텝은 고르게 뽑은 행동으로 경험만 모음")
    print(f"  PyTorch의 스레드 {torch.get_num_threads()}개")
    print(f"  {line_about_the_settings(SettingsOfSac(), settings)}")
    started_at = time.monotonic()
    result = result_before_the_first_update()
    happened = WhatHappenedSinceTheLastRow()
    row_printed_before = None
    with (folder_of_the_output / NAME_OF_THE_LOG).open("w", newline="", encoding="utf-8") as file_of_the_log:
        writer = csv.DictWriter(file_of_the_log, fieldnames=COLUMNS_OF_THE_LOG)
        writer.writeheader()
        for number_of_the_step in range(1, number_of_steps_in_all + 1):
            if number_of_the_step <= settings.steps_before_the_updates:
                action = random_numbers.uniform(LOWEST_ACTION, HIGHEST_ACTION, size=NUMBER_OF_REACHING_JOINTS)
                action = action.astype(numpy.float32)
            else:
                action = action_with_noise(networks, environment.observation, device)
            experience = environment.step(action, happened)
            memory.add(
                experience.observation,
                experience.action,
                experience.reward,
                experience.next_observation,
                ended_by_itself=experience.ended_by_itself,
            )
            if number_of_the_step > settings.steps_before_the_updates:
                if settings.learning_rates_go_down_to_zero:
                    fraction_left = 1.0 - (number_of_the_step - 1) / number_of_steps_in_all
                    set_the_learning_rates(optimizers, settings, fraction_left)
                batch = memory.random_batch(settings.size_of_a_batch, random_numbers, device)
                result = update_the_networks(networks, optimizers, batch, settings, number_of_the_step, result)
            if number_of_the_step % STEPS_OF_ONE_ROW != 0:
                continue

            number_of_the_row = number_of_the_step // STEPS_OF_ONE_ROW
            row = row_of_the_log(number_of_the_row, time.monotonic() - started_at, happened, result)
            happened = WhatHappenedSinceTheLastRow()
            is_the_last_row = number_of_the_row == number_of_rows
            if number_of_the_row % ROWS_BETWEEN_EVALUATIONS == 0 or is_the_last_row:
                add_the_evaluation_to(row, policy, environment_of_the_evaluation)
            writer.writerow(row)
            file_of_the_log.flush()
            if number_of_the_row % ROWS_BETWEEN_PRINTED_LINES == 0 or is_the_last_row:
                print_the_row(row, minutes_that_are_left(row, row_printed_before, number_of_steps_in_all))
                row_printed_before = row

    facts_of_the_training = {
        "algorithm": NAME_OF_SAC,
        "steps_done": number_of_steps_in_all,
        "seed": seed,
        "seconds_of_the_training": round(time.monotonic() - started_at, 1),
        "version_of_torch": str(torch.__version__),
        "device": str(device),
    }
    file_of_the_policy = folder_of_the_output / NAME_OF_THE_POLICY_FILE
    save_the_sac_policy(policy, file_of_the_policy, facts_of_the_training)
    print(f"[학습] 끝: {facts_of_the_training['seconds_of_the_training']}초. 정책 {file_of_the_policy}")
    print(f"  표 {folder_of_the_output / NAME_OF_THE_LOG}")


def main() -> None:
    arguments = parsed_arguments()
    settings = settings_with_the_changes(SettingsOfSac(), arguments.changes_of_the_settings)
    train(arguments.steps, arguments.seed, arguments.output, arguments.device, settings)


if __name__ == "__main__":
    main()
