"""팔 뻗기(so101_reach_environment.py)를 SAC(sac.py)로 학습한다.

환경 하나를 한 스텝씩 실행하면서 경험을 저장하고, 저장한 경험에서 256개를 무작위로 골라 스텝마다 신경망을
업데이트한다. 처음 5,000스텝은 무작위로 고른 명령으로 경험만 모은다.
2,048스텝마다 학습 기록 표(training_log.csv)에 한 줄씩 적고, 일정한 간격마다 탐색 잡음 없이 평가한 오차도 적는다.
끝나면 정책을 파일(policy.pt)로 저장한다.

설정값(하이퍼파라미터)은 --setting 이름=값 으로 바꾼다. 이름은 sac.py의 SacSettings에 있다.

실행: python train_reach_policy_with_sac.py --output <결과를 저장할 폴더> [--steps 307200] [--seed 1] [--device cpu]
      [--setting discount=0.9]
"""

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import torch
from command_line_settings import (
    add_settings_argument,
    apply_setting_changes,
    describe_settings,
    make_settings_record,
    save_settings_records,
)
from sac import (
    ReplayBuffer,
    SacNetworks,
    SacSettings,
    UpdateResult,
    fix_entropy_coefficient,
    make_optimizers,
    set_learning_rates,
    update_networks,
)
from so101_reach_environment import (
    OBSERVATION_SIZE,
    REACHING_JOINT_COUNT,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    SAC_NAME,
    SacReachPolicy,
    evaluate_without_noise,
    save_sac_policy,
    summarize_results,
)
from so101_table_environment import HIGHEST_ACTION, LOWEST_ACTION

DEFAULT_STEP_COUNT = 307_200
DEFAULT_SEED = 1
CPU_DEVICE_NAME = "cpu"
# PyTorch가 CPU에서 계산에 쓰는 스레드의 수. PPO의 학습과 같은 조건이 되도록 1로 정한다.
TORCH_THREAD_COUNT = 1
# 표의 한 줄에 해당하는 스텝의 수. PPO의 업데이트 한 번(환경 8개 x 256스텝)과 같게 해서 두 표를 같은 간격으로
# 비교한다.
STEPS_PER_ROW = 2_048
EVALUATION_INTERVAL_ROWS = 10
TRAINING_EVALUATION_EPISODE_COUNT = 10
PRINT_INTERVAL_ROWS = 5
LOG_FILE_NAME = "training_log.csv"
CENTIMETERS_PER_METER = 100.0
SECONDS_PER_MINUTE = 60.0
LOG_COLUMNS = (
    "row",
    "environment_steps",
    "elapsed_s",
    "steps_per_second",
    "mean_episode_return",
    "mean_final_error_with_noise_cm",
    "success_rate_with_noise",
    "entropy_coefficient",
    "policy_entropy",
    "action_value_loss",
    "mean_action_value",
    "policy_loss",
    "evaluation_mean_error_cm",
    "evaluation_max_error_cm",
    "evaluation_success_rate",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기를 SAC로 학습한다.")
    parser.add_argument("--output", type=Path, required=True, help="표와 정책 파일을 저장할 폴더")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEP_COUNT, help="학습에 쓸 환경 스텝의 수")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="난수의 시드")
    parser.add_argument("--device", default=CPU_DEVICE_NAME, help="신경망을 계산할 장치: cpu 또는 cuda")
    add_settings_argument(parser)
    return parser.parse_args()


@dataclass
class RowRecord:
    """표의 직전 줄을 적은 뒤로 끝난 에피소드와 목표의 결과."""

    episode_returns: list[float] = field(default_factory=list)
    final_distances_m: list[float] = field(default_factory=list)
    target_successes: list[bool] = field(default_factory=list)


@dataclass
class ExperienceStep:
    """환경을 한 스텝 실행해서 얻은 경험. 버퍼에 그대로 저장한다."""

    observation: numpy.ndarray
    action: numpy.ndarray
    reward: float
    next_observation: numpy.ndarray
    is_terminated: bool


class AutoResetEnvironment:
    """환경 하나를 한 스텝씩 실행한다. 에피소드가 끝나면 바로 새 에피소드를 시작한다."""

    def __init__(self, seed: int) -> None:
        self.environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
        self.observation, _ = self.environment.reset(seed=seed)
        self.episode_reward_sum = 0.0

    def step(self, action: numpy.ndarray, rollout_record: RowRecord) -> ExperienceStep:
        """명령 하나를 주고, 얻은 경험을 돌려준다. self.observation은 다음 스텝에 쓸 관측으로 바뀐다.

        돌려주는 '다음 관측'은 에피소드가 끝난 스텝에서도 그 에피소드의 마지막 관측이다(새 에피소드의 첫 관측이 아니다).
        """
        previous_observation = self.observation
        next_observation, reward, terminated, truncated, information = self.environment.step(action)
        self.episode_reward_sum += reward
        if information["time_for_this_target_is_over"]:
            rollout_record.final_distances_m.append(information["distance_m"])
            rollout_record.target_successes.append(information["is_success"])
        self.observation = next_observation
        if terminated or truncated:
            rollout_record.episode_returns.append(self.episode_reward_sum)
            self.episode_reward_sum = 0.0
            self.observation, _ = self.environment.reset()
        return ExperienceStep(previous_observation, action, float(reward), next_observation, bool(terminated))


def sample_action(networks: SacNetworks, observation: numpy.ndarray, device: torch.device) -> numpy.ndarray:
    """지금의 정책이 잡음을 넣어 무작위로 고른 명령 하나."""
    observations = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        actions, _ = networks.policy.sample_actions(observations)
    return actions.squeeze(0).cpu().numpy()


def compute_mean_or_blank(values: list[float]) -> float | str:
    """값이 있으면 평균을, 없으면 빈 글자를 돌려준다(표의 칸을 비워 두기 위해서다)."""
    if not values:
        return ""
    return float(numpy.mean(values))


def make_log_row(
    row_number: int,
    elapsed_s: float,
    rollout_record: RowRecord,
    result: UpdateResult,
) -> dict[str, object]:
    """학습 기록 표의 한 줄. 평가의 열은 비워 두고, 평가한 줄에서만 나중에 채운다."""
    completed_steps = row_number * STEPS_PER_ROW
    final_errors_cm = [distance * CENTIMETERS_PER_METER for distance in rollout_record.final_distances_m]
    successes = [float(success) for success in rollout_record.target_successes]
    return {
        "row": row_number,
        "environment_steps": completed_steps,
        "elapsed_s": round(elapsed_s, 2),
        "steps_per_second": round(completed_steps / elapsed_s, 1),
        "mean_episode_return": compute_mean_or_blank(rollout_record.episode_returns),
        "mean_final_error_with_noise_cm": compute_mean_or_blank(final_errors_cm),
        "success_rate_with_noise": compute_mean_or_blank(successes),
        "entropy_coefficient": result.entropy_coefficient,
        "policy_entropy": result.policy_entropy,
        "action_value_loss": result.action_value_loss,
        "mean_action_value": result.mean_action_value,
        "policy_loss": result.policy_loss,
        "evaluation_mean_error_cm": "",
        "evaluation_max_error_cm": "",
        "evaluation_success_rate": "",
    }


def add_evaluation_results(
    row: dict[str, object], policy: SacReachPolicy, evaluation_environment: So101ReachEnvironment
) -> None:
    """탐색 잡음 없이 미리 정한 목표 30개로 평가하고, 그 결과를 표의 줄에 채운다."""
    results = evaluate_without_noise(policy, evaluation_environment, TRAINING_EVALUATION_EPISODE_COUNT)
    summary = summarize_results(results)
    row["evaluation_mean_error_cm"] = summary.mean_distance_m * CENTIMETERS_PER_METER
    row["evaluation_max_error_cm"] = summary.max_distance_m * CENTIMETERS_PER_METER
    row["evaluation_success_rate"] = summary.success_rate


def estimate_remaining_minutes(
    row: dict[str, object], previous_printed_row: dict[str, object] | None, total_step_count: int
) -> float:
    """직전에 출력한 줄부터 이 줄까지의 속도가 계속된다고 보고, 남은 스텝에 걸릴 시간(분)을 계산한다.

    직전에 출력한 줄이 없으면 처음부터 이 줄까지의 속도로 계산한다.
    """
    previous_steps = 0
    previous_elapsed_s = 0.0
    if previous_printed_row is not None:
        previous_steps = int(previous_printed_row["environment_steps"])
        previous_elapsed_s = float(previous_printed_row["elapsed_s"])
    completed_steps = int(row["environment_steps"])
    seconds_per_step = (float(row["elapsed_s"]) - previous_elapsed_s) / (completed_steps - previous_steps)
    return (total_step_count - completed_steps) * seconds_per_step / SECONDS_PER_MINUTE


def print_row(row: dict[str, object], remaining_minutes: float) -> None:
    """표의 한 줄에서 몇 가지를 골라 화면에 출력한다."""
    line = (
        f"  줄 {row['row']:>4} | 스텝 {row['environment_steps']:>9,}"
        f" | {row['elapsed_s']:>7.1f}초 | 1초에 {row['steps_per_second']:>7,.0f}스텝"
        f" | 남은 시간 약 {remaining_minutes:>3.0f}분"
        f" | 엔트로피 계수 {row['entropy_coefficient']:.4f}"
    )
    if row["evaluation_mean_error_cm"] != "":
        line += (
            f" | 평가: 평균 오차 {row['evaluation_mean_error_cm']:.2f} cm,"
            f" 최대 오차 {row['evaluation_max_error_cm']:.2f} cm,"
            f" 성공 {row['evaluation_success_rate'] * 100:.0f}%"
        )
    print(line, flush=True)


def make_empty_result() -> UpdateResult:
    """아직 한 번도 업데이트하지 않았을 때 표에 적을 값(숫자가 아님)."""
    nan_value = float("nan")
    return UpdateResult(nan_value, nan_value, nan_value, nan_value, nan_value)


def train(step_count: int, seed: int, output_directory: Path, device_name: str, settings: SacSettings) -> None:
    """정해진 스텝만큼 학습하고, 표와 정책 파일과 설정값을 폴더에 저장한다."""
    torch.set_num_threads(TORCH_THREAD_COUNT)
    torch.manual_seed(seed)
    random_generator = numpy.random.default_rng(seed)
    device = torch.device(device_name)
    networks = SacNetworks(OBSERVATION_SIZE, REACHING_JOINT_COUNT, device)
    optimizers = make_optimizers(networks, settings)
    if settings.fixed_entropy_coefficient is not None:
        fix_entropy_coefficient(networks, settings.fixed_entropy_coefficient)
    capacity = min(settings.replay_buffer_size, step_count)
    replay_buffer = ReplayBuffer(capacity, OBSERVATION_SIZE, REACHING_JOINT_COUNT)
    environment = AutoResetEnvironment(seed)
    evaluation_environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    policy = SacReachPolicy(networks.policy)
    row_count = step_count // STEPS_PER_ROW
    total_step_count = row_count * STEPS_PER_ROW
    output_directory.mkdir(parents=True, exist_ok=True)
    records = {SAC_NAME: make_settings_record(SacSettings(), settings)}
    save_settings_records(records, output_directory)

    print(f"[학습] SAC, 환경 1개, 스텝마다 경험 {settings.batch_size}개로 업데이트, 계산하는 장치 {device}")
    print(f"  표의 줄 {row_count}개 = {total_step_count:,}스텝, 시드 {seed}")
    print(f"  처음 {settings.warmup_step_count:,}스텝은 무작위로 고른 명령으로 경험만 모음")
    print(f"  PyTorch의 스레드 {torch.get_num_threads()}개")
    print(f"  {describe_settings(SacSettings(), settings)}")
    start_time_s = time.monotonic()
    result = make_empty_result()
    rollout_record = RowRecord()
    previous_printed_row = None
    with (output_directory / LOG_FILE_NAME).open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        for step_number in range(1, total_step_count + 1):
            if step_number <= settings.warmup_step_count:
                action = random_generator.uniform(LOWEST_ACTION, HIGHEST_ACTION, size=REACHING_JOINT_COUNT)
                action = action.astype(numpy.float32)
            else:
                action = sample_action(networks, environment.observation, device)
            experience = environment.step(action, rollout_record)
            replay_buffer.add(
                experience.observation,
                experience.action,
                experience.reward,
                experience.next_observation,
                is_terminated=experience.is_terminated,
            )
            if step_number > settings.warmup_step_count:
                if settings.are_learning_rates_annealed:
                    remaining_fraction = 1.0 - (step_number - 1) / total_step_count
                    set_learning_rates(optimizers, settings, remaining_fraction)
                batch = replay_buffer.sample_batch(settings.batch_size, random_generator, device)
                result = update_networks(networks, optimizers, batch, settings, step_number, result)
            if step_number % STEPS_PER_ROW != 0:
                continue

            row_number = step_number // STEPS_PER_ROW
            row = make_log_row(row_number, time.monotonic() - start_time_s, rollout_record, result)
            rollout_record = RowRecord()
            is_last_row = row_number == row_count
            if row_number % EVALUATION_INTERVAL_ROWS == 0 or is_last_row:
                add_evaluation_results(row, policy, evaluation_environment)
            writer.writerow(row)
            log_file.flush()
            if row_number % PRINT_INTERVAL_ROWS == 0 or is_last_row:
                print_row(row, estimate_remaining_minutes(row, previous_printed_row, total_step_count))
                previous_printed_row = row

    training_facts = {
        "algorithm": SAC_NAME,
        "environment_steps": total_step_count,
        "seed": seed,
        "training_time_s": round(time.monotonic() - start_time_s, 1),
        "torch_version": str(torch.__version__),
        "device": str(device),
    }
    policy_file = output_directory / NAME_OF_THE_POLICY_FILE
    save_sac_policy(policy, policy_file, training_facts)
    print(f"[학습] 끝: {training_facts['training_time_s']}초. 정책 {policy_file}")
    print(f"  표 {output_directory / LOG_FILE_NAME}")


def main() -> None:
    arguments = parse_arguments()
    settings = apply_setting_changes(SacSettings(), arguments.setting_changes)
    train(arguments.steps, arguments.seed, arguments.output, arguments.device, settings)


if __name__ == "__main__":
    main()
