"""시범을 그대로 따라갈수록 많이 받는 보상(모방 보상)만으로 정책을 PPO로 학습한다.

과제의 단계별 보상을 사람이 설계하지 않는다.
따라 할 기준 동작(reference)은 실제 팔의 시범을 시뮬레이션에서 재생한 동작이다.
--motor-randomization-spread를 1보다 크게 하면 에피소드마다 모터의 값을 조금씩 바꾼다(도메인 랜덤화).

    python train_tracking_policy_with_ppo.py --scene <장면 json> --motors <모터 json> --output <결과 폴더> --seed 1
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy
import torch
from demonstration_selection import collect_successful_demonstrations, save_demonstration_csv
from demonstration_tracking_environment import (
    TRACKING_OBSERVATION_SIZE,
    DemonstrationTrackingEnvironment,
    build_reference_motions,
)
from motors_of_the_so101 import MotorsOfTheTraining, load_the_motors
from normalized_policy import NormalizedPolicy, make_policy, save_policy
from ppo import (
    CollectedExperience,
    ScaleOfTheRewards,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from real_table_environment import build_real_table, load_scene
from so101_pick_environments import NUMBER_OF_JOINTS

ENVIRONMENT_COUNT = 256
STEPS_PER_ROLLOUT = 48
STEPS_PER_UPDATE = ENVIRONMENT_COUNT * STEPS_PER_ROLLOUT
DEFAULT_TRAINING_STEPS = 10_000_000
INITIAL_LOG_STANDARD_DEVIATION = -0.5
PPO_SETTINGS = SettingsOfPpo(number_of_minibatches=6, number_of_epochs=5)
UPDATES_BETWEEN_LOG_LINES = 10
TRACKING_POLICY_FILE_NAME = "follower.pt"
TRAINING_LOG_NAME = "training_log.csv"
REFERENCE_CSV_NAME = "references.csv"
MILLION = 1_000_000
CENTIMETERS_PER_METER = 100.0


@dataclass
class RolloutStatistics:
    """학습 데이터를 수집하는 동안 환경들에 대해 평균한 값. 스텝마다 값이 하나씩이다."""

    mean_rewards: list[float] = field(default_factory=list)
    terminated_fractions: list[float] = field(default_factory=list)
    joint_errors_rad: list[float] = field(default_factory=list)
    hand_errors_m: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class TrainingLogRow:
    update: int
    environment_steps: int
    elapsed_s: float
    mean_step_reward: float
    early_terminations_per_episode_second: float
    joint_error_deg: float
    hand_error_cm: float
    action_standard_deviation: float
    approximate_kl_divergence: float


def convert_to_tensor(values: numpy.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


def collect_rollout(
    policy: NormalizedPolicy, environment: DemonstrationTrackingEnvironment, reward_scaler: ScaleOfTheRewards
) -> tuple[CollectedExperience, RolloutStatistics]:
    """지금의 정책으로 모든 환경을 48스텝 실행해서 학습 데이터를 수집한다."""
    environment_count = environment.environment_count
    rollout_shape = (STEPS_PER_ROLLOUT, environment_count)
    observations = numpy.zeros((*rollout_shape, TRACKING_OBSERVATION_SIZE), dtype=numpy.float32)
    actions = numpy.zeros((*rollout_shape, NUMBER_OF_JOINTS), dtype=numpy.float32)
    log_probabilities = numpy.zeros(rollout_shape)
    values = numpy.zeros(rollout_shape)
    rewards = numpy.zeros(rollout_shape)
    is_done = numpy.zeros(rollout_shape, dtype=bool)
    statistics = RolloutStatistics()
    networks = policy.networks
    normalizer = policy.observation_normalizer
    for step in range(STEPS_PER_ROLLOUT):
        policy_observation = environment.observations()
        normalizer.add(policy_observation)
        observations[step] = normalizer.normalized(policy_observation)
        with torch.no_grad():
            distribution = networks.distribution_of_the_actions(convert_to_tensor(observations[step]))
            sampled_actions = distribution.sample()
            log_probabilities[step] = distribution.log_prob(sampled_actions).sum(dim=1).numpy()
            values[step] = networks.value_of(convert_to_tensor(observations[step])).numpy()
        actions[step] = sampled_actions.numpy()
        result = environment.step(actions[step])
        is_done_now = result.is_terminated | result.is_truncated
        rewards[step] = reward_scaler.scaled(result.rewards, is_done_now)
        # 기준 동작이 끝나서 끝난 에피소드에는, 계속했다면 받았을 보상의 예측값(크리틱의 출력)을 더한다.
        # 기준 동작에서 벗어나서 끝난 에피소드에는 더하지 않는다.
        rewards[step, result.is_truncated] += PPO_SETTINGS.discount * values[step, result.is_truncated]
        is_done[step] = is_done_now
        statistics.mean_rewards.append(float(result.rewards.mean()))
        statistics.terminated_fractions.append(float(result.is_terminated.mean()))
        statistics.joint_errors_rad.append(float(result.joint_errors_rad.mean()))
        statistics.hand_errors_m.append(float(result.hand_errors_m.mean()))
        if is_done_now.any():
            environment.reset_to_random_reference_states(numpy.flatnonzero(is_done_now))
    with torch.no_grad():
        last_values = networks.value_of(convert_to_tensor(normalizer.normalized(environment.observations()))).numpy()
    advantages, returns = advantages_and_returns(rewards, values, last_values, is_done, PPO_SETTINGS)
    sample_count = STEPS_PER_ROLLOUT * environment_count
    experience = CollectedExperience(
        observations=convert_to_tensor(observations.reshape(sample_count, TRACKING_OBSERVATION_SIZE)),
        actions=convert_to_tensor(actions.reshape(sample_count, NUMBER_OF_JOINTS)),
        logarithms_of_the_probabilities=convert_to_tensor(log_probabilities.reshape(sample_count)),
        values=convert_to_tensor(values.reshape(sample_count)),
        advantages=convert_to_tensor(advantages.reshape(sample_count)),
        returns=convert_to_tensor(returns.reshape(sample_count)),
    )
    return experience, statistics


def save_training_log(log_rows: list[TrainingLogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TrainingLogRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in log_rows:
            writer.writerow(asdict(row))


def main() -> None:
    parser = argparse.ArgumentParser(description="시범을 따라갈수록 많이 받는 보상으로 정책을 학습한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="물리 시뮬레이션에 쓸 CPU 스레드의 수")
    parser.add_argument("--motor-randomization-spread", type=float, default=1.0)
    parser.add_argument("--max-delay-steps", type=int, default=0)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    scene = load_scene(arguments.scene)
    motors = load_the_motors(arguments.motors)
    demonstrations = collect_successful_demonstrations(scene, motors, arguments.threads)
    save_demonstration_csv(demonstrations, arguments.output / REFERENCE_CSV_NAME)
    print(f"기준 동작으로 쓰는 시범 {len(demonstrations)}개", flush=True)
    environment = DemonstrationTrackingEnvironment(
        ENVIRONMENT_COUNT,
        arguments.seed,
        build_real_table(scene, motors),
        build_reference_motions(demonstrations),
        MotorsOfTheTraining(motors, arguments.motor_randomization_spread, arguments.max_delay_steps),
        thread_count=arguments.threads,
    )
    policy = make_policy(TRACKING_OBSERVATION_SIZE, INITIAL_LOG_STANDARD_DEVIATION)
    optimizer = optimizer_for(policy.networks, PPO_SETTINGS)
    reward_scaler = ScaleOfTheRewards(ENVIRONMENT_COUNT, PPO_SETTINGS.discount)
    sample_order_generator = torch.Generator()
    sample_order_generator.manual_seed(arguments.seed)
    log_rows: list[TrainingLogRow] = []
    update_count = arguments.steps // STEPS_PER_UPDATE
    start_time_s = time.monotonic()
    for update in range(1, update_count + 1):
        set_the_learning_rate(optimizer, PPO_SETTINGS.learning_rate * (1.0 - (update - 1) / update_count))
        experience, statistics = collect_rollout(policy, environment, reward_scaler)
        result = update_the_networks(policy.networks, optimizer, experience, PPO_SETTINGS, sample_order_generator)
        row = TrainingLogRow(
            update=update,
            environment_steps=update * STEPS_PER_UPDATE,
            elapsed_s=round(time.monotonic() - start_time_s, 1),
            mean_step_reward=float(numpy.mean(statistics.mean_rewards)),
            early_terminations_per_episode_second=float(numpy.mean(statistics.terminated_fractions)) * 30.0,
            joint_error_deg=float(numpy.rad2deg(numpy.mean(statistics.joint_errors_rad))),
            hand_error_cm=float(numpy.mean(statistics.hand_errors_m)) * CENTIMETERS_PER_METER,
            action_standard_deviation=float(
                torch.exp(policy.networks.logarithm_of_the_standard_deviation.detach()).mean()
            ),
            approximate_kl_divergence=result.approximate_divergence,
        )
        log_rows.append(row)
        if update % UPDATES_BETWEEN_LOG_LINES == 0 or update == update_count:
            print(
                f"  {row.environment_steps / MILLION:5.2f}M 스텝 {row.elapsed_s:6.0f}초 | 기준 동작과의 차이: 관절 "
                f"{row.joint_error_deg:4.1f}도, 손 {row.hand_error_cm:4.1f}cm | 보상 "
                f"{row.mean_step_reward:.2f}(최댓값 1) | 1초 동안 기준 동작에서 벗어나 끝난 환경 "
                f"{row.early_terminations_per_episode_second * 100.0:.1f}%",
                flush=True,
            )
            save_training_log(log_rows, arguments.output / TRAINING_LOG_NAME)
    facts = {
        "seed": arguments.seed,
        "environment_steps": update_count * STEPS_PER_UPDATE,
        "reference_count": len(demonstrations),
        "motor_randomization_spread": arguments.motor_randomization_spread,
        "elapsed_s": log_rows[-1].elapsed_s,
    }
    save_policy(policy, arguments.output / TRACKING_POLICY_FILE_NAME, facts)
    print(f"[시범 따라가기 정책] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
