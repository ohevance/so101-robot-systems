"""손으로 정육면체 돌리기를 PPO로 학습한다. PPO는 저장소의 것(ppo.py)이고, 물리는 CPU의 스레드가 나눠서 계산한다.

정책은 실제 손에서도 알 수 있는 값(관절 각도, 직전에 보낸 명령, 주기 신호)만 입력으로 받는다. --observe-cube를 주면
카메라로 본 정육면체의 위치와 기울기도 받는다. 크리틱(critic)은 시뮬레이션만 아는 값(정육면체의 속도, 손끝의 위치)까지
받는다. 크리틱은 학습할 때만 쓰므로 실제 손에서 그 값을 몰라도 된다. 이런 방식을 비대칭 액터-크리틱(asymmetric
actor-critic)이라고 한다.

학습할 때는 명령에 무작위 변화를 넣어서 여러 동작을 시도한다. 그때 돌린 바퀴 수로는 정책이 스스로 얼마나 돌리는지 알
수 없다. 그래서 일정한 간격으로, 무작위 변화를 넣지 않고 따로 평가한다. 평가는 마찰과 무게와 모터의 값을 바꾼 손에서
한다. 정책의 실력은 이 평가 결과로 판단한다. 저장하는 정책도 이 평가에서 결과가 가장 좋은 것이다. 마지막
평가(evaluate_cube_rotation_policies.py)는 손의 값과 시작 상태가 다르므로, 좋은 결과를 골랐다는 이유로 숫자가 좋아지지
않는다.

과제의 구성 요소마다 얼마나 도움이 되는지 확인하려면, 하나만 바꿔서 학습한다.
  - 커리큘럼을 쓰지 않는다: --nominal-hand-fraction 0 --full-randomization-fraction 0
  - 주기 신호를 주지 않는다: --without-phase
  - 떨어뜨려도 벌점을 주지 않는다: --without-drop-penalty
  - 실제로 돌아간 각도 대신, 센서로 읽은 회전 속도를 보상으로 쓴다(공개된 과제의 보상): --use-angular-velocity-reward

실행: python train_cube_rotation_with_ppo.py --hand <leap 또는 allex> --output <폴더> [--seed 1] [--steps 30000000]
      [--observe-cube]
"""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy
import torch
from cube_rotation_environment import (
    CUBE_OBSERVATION_SIZE,
    EPISODE_LENGTH_STEPS,
    PHASE_OBSERVATION_SIZE,
    ParallelCubeRotationEnvironment,
    RewardSettings,
)
from evaluate_cube_rotation_policies import MAX_DROP_RATE
from hand_options import add_hand_options, load_selected_hand
from hand_policy import POLICY_FILE_NAME, HandActorCritic, HandPolicy, save_policy
from ppo import (
    CollectedExperience,
    ResultOfAnUpdate,
    RunningAverage,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from rotation_hand import RotationHand

DEFAULT_ENVIRONMENT_STEPS = 30_000_000
DEFAULT_ENVIRONMENT_COUNT = 1024
STEPS_PER_UPDATE = 40
UPDATES_PER_RANDOMIZATION = 5
# 학습할 때 명령에 넣는 무작위 변화의 크기(표준편차). 명령은 -1과 1 사이의 값이다. 돌리는 방법을 찾을 때까지는 크게
# 두고, 그 뒤로는 학습이 끝날 때 마지막 값이 되도록 일정하게 줄인다. 줄이지 않으면 무작위 변화가 있어야만 돌리는
# 정책을 학습해서, 무작위 변화를 빼면 덜 돌린다. 처음부터 줄이면 LEAP 손이 돌리는 방법을 늦게 찾는다.
INITIAL_ACTION_STANDARD_DEVIATION = 0.7
FINAL_ACTION_STANDARD_DEVIATION = 0.25
FULL_EXPLORATION_FRACTION = 0.4
# 처음에는 원래 모델의 손에서만 학습하고, 돌리는 방법을 찾은 뒤에 마찰과 무게와 모터의 값을 환경마다 바꾼다(커리큘럼).
# 처음부터 바꾸면, 아직 학습이 덜 된 손이 정육면체를 절반 넘게 떨어뜨려서 어떤 명령이 정육면체를 돌렸는지 학습하지
# 못한다. 바꾸는 범위는 조금씩 넓힌다.
DEFAULT_NOMINAL_HAND_FRACTION = 0.2
DEFAULT_FULL_RANDOMIZATION_FRACTION = 0.6
RECENT_EPISODE_COUNT = 1024
# 학습 도중의 평가. 명령에 무작위 변화를 넣지 않고, 값을 전체 범위에서 바꾼 손들로 에피소드 128개를 실행한다. 손의
# 값과 시작 상태는 평가할 때마다 같다. 원래 모델의 손으로 평가하면, 값을 바꿔 가며 학습하기 전의 정책이 가장 좋은
# 정책으로 뽑힐 수 있다.
UPDATES_PER_EVALUATION = 50
EVALUATION_EPISODE_COUNT = 128
EVALUATION_SEED = 1
# 전체 학습의 이 비율까지 학습했는데도 정육면체를 거의 돌리지 못하면, 더 학습해도 소용없다고 보고 멈춘다.
PROGRESS_CHECK_FRACTION = 0.3
MIN_REVOLUTIONS_AT_PROGRESS_CHECK = 0.1
# 크리틱은 신경망을 한 번 업데이트할 때 예측을 0.2까지만 바꾼다(clip_range). 떨어뜨렸을 때의 벌점은 5여서, 그대로 두면
# 그 값을 학습하는 데 오래 걸린다. 보상을 모두 10으로 나눠서 크리틱이 예측할 값을 1보다 작게 만든다.
REWARD_SCALE = 0.1
# 한 번 업데이트할 때 정책이 바뀌는 정도의 목표값(이전 정책과의 KL divergence). 목표의 2배보다 많이 바뀌면 학습률을
# 줄이고, 절반보다 적게 바뀌면 늘린다. 알맞은 학습률은 손마다 다르고, 같은 손에서도 학습이 진행되면서 달라진다.
TARGET_KL_DIVERGENCE = 0.03
LEARNING_RATE_FACTOR = 1.5
MIN_LEARNING_RATE = 1e-5
MAX_LEARNING_RATE = 1e-3
TRAINING_LOG_NAME = "training_log.csv"
MILLION = 1_000_000
# 할인율과 엔트로피의 가중치는 LEAP 손의 공개된 과제를 따르고, 나머지는 이 저장소의 PPO에서 쓰던 값이다.
SETTINGS = SettingsOfPpo(
    learning_rate=5e-4,
    learning_rate_goes_down_to_zero=False,
    discount=0.98,
    number_of_minibatches=8,
    number_of_epochs=4,
    weight_of_the_entropy=0.001,
    largest_norm_of_the_gradient=1.0,
)


@dataclass(frozen=True)
class TrainingPlan:
    """학습의 계획. nominal_hand_fraction까지는 원래 모델의 손에서만 학습하고, full_randomization_fraction부터는 값을
    전체 범위에서 바꾼 손으로 학습한다(둘 다 전체 학습에 대한 비율)."""

    settings: SettingsOfPpo
    update_count: int
    nominal_hand_fraction: float
    full_randomization_fraction: float
    # 정책이 카메라로 본 정육면체의 위치와 방향도 입력으로 받는가.
    observes_cube: bool
    # 정책이 1초마다 반복되는 주기 신호(phase)를 입력으로 받는가.
    observes_phase: bool
    seed: int
    # 신경망을 학습시킬 장치(cpu 또는 cuda). 물리는 항상 CPU가 계산한다.
    device: str

    def compute_randomization_scale(self, training_progress: float) -> float:
        """마찰과 무게와 모터의 값을 바꾸는 범위의 크기. 두 비율 사이에서 0부터 1까지 일정하게 커진다."""
        if training_progress >= self.full_randomization_fraction:
            return 1.0
        if training_progress <= self.nominal_hand_fraction:
            return 0.0
        return (training_progress - self.nominal_hand_fraction) / (
            self.full_randomization_fraction - self.nominal_hand_fraction
        )

    def count_excluded_observations(self) -> int:
        """관측의 마지막에서 정책에게 주지 않는 값의 수. 마지막에는 주기 신호, 정육면체의 순서로 들어 있다."""
        if self.observes_cube:
            return 0
        if self.observes_phase:
            return CUBE_OBSERVATION_SIZE
        return PHASE_OBSERVATION_SIZE + CUBE_OBSERVATION_SIZE

    def compute_max_action_standard_deviation(self, training_progress: float) -> float:
        """명령에 넣는 무작위 변화의 표준편차가 넘지 못하는 값."""
        decay_progress = max(0.0, training_progress - FULL_EXPLORATION_FRACTION)
        total_change = FINAL_ACTION_STANDARD_DEVIATION - INITIAL_ACTION_STANDARD_DEVIATION
        change = total_change * decay_progress / (1.0 - FULL_EXPLORATION_FRACTION)
        return INITIAL_ACTION_STANDARD_DEVIATION + change


@dataclass(frozen=True)
class EvaluationResult:
    """명령에 무작위 변화를 넣지 않은 정책이, 값이 서로 다른 손들에서 25초 동안 낸 결과."""

    median_revolutions: float
    drop_rate: float

    def compute_score(self) -> tuple[bool, float]:
        """정책을 비교하는 점수. 떨어뜨린 비율이 기준 이하인 것이 먼저이고, 그 안에서는 많이 돌린 것이 더 좋다."""
        return self.drop_rate <= MAX_DROP_RATE, self.median_revolutions


@dataclass(frozen=True)
class TrainingLogRow:
    update: int
    environment_steps: int
    elapsed_s: float
    evaluation_median_revolutions: float
    evaluation_drop_rate: float
    median_revolutions: float
    revolutions_percentile_90: float
    drop_rate: float
    action_standard_deviation: float
    approximate_kl_divergence: float
    learning_rate: float


class RecentEpisodes:
    """최근에 끝난 에피소드들의 결과. 학습이 진행되는 상태를 확인하는 데 쓴다."""

    def __init__(self) -> None:
        self.revolutions: list[float] = []
        self.is_dropped: list[bool] = []

    def add(self, revolutions: numpy.ndarray, is_dropped: numpy.ndarray) -> None:
        self.revolutions = [*self.revolutions, *revolutions.tolist()][-RECENT_EPISODE_COUNT:]
        self.is_dropped = [*self.is_dropped, *is_dropped.tolist()][-RECENT_EPISODE_COUNT:]


def adapt_learning_rate(learning_rate: float, kl_divergence: float) -> float:
    if kl_divergence > 2.0 * TARGET_KL_DIVERGENCE:
        learning_rate /= LEARNING_RATE_FACTOR
    elif kl_divergence < 0.5 * TARGET_KL_DIVERGENCE:
        learning_rate *= LEARNING_RATE_FACTOR
    return min(max(learning_rate, MIN_LEARNING_RATE), MAX_LEARNING_RATE)


class HandPolicyTrainer:
    """경험을 모으고 신경망을 업데이트하는 일을 반복한다."""

    def __init__(self, environment: ParallelCubeRotationEnvironment, plan: TrainingPlan) -> None:
        self.environment = environment
        self.plan = plan
        self.device = plan.device
        self.completed_updates = 0
        # 첫 에피소드는 환경마다 다른 시점에 끝나게 한다. 그러지 않으면 모은 경험이 모두 에피소드의 같은 시점의 것이
        # 된다.
        environment.episode_steps = environment.random_generator.integers(
            0, EPISODE_LENGTH_STEPS, environment.environment_count
        )
        self.observations, self.privileged_observations = self.observe()
        self.observation_statistics = RunningAverage((self.observations.shape[1],))
        self.privileged_statistics = RunningAverage((self.privileged_observations.shape[1],))
        self.networks = HandActorCritic(
            self.observations.shape[1],
            self.privileged_observations.shape[1],
            environment.hand.motor_count,
            INITIAL_ACTION_STANDARD_DEVIATION,
        ).to(self.device)
        self.optimizer = optimizer_for(self.networks, self.plan.settings)
        self.learning_rate = plan.settings.learning_rate
        self.random_generator = torch.Generator().manual_seed(plan.seed)
        self.recent_episodes = RecentEpisodes()

    def observe(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        all_observations = self.environment.build_observations()
        observations = all_observations[:, : all_observations.shape[1] - self.plan.count_excluded_observations()]
        return observations, self.environment.build_privileged_observations()

    def build_network_input(self, observations: numpy.ndarray, privileged_observations: numpy.ndarray) -> torch.Tensor:
        """두 가지 관측을 각각 정규화해서 하나로 붙인다. 액터는 앞부분만 쓴다."""
        normalized_observations = [
            self.observation_statistics.normalized(observations),
            self.privileged_statistics.normalized(privileged_observations),
        ]
        return torch.as_tensor(
            numpy.concatenate(normalized_observations, axis=1), dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def predict_values(self, observations: torch.Tensor) -> numpy.ndarray:
        return self.networks.value_of(observations).cpu().numpy().astype(numpy.float64)

    def collect_experience(self) -> CollectedExperience:
        observations, actions, log_probabilities = [], [], []
        shape = (STEPS_PER_UPDATE, self.environment.environment_count)
        predicted_values, rewards = numpy.zeros(shape), numpy.zeros(shape)
        is_episode_ended = numpy.zeros(shape, dtype=bool)
        for step in range(STEPS_PER_UPDATE):
            self.observation_statistics.add(self.observations)
            self.privileged_statistics.add(self.privileged_observations)
            network_input = self.build_network_input(self.observations, self.privileged_observations)
            with torch.no_grad():
                distribution = self.networks.distribution_of_the_actions(network_input)
                sampled_actions = distribution.sample()
                log_probabilities.append(distribution.log_prob(sampled_actions).sum(dim=1))
            observations.append(network_input)
            actions.append(sampled_actions)
            predicted_values[step] = self.predict_values(network_input)
            step_result = self.environment.step(sampled_actions.cpu().numpy().astype(numpy.float64))
            rewards[step] = step_result.rewards * REWARD_SCALE
            is_episode_ended[step] = step_result.is_dropped | step_result.is_timed_out
            self.observations, self.privileged_observations = self.observe()
            is_only_timed_out = step_result.is_timed_out & ~step_result.is_dropped
            if is_only_timed_out.any():
                # 시간이 다 되어 끝난 것은 실패가 아니다. 계속했다면 받았을 보상을 크리틱의 예측값으로 더한다.
                future_values = self.predict_values(
                    self.build_network_input(self.observations, self.privileged_observations)
                )
                rewards[step] += self.plan.settings.discount * future_values * is_only_timed_out
            self.reset_ended_episodes(is_episode_ended[step], step_result.revolutions, step_result.is_dropped)
        final_values = self.predict_values(self.build_network_input(self.observations, self.privileged_observations))
        advantages, returns = advantages_and_returns(
            rewards, predicted_values, final_values, is_episode_ended, self.plan.settings
        )
        return CollectedExperience(
            observations=torch.cat(observations),
            actions=torch.cat(actions),
            logarithms_of_the_probabilities=torch.cat(log_probabilities),
            values=self.flatten_to_tensor(predicted_values),
            advantages=self.flatten_to_tensor(advantages),
            returns=self.flatten_to_tensor(returns),
        )

    def flatten_to_tensor(self, values: numpy.ndarray) -> torch.Tensor:
        return torch.as_tensor(values.reshape(-1), dtype=torch.float32, device=self.device)

    def reset_ended_episodes(
        self, is_ended: numpy.ndarray, revolutions: numpy.ndarray, is_dropped: numpy.ndarray
    ) -> None:
        if not is_ended.any():
            return
        self.recent_episodes.add(revolutions[is_ended], is_dropped[is_ended])
        self.environment.reset(numpy.flatnonzero(is_ended))
        self.observations, self.privileged_observations = self.observe()

    def update(self) -> ResultOfAnUpdate:
        training_progress = self.completed_updates / self.plan.update_count
        if self.completed_updates % UPDATES_PER_RANDOMIZATION == 0:
            self.environment.randomize_models(self.plan.compute_randomization_scale(training_progress))
        set_the_learning_rate(self.optimizer, self.learning_rate)
        experience = self.collect_experience()
        self.completed_updates += 1
        update_result = update_the_networks(
            self.networks, self.optimizer, experience, self.plan.settings, self.random_generator
        )
        self.learning_rate = adapt_learning_rate(self.learning_rate, update_result.approximate_divergence)
        self.networks.limit_action_standard_deviation(
            self.plan.compute_max_action_standard_deviation(training_progress)
        )
        return update_result

    def export_policy(self) -> HandPolicy:
        return self.networks.export_policy(self.observation_statistics)


def evaluate_without_noise(hand: RotationHand, policy: HandPolicy, thread_count: int | None) -> EvaluationResult:
    environment = ParallelCubeRotationEnvironment(
        hand,
        EVALUATION_EPISODE_COUNT,
        EVALUATION_SEED,
        randomization_scale=1.0,
        thread_count=thread_count,
    )
    is_dropped = numpy.zeros(environment.environment_count, dtype=bool)
    revolutions = numpy.zeros(environment.environment_count)
    for _ in range(EPISODE_LENGTH_STEPS):
        step_result = environment.step(policy.compute_actions(environment.build_observations()))
        revolutions[~is_dropped] = step_result.revolutions[~is_dropped]
        is_dropped |= step_result.is_dropped
    return EvaluationResult(float(numpy.median(revolutions)), float(is_dropped.mean()))


def make_log_row(
    trainer: HandPolicyTrainer, update_result: ResultOfAnUpdate, evaluation: EvaluationResult, elapsed_s: float
) -> TrainingLogRow:
    revolutions = numpy.array([0.0, *trainer.recent_episodes.revolutions])
    mean_action_standard_deviation = torch.exp(trainer.networks.logarithm_of_the_standard_deviation.detach()).mean()
    return TrainingLogRow(
        update=trainer.completed_updates,
        environment_steps=trainer.completed_updates * trainer.environment.environment_count * STEPS_PER_UPDATE,
        elapsed_s=round(elapsed_s, 1),
        evaluation_median_revolutions=round(evaluation.median_revolutions, 3),
        evaluation_drop_rate=round(evaluation.drop_rate, 4),
        median_revolutions=round(float(numpy.median(revolutions)), 3),
        revolutions_percentile_90=round(float(numpy.percentile(revolutions, 90)), 3),
        drop_rate=round(float(numpy.mean([False, *trainer.recent_episodes.is_dropped])), 4),
        action_standard_deviation=round(float(mean_action_standard_deviation), 4),
        approximate_kl_divergence=round(update_result.approximate_divergence, 5),
        learning_rate=trainer.learning_rate,
    )


def print_log_row(row: TrainingLogRow) -> None:
    print(
        f"  {row.environment_steps / MILLION:6.1f}M 스텝 {row.elapsed_s:6.0f}초 | 25초에 돌린 바퀴 수의 중앙값 "
        f"{row.evaluation_median_revolutions:5.2f}(떨어뜨린 비율 {row.evaluation_drop_rate:4.0%}), "
        f"무작위 변화를 넣으면 {row.median_revolutions:5.2f}(떨어뜨린 비율 {row.drop_rate:4.0%}) | "
        f"초당 {row.environment_steps / max(row.elapsed_s, 1.0):,.0f}스텝",
        flush=True,
    )


def stop_if_nothing_was_learned(row: TrainingLogRow) -> None:
    max_median_revolutions = max(row.median_revolutions, row.evaluation_median_revolutions)
    if max_median_revolutions < MIN_REVOLUTIONS_AT_PROGRESS_CHECK:
        raise SystemExit(
            f"멈춤: {row.environment_steps / MILLION:.1f}M 스텝을 학습했지만, 명령에 무작위 변화를 넣어도 넣지 않아도 "
            f"25초에 돌린 바퀴 수의 중앙값이 {max_median_revolutions:.2f}입니다"
            f"(기준 {MIN_REVOLUTIONS_AT_PROGRESS_CHECK} 이상). 학습을 끝냅니다."
        )


def save_log_as_csv(rows: list[TrainingLogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(TrainingLogRow)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="손으로 정육면체 돌리기를 PPO로 학습한다.")
    add_hand_options(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=DEFAULT_ENVIRONMENT_STEPS)
    parser.add_argument("--environments", type=int, default=DEFAULT_ENVIRONMENT_COUNT)
    parser.add_argument(
        "--nominal-hand-fraction",
        type=float,
        default=DEFAULT_NOMINAL_HAND_FRACTION,
        help="전체 학습 가운데, 원래 모델의 손에서만 학습하는 앞부분의 비율",
    )
    parser.add_argument(
        "--full-randomization-fraction",
        type=float,
        default=DEFAULT_FULL_RANDOMIZATION_FRACTION,
        help="값을 바꾸는 범위가 전체가 되는 시점(전체 학습에 대한 비율). 둘 다 0이면 처음부터 전체 범위에서 바꾼다",
    )
    parser.add_argument("--observe-cube", action="store_true", help="정책에 카메라로 본 정육면체의 위치와 방향도 준다")
    parser.add_argument("--without-phase", action="store_true", help="정책에 주기 신호(phase)를 주지 않는다")
    parser.add_argument("--without-drop-penalty", action="store_true", help="떨어뜨려도 벌점을 주지 않는다")
    parser.add_argument(
        "--use-angular-velocity-reward",
        action="store_true",
        help="실제로 돌아간 각도 대신, 공개된 과제처럼 스텝이 끝날 때 센서로 읽은 회전 속도를 보상으로 쓴다",
    )
    parser.add_argument(
        "--skip-progress-check",
        action="store_true",
        help="전체의 30%%를 학습한 뒤에 멈출지 판단하는 일을 하지 않는다(아주 짧게 실행해 볼 때)",
    )
    parser.add_argument("--entropy-weight", type=float, default=SETTINGS.weight_of_the_entropy)
    parser.add_argument("--threads", type=int, default=None, help="물리를 계산할 CPU 스레드의 수")
    parser.add_argument("--device", default="cpu", help="신경망을 학습시킬 장치")
    arguments = parser.parse_args()
    if arguments.observe_cube and arguments.without_phase:
        parser.error("--observe-cube와 --without-phase는 함께 쓸 수 없습니다.")
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    hand = load_selected_hand(arguments)
    reward_settings = RewardSettings(uses_actual_rotation=not arguments.use_angular_velocity_reward)
    if arguments.without_drop_penalty:
        reward_settings = replace(reward_settings, drop_penalty_radps=0.0)
    environment = ParallelCubeRotationEnvironment(
        hand, arguments.environments, arguments.seed, thread_count=arguments.threads, reward_settings=reward_settings
    )
    update_count = arguments.steps // (arguments.environments * STEPS_PER_UPDATE)
    plan = TrainingPlan(
        settings=replace(SETTINGS, weight_of_the_entropy=arguments.entropy_weight),
        update_count=update_count,
        nominal_hand_fraction=arguments.nominal_hand_fraction,
        full_randomization_fraction=arguments.full_randomization_fraction,
        observes_cube=arguments.observe_cube,
        observes_phase=not arguments.without_phase,
        seed=arguments.seed,
        device=arguments.device,
    )
    trainer = HandPolicyTrainer(environment, plan)
    progress_check_update = max(1, round(update_count * PROGRESS_CHECK_FRACTION))
    rows: list[TrainingLogRow] = []
    best_score = (False, -math.inf)
    saved_policy_environment_steps = 0
    start_time_s = time.monotonic()
    for update in range(1, update_count + 1):
        update_result = trainer.update()
        if update % UPDATES_PER_EVALUATION == 0 or update in (progress_check_update, update_count):
            evaluation = evaluate_without_noise(hand, trainer.export_policy(), arguments.threads)
            rows.append(make_log_row(trainer, update_result, evaluation, time.monotonic() - start_time_s))
            print_log_row(rows[-1])
            save_log_as_csv(rows, arguments.output / TRAINING_LOG_NAME)
            if evaluation.compute_score() > best_score:
                best_score = evaluation.compute_score()
                saved_policy_environment_steps = rows[-1].environment_steps
                save_policy(trainer.export_policy(), arguments.output / POLICY_FILE_NAME)
        if update == progress_check_update and not arguments.skip_progress_check:
            stop_if_nothing_was_learned(rows[-1])
    facts = {
        "hand": arguments.hand,
        "seed": arguments.seed,
        "environment_steps": rows[-1].environment_steps,
        "saved_policy_environment_steps": saved_policy_environment_steps,
        "environment_count": arguments.environments,
        "nominal_hand_fraction": arguments.nominal_hand_fraction,
        "full_randomization_fraction": arguments.full_randomization_fraction,
        "observes_cube": arguments.observe_cube,
        "observes_phase": not arguments.without_phase,
        **asdict(reward_settings),
        "entropy_weight": arguments.entropy_weight,
        "elapsed_s": rows[-1].elapsed_s,
        "network_device": arguments.device,
    }
    text = json.dumps(facts, ensure_ascii=False, indent=2) + "\n"
    (arguments.output / "facts_of_the_training.json").write_text(text, encoding="utf-8")
    print(f"[손] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
