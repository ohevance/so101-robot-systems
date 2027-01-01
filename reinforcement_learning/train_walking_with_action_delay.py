"""Isaac Lab에서 학습한 보행 정책을 MuJoCo에서 추가로 학습시킨다.

명령(action)이 모터에 늦게 도착해도 넘어지지 않게 하려는 것이다.

Isaac Lab에서 학습할 때는 정책이 낸 명령이 곧바로 모터에 도착했다. 실제 로봇에서는 통신과 계산에 시간이 걸려서 명령이
늦게 도착한다(지연).
여기서는 에피소드마다 지연을 0~3스텝(0~60ms) 사이에서 무작위로 넣어 학습한다. 처음부터 지연을 크게 넣으면 이미 학습한
걷는 법을 잊어버린다. 그래서 지연의 최댓값을 0스텝에서 시작해 3스텝까지 조금씩 올린다(커리큘럼 학습).
보상, 걸으라고 주는 속도, 관측에 넣는 잡음, 로봇을 미는 것은 Isaac Lab에서 학습할 때와 같다.

비교하려고 세 가지 방법(--method)으로 학습할 수 있다.
  no_delay          지연을 넣지 않고 추가 학습한다. MuJoCo에서 더 학습한 것만으로 좋아지는지 확인하는 비교 기준이다.
  delay             지연을 넣어 추가 학습한다. 정책의 입력은 그대로다(직전에 보낸 명령 1개).
  delay_and_memory  지연을 넣어 추가 학습하고, 직전에 보낸 명령 3개를 정책의 입력에 넣는다.

학습 도중에 일정한 간격으로 정책을 평가한다. 이때는 관측에 잡음을 넣지 않고, 명령에도 무작위 값을 더하지 않는다
(학습할 때는 여러 동작을 시도해 보도록 명령에 무작위 값을 더한다).
가장 적게 넘어졌을 때의 정책을 저장한다. 최종 평가는 evaluate_walking_in_mujoco.py로 따로 한다.

실행: python train_walking_with_action_delay.py --robot h1 --method delay_and_memory --output <폴더> [--seed 1]
만드는 파일: policy.pt(액터), networks.pt(액터와 크리틱), training_log.csv, facts_of_the_training.json
"""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy
import torch
from evaluate_walking_in_mujoco import GO2_MANUFACTURER_JOINT_DAMPING
from mujoco_walking_simulation import MAX_ACTION_DELAY_STEPS, SimulationSettings
from parallel_walking_environment import EPISODE_STEPS, ParallelWalkingEnvironment
from ppo import (
    CollectedExperience,
    ResultOfAnUpdate,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from walking_actor_critic import ActorCritic, ObservationLayout, save_checkpoint
from walking_robots import UNITREE_GO2, WALKING_ROBOTS, WalkingRobot

METHOD_NO_DELAY, METHOD_DELAY, METHOD_DELAY_WITH_ACTION_HISTORY = "no_delay", "delay", "delay_and_memory"
DEFAULT_TOTAL_STEPS = 10_000_000
DEFAULT_ENVIRONMENT_COUNT = 1024
ROLLOUT_STEPS = 24
# 전체 학습의 이 비율(40%)이 지났을 때 지연의 최댓값이 3스텝에 이른다. 그 전에는 0스텝에서 3스텝까지 일정하게 올린다.
DELAY_CURRICULUM_END_PROGRESS = 0.4
TRAINING_PUSH_VELOCITY_MPS = 0.5
TRAINING_LOG_NAME = "training_log.csv"
MILLION = 1_000_000
PERCENT = 100.0
EVALUATION_INTERVAL_UPDATES = 40
EVALUATION_EPISODES_PER_DELAY = 32
EVALUATION_SEED = 7
# 신경망을 한 번 업데이트할 때 정책이 바뀌는 정도의 목표값(업데이트 전 정책과의 KL divergence).
# Isaac Lab에서 학습할 때와 같은 값이다.
# 실제로 바뀐 정도가 이 값의 두 배를 넘으면 학습률을 줄이고, 절반에 못 미치면 학습률을 늘린다.
TARGET_KL_DIVERGENCE = 0.01
LEARNING_RATE_ADAPTATION_FACTOR = 1.5
MIN_LEARNING_RATE = 1e-5
MAX_LEARNING_RATE = 1e-3
# Isaac Lab에서 학습할 때의 PPO 설정값(params/agent.yaml)이다. 학습률만 더 작은 값에서 시작한다.
PPO_SETTINGS = SettingsOfPpo(
    learning_rate=1e-4,
    learning_rate_goes_down_to_zero=False,
    discount=0.99,
    lambda_of_the_advantage=0.95,
    number_of_minibatches=4,
    number_of_epochs=5,
    clip_range=0.2,
    weight_of_the_value_loss=1.0,
    weight_of_the_entropy=0.005,
    largest_norm_of_the_gradient=1.0,
)


@dataclass(frozen=True)
class TrainingConfig:
    robot: WalkingRobot
    method: str
    seed: int
    total_updates: int
    thread_count: int | None
    device: str

    def max_action_delay_steps_at(self, progress: float) -> int:
        """지금 넣을 지연의 최댓값(스텝). progress는 학습이 진행된 비율(0~1)이다.

        0스텝에서 시작해, 정해 둔 시점(DELAY_CURRICULUM_END_PROGRESS)까지 한 스텝씩 커진다.
        """
        if self.method == METHOD_NO_DELAY:
            return 0
        curriculum_progress = min(1.0, progress / DELAY_CURRICULUM_END_PROGRESS)
        return math.ceil(MAX_ACTION_DELAY_STEPS * curriculum_progress)


@dataclass(frozen=True)
class DeterministicEvaluation:
    """학습 도중에 한 평가의 결과. 명령에 무작위 값을 더하지 않고 20초씩 걷게 한 것이다.

    fall_rates에는 넘어진 비율이 지연마다 하나씩, 지연이 작은 것부터 들어 있다.
    """

    fall_rates: tuple[float, ...]
    velocity_error_mps: float


@dataclass(frozen=True)
class TrainingLogRow:
    update: int
    environment_steps: int
    elapsed_s: float
    max_action_delay_steps: int
    fall_rate_no_delay: float
    fall_rate_delay_1_step: float
    fall_rate_delay_2_steps: float
    fall_rate_delay_3_steps: float
    velocity_error_mps: float
    mean_step_reward: float
    action_standard_deviation: float
    approximate_kl_divergence: float
    learning_rate: float


def training_settings(robot: WalkingRobot) -> SimulationSettings:
    """추가 학습에 쓸 시뮬레이션 설정. 평가(evaluate_walking_in_mujoco.py)와 같은 설정이다.

    바닥은 Isaac Lab에서 학습할 때처럼 단단하게 하고, Go2는 관절의 움직임을 늦추는 힘(감쇠)을 로봇을 만든 회사의 값으로
    한다.
    """
    joint_damping = None
    if robot == UNITREE_GO2:
        joint_damping = GO2_MANUFACTURER_JOINT_DAMPING
    return SimulationSettings(
        uses_stiff_contact=True, joint_damping=joint_damping, push_velocity_mps=TRAINING_PUSH_VELOCITY_MPS
    )


def adapt_learning_rate(learning_rate: float, kl_divergence: float) -> float:
    if kl_divergence > 2.0 * TARGET_KL_DIVERGENCE:
        learning_rate /= LEARNING_RATE_ADAPTATION_FACTOR
    elif kl_divergence < 0.5 * TARGET_KL_DIVERGENCE:
        learning_rate *= LEARNING_RATE_ADAPTATION_FACTOR
    return min(max(learning_rate, MIN_LEARNING_RATE), MAX_LEARNING_RATE)


class WalkingTrainer:
    """PPO로 보행 정책을 추가 학습시킨다.

    로봇들을 걷게 해서 경험을 모으고, 그 경험으로 신경망을 업데이트하는 일을 반복한다.
    """

    def __init__(self, environment: ParallelWalkingEnvironment, config: TrainingConfig) -> None:
        self.environment = environment
        self.config = config
        joint_count = len(config.robot.joint_names)
        action_history_size = joint_count * (MAX_ACTION_DELAY_STEPS - 1)
        original_size = environment.observations().shape[1] - action_history_size
        self.layout = ObservationLayout(original_size, action_history_size, MAX_ACTION_DELAY_STEPS + 1)
        (pretrained_path,) = config.robot.training_directory.glob("model_*.pt")
        self.actor_critic = ActorCritic(pretrained_path, self.layout).to(config.device)
        self.optimizer = optimizer_for(self.actor_critic, PPO_SETTINGS)
        self.learning_rate = PPO_SETTINGS.learning_rate
        self.random_generator = torch.Generator().manual_seed(config.seed)
        self.completed_updates = 0
        self.mean_step_reward = 0.0
        # 첫 에피소드는 로봇마다 다른 시점에 끝나게 한다. 그러지 않으면 모은 경험이 모두 에피소드의 같은 구간에서만
        # 나온다.
        environment.episode_steps = environment.random_generator.integers(
            0, EPISODE_STEPS, environment.environment_count
        )
        self.observations = self.observe()

    def observe(self) -> torch.Tensor:
        """신경망에 넣을 입력을 만든다. 정책에 넣을 관측 뒤에, 크리틱만 받는 값(지금의 지연)을 이어 붙인다."""
        observations = self.environment.observations()
        if self.config.method != METHOD_DELAY_WITH_ACTION_HISTORY:
            observations[:, self.layout.original_size :] = 0.0
        delay_one_hot = numpy.eye(self.layout.privileged_size)[self.environment.action_delay_steps]
        return torch.as_tensor(
            numpy.concatenate([observations, delay_one_hot], axis=1), dtype=torch.float32, device=self.config.device
        )

    @torch.no_grad()
    def predict_values(self, observations: torch.Tensor) -> numpy.ndarray:
        return self.actor_critic.value_of(observations).cpu().numpy().astype(numpy.float64)

    def collect_rollout(self) -> CollectedExperience:
        observations, actions, log_probabilities = [], [], []
        shape = (ROLLOUT_STEPS, self.environment.environment_count)
        values, rewards = numpy.zeros(shape), numpy.zeros(shape)
        episode_ended = numpy.zeros(shape, dtype=bool)
        for step in range(ROLLOUT_STEPS):
            current_observations = self.observations
            with torch.no_grad():
                distribution = self.actor_critic.distribution_of_the_actions(current_observations)
                sampled_actions = distribution.sample()
                log_probabilities.append(distribution.log_prob(sampled_actions).sum(dim=1))
            observations.append(current_observations)
            actions.append(sampled_actions)
            values[step] = self.predict_values(current_observations)
            step_result = self.environment.step(sampled_actions.cpu().numpy().astype(numpy.float64))
            rewards[step] = step_result.rewards
            episode_ended[step] = step_result.has_fallen | step_result.is_timed_out
            self.observations = self.observe()
            timed_out_only = step_result.is_timed_out & ~step_result.has_fallen
            if timed_out_only.any():
                # 제한 시간이 다 되어 끝난 에피소드는 실패가 아니다.
                # 계속 걸었다면 받았을 보상을 크리틱의 예측값으로 더해 준다.
                rewards[step] += PPO_SETTINGS.discount * self.predict_values(self.observations) * timed_out_only
            if episode_ended[step].any():
                self.environment.reset(numpy.flatnonzero(episode_ended[step]))
                self.observations = self.observe()
        self.mean_step_reward = float(rewards.mean())
        bootstrap_values = self.predict_values(self.observations)
        advantages, returns = advantages_and_returns(rewards, values, bootstrap_values, episode_ended, PPO_SETTINGS)
        return CollectedExperience(
            observations=torch.cat(observations),
            actions=torch.cat(actions),
            logarithms_of_the_probabilities=torch.cat(log_probabilities),
            values=self.flatten(values),
            advantages=self.flatten(advantages),
            returns=self.flatten(returns),
        )

    def flatten(self, array: numpy.ndarray) -> torch.Tensor:
        return torch.as_tensor(array.reshape(-1), dtype=torch.float32, device=self.config.device)

    def advance_curriculum(self) -> None:
        """커리큘럼 학습: 지금까지 업데이트한 횟수에 맞춰, 넣을 지연의 최댓값을 정한다."""
        progress = self.completed_updates / self.config.total_updates
        self.environment.max_action_delay_steps = self.config.max_action_delay_steps_at(progress)

    def update(self) -> ResultOfAnUpdate:
        self.advance_curriculum()
        set_the_learning_rate(self.optimizer, self.learning_rate)
        experience = self.collect_rollout()
        self.completed_updates += 1
        result = update_the_networks(self.actor_critic, self.optimizer, experience, PPO_SETTINGS, self.random_generator)
        self.learning_rate = adapt_learning_rate(self.learning_rate, result.approximate_divergence)
        return result


def evaluate_deterministic(trainer: WalkingTrainer, environment: ParallelWalkingEnvironment) -> DeterministicEvaluation:
    """학습 도중의 평가. 로봇들을 지연별로 같은 수만큼 나눠 20초씩 걷게 한다.

    평가할 때마다 걸으라고 주는 속도, 출발 상태, 미는 시점이 같다. 명령에는 무작위 값을 더하지 않는다.
    """
    environment.random_generator.bit_generator.state = numpy.random.default_rng(EVALUATION_SEED).bit_generator.state
    all_ids = numpy.arange(environment.environment_count)
    environment.reset(all_ids)
    delay_steps = all_ids % (MAX_ACTION_DELAY_STEPS + 1)
    has_fallen = numpy.zeros(environment.environment_count, dtype=bool)
    velocity_errors = []
    for _ in range(EPISODE_STEPS):
        # 환경은 걸으라고 주는 속도를 바꿀 때 지연도 새로 고른다. 그래서 스텝마다 지연을 다시 정해 준다.
        environment.action_delay_steps = delay_steps.copy()
        observations = environment.observations(adds_noise=False)
        if trainer.config.method != METHOD_DELAY_WITH_ACTION_HISTORY:
            observations[:, trainer.layout.original_size :] = 0.0
        with torch.no_grad():
            observation_tensor = torch.as_tensor(observations, dtype=torch.float32, device=trainer.config.device)
            actions = trainer.actor_critic.actor(observation_tensor).cpu().numpy().astype(numpy.float64)
        step_result = environment.step(actions)
        has_fallen |= step_result.has_fallen
        velocity_errors.append(
            float(step_result.velocity_error_mps[~has_fallen].sum()) / max(1, int((~has_fallen).sum()))
        )
    fall_rates = tuple(float(has_fallen[delay_steps == delay].mean()) for delay in range(MAX_ACTION_DELAY_STEPS + 1))
    return DeterministicEvaluation(fall_rates, float(numpy.mean(velocity_errors)))


def make_log_row(
    trainer: WalkingTrainer, result: ResultOfAnUpdate, evaluation: DeterministicEvaluation, elapsed_s: float
) -> TrainingLogRow:
    standard_deviation = torch.exp(trainer.actor_critic.log_action_standard_deviation.detach()).mean()
    fall_rates = [round(fall_rate, 4) for fall_rate in evaluation.fall_rates]
    return TrainingLogRow(
        trainer.completed_updates,
        trainer.completed_updates * trainer.environment.environment_count * ROLLOUT_STEPS,
        round(elapsed_s, 1),
        trainer.environment.max_action_delay_steps,
        *fall_rates,
        velocity_error_mps=round(evaluation.velocity_error_mps, 4),
        mean_step_reward=round(trainer.mean_step_reward, 5),
        action_standard_deviation=round(float(standard_deviation), 4),
        approximate_kl_divergence=round(result.approximate_divergence, 5),
        learning_rate=trainer.learning_rate,
    )


def print_log_row(row: TrainingLogRow) -> None:
    fall_rates = (
        row.fall_rate_no_delay,
        row.fall_rate_delay_1_step,
        row.fall_rate_delay_2_steps,
        row.fall_rate_delay_3_steps,
    )
    fall_rate_text = ", ".join(f"{fall_rate * PERCENT:.0f}%" for fall_rate in fall_rates)
    print(
        f"  {row.environment_steps / MILLION:5.1f}M 스텝 {row.elapsed_s:5.0f}초 | "
        f"지연 최대 {row.max_action_delay_steps}스텝 | "
        f"넘어진 비율(지연 0, 1, 2, 3스텝) {fall_rate_text} | 명령한 속도와의 차이 {row.velocity_error_mps:.3f}m/s | "
        f"보상 {row.mean_step_reward:.4f} | 학습률 {row.learning_rate:.1e}",
        flush=True,
    )


def save_training_log(log_rows: list[TrainingLogRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(log_rows[0])], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in log_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="보행 정책을 추가 학습시킨다. 명령이 늦게 도착해도 넘어지지 않게 한다."
    )
    parser.add_argument("--robot", choices=list(WALKING_ROBOTS), required=True)
    parser.add_argument(
        "--method",
        choices=[METHOD_NO_DELAY, METHOD_DELAY, METHOD_DELAY_WITH_ACTION_HISTORY],
        default=METHOD_DELAY_WITH_ACTION_HISTORY,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument("--environments", type=int, default=DEFAULT_ENVIRONMENT_COUNT)
    parser.add_argument("--threads", type=int, default=None, help="물리 계산에 쓸 CPU 스레드 수")
    parser.add_argument("--device", default="cpu", help="신경망을 학습시킬 장치(cpu 또는 cuda)")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    robot = WALKING_ROBOTS[arguments.robot]
    total_updates = arguments.steps // (arguments.environments * ROLLOUT_STEPS)
    config = TrainingConfig(robot, arguments.method, arguments.seed, total_updates, arguments.threads, arguments.device)
    settings = training_settings(robot)
    environment = ParallelWalkingEnvironment(
        robot, arguments.environments, arguments.seed, settings, thread_count=arguments.threads
    )
    evaluation_environment_count = EVALUATION_EPISODES_PER_DELAY * (MAX_ACTION_DELAY_STEPS + 1)
    evaluation_environment = ParallelWalkingEnvironment(
        robot, evaluation_environment_count, 0, settings, thread_count=arguments.threads
    )
    trainer = WalkingTrainer(environment, config)
    print(
        f"[보행 학습] {robot.name}, {arguments.method}, 시드 {arguments.seed}: 업데이트 {total_updates}번", flush=True
    )
    log_rows: list[TrainingLogRow] = []
    lowest_fall_rate_sum = math.inf
    saved_policy_steps = 0
    start_time = time.monotonic()
    for update in range(1, total_updates + 1):
        result = trainer.update()
        if update % EVALUATION_INTERVAL_UPDATES != 0 and update not in (1, total_updates):
            continue
        evaluation = evaluate_deterministic(trainer, evaluation_environment)
        log_rows.append(make_log_row(trainer, result, evaluation, time.monotonic() - start_time))
        print_log_row(log_rows[-1])
        save_training_log(log_rows, arguments.output / TRAINING_LOG_NAME)
        fall_rate_sum = sum(evaluation.fall_rates)
        if fall_rate_sum <= lowest_fall_rate_sum:
            lowest_fall_rate_sum = fall_rate_sum
            saved_policy_steps = log_rows[-1].environment_steps
            save_checkpoint(trainer.actor_critic, arguments.output)
    summary = {
        "robot": robot.name,
        "method": arguments.method,
        "seed": arguments.seed,
        "environment_steps": log_rows[-1].environment_steps,
        "saved_policy_environment_steps": saved_policy_steps,
        "environments": arguments.environments,
        "elapsed_s": log_rows[-1].elapsed_s,
        "device": arguments.device,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (arguments.output / "facts_of_the_training.json").write_text(text, encoding="utf-8")
    print(f"[보행 학습] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
