"""평평한 바닥에서만 학습한 보행 정책을, 울퉁불퉁한 바닥에서도 걷도록 추가로 학습시킨다.

정책은 바닥의 모양을 입력으로 받지 않는다. 관절의 각도와 몸통의 기울기만 받는다.
에피소드마다 바닥의 높이 차이를 0, 2, 4, 6, 8, 10cm 가운데에서 무작위로 고른다.
처음에는 평평한 바닥(0cm)에서 시작하고, 학습이 진행되면서 고를 수 있는 높이 차이의 최댓값을 10cm까지 조금씩 올린다
(커리큘럼 학습). 지연을 넣어 추가 학습하면서 얻은 것을 잃지 않도록, 명령(action)의 지연(0~60ms)도 계속 무작위로 넣는다.
출발할 때 몸통에 주는 초기 속도는 이전 학습보다 크게 한다. 보상, 걸으라고 주는 속도, 관측의 잡음, 로봇을 미는 것은
이전 학습과 같다.

train_walking_with_action_delay.py의 delay_and_memory 방법으로 학습한 체크포인트(networks.pt, 액터와 크리틱)에서
시작한다.
학습 도중에 일정한 간격으로 바닥 종류마다 정책을 평가하고, 가장 적게 넘어졌을 때의 정책을 저장한다.

실행: python train_walking_on_uneven_terrain.py --robot h1 --start-from <networks.pt가 있는 폴더>
      --output <폴더> [--seed 1]
만드는 파일: policy.pt, networks.pt, training_log.csv, training_facts.json
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from evaluate_walking_in_mujoco import CENTIMETERS_PER_METER, TERRAIN_HEIGHTS_CM
from mujoco_walking_simulation import MAX_ACTION_DELAY_STEPS
from parallel_walking_environment import EPISODE_STEPS, ParallelWalkingEnvironment
from ppo import UpdateResult
from train_walking_with_action_delay import (
    DEFAULT_ENVIRONMENT_COUNT,
    DEFAULT_TOTAL_STEPS,
    EVALUATION_INTERVAL_UPDATES,
    EVALUATION_SEED,
    METHOD_DELAY_WITH_ACTION_HISTORY,
    MILLION,
    PERCENT,
    ROLLOUT_STEPS,
    TRAINING_LOG_NAME,
    TrainingConfig,
    WalkingTrainer,
    make_training_settings,
    save_training_log,
)
from walking_actor_critic import load_checkpoint, save_checkpoint
from walking_robots import WALKING_ROBOTS

METHOD_UNEVEN_TERRAIN = "bumps"
TERRAIN_HEIGHTS_M = (0.0, *(height_cm / CENTIMETERS_PER_METER for height_cm in TERRAIN_HEIGHTS_CM))
# 전체 학습의 이 비율(40%)이 지났을 때 가장 울퉁불퉁한 바닥(10cm)까지 나온다.
# 그 전에는 평평한 바닥에서 시작해 일정하게 올린다.
TERRAIN_CURRICULUM_END_PROGRESS = 0.4
EVALUATION_EPISODES_PER_TERRAIN = 32
# 학습 도중의 평가에서는 로봇을 그룹으로 나눈다. 바닥 종류마다 지연 없이 걷는 그룹이 하나씩 있고, 여기에 평평한 바닥에서
# 지연 40ms(2스텝)로 걷는 그룹을 하나 더한다. 지연을 넣어 추가 학습하면서 얻은 것을 잃지 않았는지 확인하려는 것이다.
FLAT_EVALUATION_DELAY_STEPS = 2
# 학습할 때 출발하는 로봇의 몸통에 주는 초기 속도의 최댓값(m/s, rad/s). 평가할 때는 0.5다.
# 넘어지는 경우가 거의 모두 출발 후 2초 안에 있어서, 학습할 때는 초기 속도를 더 크게 준다.
TRAINING_INITIAL_VELOCITY_RANGE = 0.75
# 에피소드 20초 가운데 출발 직후 구간은 2초뿐이다. 그래서 학습하는 로봇의 3분의 1은 2~4초마다 다시 출발시켜,
# 출발 직후의 상황을 더 자주 학습하게 한다.
SHORT_EPISODE_FRACTION = 1.0 / 3.0
EVALUATION_GROUP_COUNT = len(TERRAIN_HEIGHTS_M) + 1


@dataclass(frozen=True)
class TrainingLogRow:
    update: int
    environment_steps: int
    elapsed_s: float
    max_terrain_height_cm: float
    fall_rate_flat: float
    fall_rate_terrain_2cm: float
    fall_rate_terrain_4cm: float
    fall_rate_terrain_6cm: float
    fall_rate_terrain_8cm: float
    fall_rate_terrain_10cm: float
    fall_rate_flat_delay_2_steps: float
    velocity_error_mps: float
    mean_step_reward: float
    action_standard_deviation: float
    approximate_kl_divergence: float
    learning_rate: float

    def compute_fall_rates(self) -> tuple[float, ...]:
        return (
            self.fall_rate_flat,
            self.fall_rate_terrain_2cm,
            self.fall_rate_terrain_4cm,
            self.fall_rate_terrain_6cm,
            self.fall_rate_terrain_8cm,
            self.fall_rate_terrain_10cm,
            self.fall_rate_flat_delay_2_steps,
        )


def compute_max_terrain_level(progress: float) -> int:
    """지금 고를 수 있는 바닥 종류 가운데 가장 울퉁불퉁한 것의 번호. progress는 학습이 진행된 비율(0~1)이다.

    0번(평평한 바닥)에서 시작해, 정해 둔 시점(TERRAIN_CURRICULUM_END_PROGRESS)까지 하나씩 커진다.
    """
    curriculum_progress = min(1.0, progress / TERRAIN_CURRICULUM_END_PROGRESS)
    return math.ceil((len(TERRAIN_HEIGHTS_M) - 1) * curriculum_progress)


class UnevenTerrainTrainer(WalkingTrainer):
    def advance_curriculum(self) -> None:
        self.environment.max_action_delay_steps = MAX_ACTION_DELAY_STEPS
        self.environment.max_terrain_level = compute_max_terrain_level(
            self.completed_updates / self.config.total_updates
        )


def evaluate_on_every_terrain(
    trainer: WalkingTrainer, environment: ParallelWalkingEnvironment
) -> tuple[numpy.ndarray, float]:
    """학습 도중의 평가. 로봇의 그룹마다 다른 종류의 바닥에서 20초씩 걷게 한다.

    평가할 때마다 걸으라고 주는 속도, 출발 상태, 미는 시점이 같다.
    돌려주는 값은 그룹마다의 넘어진 비율과, 명령한 속도와 실제 속도의 차이(평균)다.
    """
    environment.random_generator.bit_generator.state = numpy.random.default_rng(EVALUATION_SEED).bit_generator.state
    all_ids = numpy.arange(environment.environment_count)
    group_ids = all_ids // EVALUATION_EPISODES_PER_TERRAIN
    is_delay_group = group_ids == len(TERRAIN_HEIGHTS_M)
    environment.reset(all_ids, numpy.where(is_delay_group, 0, group_ids))
    delay_steps = numpy.where(is_delay_group, FLAT_EVALUATION_DELAY_STEPS, 0)
    has_fallen = numpy.zeros(environment.environment_count, dtype=bool)
    velocity_errors = []
    for _ in range(EPISODE_STEPS):
        # 환경은 걸으라고 주는 속도를 바꿀 때 지연도 새로 고른다. 그래서 스텝마다 지연을 다시 정해 준다.
        environment.action_delay_steps = delay_steps.copy()
        observations = environment.make_observations(adds_noise=False)
        with torch.no_grad():
            observation_tensor = torch.as_tensor(observations, dtype=torch.float32, device=trainer.config.device)
            actions = trainer.actor_critic.actor(observation_tensor).cpu().numpy().astype(numpy.float64)
        step_result = environment.step(actions)
        has_fallen |= step_result.has_fallen
        velocity_errors.append(
            float(step_result.velocity_error_mps[~has_fallen].sum()) / max(1, int((~has_fallen).sum()))
        )
    fall_rates = numpy.array([has_fallen[group_ids == group_id].mean() for group_id in range(EVALUATION_GROUP_COUNT)])
    return fall_rates, float(numpy.mean(velocity_errors))


def make_log_row(
    trainer: WalkingTrainer, result: UpdateResult, elapsed_s: float, environment: ParallelWalkingEnvironment
) -> TrainingLogRow:
    fall_rates, velocity_error = evaluate_on_every_terrain(trainer, environment)
    standard_deviation = torch.exp(trainer.actor_critic.log_action_standard_deviation.detach()).mean()
    return TrainingLogRow(
        trainer.completed_updates,
        trainer.completed_updates * trainer.environment.environment_count * ROLLOUT_STEPS,
        round(elapsed_s, 1),
        round(TERRAIN_HEIGHTS_M[trainer.environment.max_terrain_level] * CENTIMETERS_PER_METER, 1),
        *(round(float(fall_rate), 4) for fall_rate in fall_rates),
        velocity_error_mps=round(velocity_error, 4),
        mean_step_reward=round(trainer.mean_step_reward, 5),
        action_standard_deviation=round(float(standard_deviation), 4),
        approximate_kl_divergence=round(result.approximate_kl_divergence, 5),
        learning_rate=trainer.learning_rate,
    )


def print_log_row(row: TrainingLogRow) -> None:
    fall_rate_text = ", ".join(f"{fall_rate * PERCENT:.0f}%" for fall_rate in row.compute_fall_rates())
    print(
        f"  {row.environment_steps / MILLION:5.1f}M 스텝 {row.elapsed_s:5.0f}초 | "
        f"바닥 높이 차이 최대 {row.max_terrain_height_cm:.0f}cm | "
        f"넘어진 비율(바닥 0, 2, 4, 6, 8, 10cm, 평평한 바닥에서 지연 40ms) {fall_rate_text} | "
        f"명령한 속도와의 차이 {row.velocity_error_mps:.3f}m/s | "
        f"보상 {row.mean_step_reward:.4f} | 학습률 {row.learning_rate:.1e}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="보행 정책을 울퉁불퉁한 바닥에서도 걷도록 추가 학습시킨다.")
    parser.add_argument("--robot", choices=list(WALKING_ROBOTS), required=True)
    parser.add_argument(
        "--start-from", type=Path, required=True, help="지연을 넣어 추가 학습한 체크포인트(networks.pt)가 있는 폴더"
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
    config = TrainingConfig(
        robot, METHOD_DELAY_WITH_ACTION_HISTORY, arguments.seed, total_updates, arguments.threads, arguments.device
    )
    settings = make_training_settings(robot)
    terrain_options = {"terrain_heights_m": TERRAIN_HEIGHTS_M, "thread_count": arguments.threads}
    environment = ParallelWalkingEnvironment(
        robot,
        arguments.environments,
        arguments.seed,
        settings,
        initial_velocity_range=TRAINING_INITIAL_VELOCITY_RANGE,
        short_episode_fraction=SHORT_EPISODE_FRACTION,
        **terrain_options,
    )
    evaluation_environment = ParallelWalkingEnvironment(
        robot, EVALUATION_EPISODES_PER_TERRAIN * EVALUATION_GROUP_COUNT, 0, settings, **terrain_options
    )
    trainer = UnevenTerrainTrainer(environment, config)
    load_checkpoint(trainer.actor_critic, arguments.start_from)
    print(f"[보행 학습] {robot.name}, 울퉁불퉁한 바닥, 시드 {arguments.seed}: 업데이트 {total_updates}번", flush=True)
    log_rows: list[TrainingLogRow] = []
    lowest_fall_rate_sum = math.inf
    saved_policy_steps = 0
    start_time = time.monotonic()
    for update in range(1, total_updates + 1):
        result = trainer.update()
        if update % EVALUATION_INTERVAL_UPDATES != 0 and update not in (1, total_updates):
            continue
        log_rows.append(make_log_row(trainer, result, time.monotonic() - start_time, evaluation_environment))
        print_log_row(log_rows[-1])
        save_training_log(log_rows, arguments.output / TRAINING_LOG_NAME)
        fall_rate_sum = sum(log_rows[-1].compute_fall_rates())
        if fall_rate_sum <= lowest_fall_rate_sum:
            lowest_fall_rate_sum = fall_rate_sum
            saved_policy_steps = log_rows[-1].environment_steps
            save_checkpoint(trainer.actor_critic, arguments.output)
    summary = {
        "robot": robot.name,
        "method": METHOD_UNEVEN_TERRAIN,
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
