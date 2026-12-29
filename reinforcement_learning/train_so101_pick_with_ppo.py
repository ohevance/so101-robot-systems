"""블록 집어 넣기를 PPO(ppo.py)로 학습한다.

환경 256벌을 한꺼번에 48스텝씩 돌려 경험 12,288개를 모으고, 그 경험으로 신경망을 고치기를 되풀이한다.
에피소드의 절반은 과제의 중간 상태(블록 바로 위, 쥔 상태, 든 상태)에서 시작한다(starting_states_of_the_pick_task.py).
정해 둔 간격마다 탐색 잡음 없이 과제 환경에서 시도 50번을 돌려 성공한 비율을 적는다. 이 시도는 언제나 처음부터 시작한다.

팔의 모터는 로봇 파일의 것이 기본이다. --motors로 다른 값(실제 팔의 기록에서 찾은 값)을 주고, --spread-of-the-motors로
에피소드마다 값을 바꾼다(도메인 랜덤화). 학습 도중의 평가는 가운데 값의 모터로 한다.

실행: python train_so101_pick_with_ppo.py --output <결과를 둘 폴더> [--steps 6000000] [--seed 1]
      [--share-of-the-starts-in-the-middle 0.5] [--threads 4]
      [--motors <모터 값의 json>] [--spread-of-the-motors 1.0] [--longest-delay 8]
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy
import torch
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorsOfTheTraining, load_the_motors
from ppo import (
    CollectedExperience,
    ScaleOfTheRewards,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from so101_pick_environments import NUMBER_OF_JOINTS, NUMBER_OF_OBSERVED_VALUES, So101PickEnvironments
from so101_pick_policy import (
    NAME_OF_THE_POLICY_FILE,
    PickPolicy,
    PolicyInTheTableEnvironment,
    new_pick_policy,
    save_the_policy,
    share_of_successes,
    trials_of_the_evaluation,
)
from starting_states_of_the_pick_task import make_the_starting_states

NUMBER_OF_ENVIRONMENTS = 256
STEPS_PER_COLLECTION = 48
STEPS_OF_ONE_UPDATE = NUMBER_OF_ENVIRONMENTS * STEPS_PER_COLLECTION
DEFAULT_NUMBER_OF_STEPS = 6_000_000
DEFAULT_SHARE_OF_THE_STARTS_IN_THE_MIDDLE = 0.5
DEFAULT_SPREAD_OF_THE_MOTORS = 1.0
DEFAULT_LONGEST_DELAY_IN_PHYSICS_STEPS = 8
ATTEMPTS_THAT_MAKE_THE_STARTING_STATES = 128
SEED_OF_THE_STARTING_STATES = 5
SETTINGS = SettingsOfPpo(number_of_minibatches=6, number_of_epochs=5, weight_of_the_entropy=0.002)
UPDATES_BETWEEN_EVALUATIONS = 40
TRIALS_ON_EACH_PLACE_DURING_TRAINING = 10
UPDATES_BETWEEN_PRINTED_LINES = 10
NAME_OF_THE_LOG = "training_log.csv"
MILLION = 1_000_000
PERCENT = 100.0


@dataclass
class WhatHappenedWhileCollecting:
    """경험을 모으는 동안, 스텝마다 그 상태에 있던 벌의 비율."""

    shares_grasped: list[float] = field(default_factory=list)
    shares_lifted: list[float] = field(default_factory=list)
    shares_in_the_box: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class RowOfTheLog:
    """갱신 하나의 기록. 평가하지 않은 갱신에서는 마지막 칸이 비어 있다."""

    update: int
    steps: int
    seconds: float
    mean_reward: float
    share_grasped: float
    share_lifted: float
    share_in_the_box: float
    standard_deviation_of_the_actions: float
    approximate_divergence: float
    share_of_successes_in_the_evaluation: float | None


def tensor_of(values: numpy.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


def collect_experience(
    policy: PickPolicy, environments: So101PickEnvironments, scale_of_the_rewards: ScaleOfTheRewards
) -> tuple[CollectedExperience, WhatHappenedWhileCollecting]:
    """지금의 정책으로 모든 벌을 48스텝 돌려 경험을 모은다."""
    shape = (STEPS_PER_COLLECTION, NUMBER_OF_ENVIRONMENTS)
    observations = numpy.zeros((*shape, NUMBER_OF_OBSERVED_VALUES), dtype=numpy.float32)
    actions = numpy.zeros((*shape, NUMBER_OF_JOINTS), dtype=numpy.float32)
    logarithms = numpy.zeros(shape)
    values = numpy.zeros(shape)
    rewards = numpy.zeros(shape)
    episode_ended = numpy.zeros(shape, dtype=bool)
    happened = WhatHappenedWhileCollecting()
    average = policy.average_of_the_observations
    observations_now = environments.observations()
    for step in range(STEPS_PER_COLLECTION):
        average.add(observations_now)
        observations[step] = average.normalized(observations_now)
        with torch.no_grad():
            distribution = policy.networks.distribution_of_the_actions(tensor_of(observations[step]))
            chosen_actions = distribution.sample()
            logarithms[step] = distribution.log_prob(chosen_actions).sum(dim=1).numpy()
            values[step] = policy.networks.value_of(tensor_of(observations[step])).numpy()
        actions[step] = chosen_actions.numpy()
        result = environments.step(actions[step])
        rewards[step] = scale_of_the_rewards.scaled(result.rewards, result.episode_ended)
        episode_ended[step] = result.episode_ended
        if numpy.any(result.episode_ended):
            # 시간이 다 되어 끝난 것이므로, 이어졌다면 받았을 값(가치의 예측)을 마지막 보상에 더한다.
            last_observations = average.normalized(result.last_observations[result.episode_ended])
            with torch.no_grad():
                values_to_come = policy.networks.value_of(tensor_of(last_observations)).numpy()
            rewards[step, result.episode_ended] += SETTINGS.discount * values_to_come
        happened.shares_grasped.append(float(result.is_grasped.mean()))
        happened.shares_lifted.append(float(result.is_lifted.mean()))
        happened.shares_in_the_box.append(float(result.is_in_the_box.mean()))
        happened.rewards.append(float(result.rewards.mean()))
        observations_now = environments.observations()
    with torch.no_grad():
        values_after = policy.networks.value_of(tensor_of(average.normalized(observations_now))).numpy()
    advantages, returns = advantages_and_returns(rewards, values, values_after, episode_ended, SETTINGS)
    experience = CollectedExperience(
        observations=tensor_of(observations.reshape(STEPS_OF_ONE_UPDATE, NUMBER_OF_OBSERVED_VALUES)),
        actions=tensor_of(actions.reshape(STEPS_OF_ONE_UPDATE, NUMBER_OF_JOINTS)),
        logarithms_of_the_probabilities=tensor_of(logarithms.reshape(STEPS_OF_ONE_UPDATE)),
        values=tensor_of(values.reshape(STEPS_OF_ONE_UPDATE)),
        advantages=tensor_of(advantages.reshape(STEPS_OF_ONE_UPDATE)),
        returns=tensor_of(returns.reshape(STEPS_OF_ONE_UPDATE)),
    )
    return experience, happened


def evaluated_share_of_successes(runner: PolicyInTheTableEnvironment) -> float:
    results = []
    for trial in trials_of_the_evaluation(TRIALS_ON_EACH_PLACE_DURING_TRAINING):
        results.append(runner.run(trial))
    return share_of_successes(results)


def save_the_log(rows: list[RowOfTheLog], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(RowOfTheLog.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_the_row(row: RowOfTheLog) -> None:
    line = (
        f"  {row.steps / MILLION:5.2f}M 스텝 {row.seconds:6.0f}초 | 쥔 벌 {row.share_grasped * PERCENT:5.1f}% | "
        f"든 벌 {row.share_lifted * PERCENT:5.1f}% | 상자에 든 벌 {row.share_in_the_box * PERCENT:5.1f}%"
    )
    if row.share_of_successes_in_the_evaluation is not None:
        line += f" | 처음부터 시작한 시도 50번의 성공 {row.share_of_successes_in_the_evaluation * PERCENT:5.1f}%"
    print(line, flush=True)


def motors_asked_by(arguments: argparse.Namespace) -> MotorsOfTheTraining:
    center = MOTORS_OF_THE_ROBOT_FILE
    if arguments.motors is not None:
        center = load_the_motors(arguments.motors)
    return MotorsOfTheTraining(center, arguments.spread_of_the_motors, arguments.longest_delay)


def longest_delay_of(motors: MotorsOfTheTraining) -> int:
    """이 학습에서 나올 수 있는 가장 긴 지연. 모터를 바꾸지 않으면 가운데 값의 지연 하나뿐이다."""
    if motors.are_random():
        return motors.longest_delay_in_physics_steps
    return motors.center.physics_steps_of_the_delay


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기를 PPO로 학습한다.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_NUMBER_OF_STEPS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--share-of-the-starts-in-the-middle", type=float, default=DEFAULT_SHARE_OF_THE_STARTS_IN_THE_MIDDLE
    )
    parser.add_argument("--threads", type=int, default=None, help="물리를 계산할 CPU 스레드의 수")
    parser.add_argument("--motors", type=Path, default=None, help="모터 값의 json. 없으면 로봇 파일의 모터")
    parser.add_argument("--spread-of-the-motors", type=float, default=DEFAULT_SPREAD_OF_THE_MOTORS)
    parser.add_argument("--longest-delay", type=int, default=DEFAULT_LONGEST_DELAY_IN_PHYSICS_STEPS)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    # 스레드의 수가 다르면 더하는 순서가 달라져 같은 시드로도 학습이 다르게 흘러간다. 어느 PC에서나 1로 한다.
    torch.set_num_threads(1)
    motors = motors_asked_by(arguments)
    environments = So101PickEnvironments(
        NUMBER_OF_ENVIRONMENTS, arguments.seed, number_of_threads=arguments.threads, motors=motors
    )
    share_in_the_middle = arguments.share_of_the_starts_in_the_middle
    if share_in_the_middle > 0.0:
        starting_states, share_that_worked = make_the_starting_states(
            ATTEMPTS_THAT_MAKE_THE_STARTING_STATES, SEED_OF_THE_STARTING_STATES, motors
        )
        environments.starting_states = starting_states
        environments.share_of_the_starts_in_the_middle = share_in_the_middle
        print(
            f"중간 상태 {len(starting_states.states)}개를 만들었습니다. "
            f"정해 둔 동작 {ATTEMPTS_THAT_MAKE_THE_STARTING_STATES}번의 성공 {share_that_worked * PERCENT:.0f}%",
            flush=True,
        )
    policy = new_pick_policy()
    optimizer = optimizer_for(policy.networks, SETTINGS)
    scale_of_the_rewards = ScaleOfTheRewards(NUMBER_OF_ENVIRONMENTS, SETTINGS.discount)
    order_of_the_samples = torch.Generator()
    order_of_the_samples.manual_seed(arguments.seed)
    runner = PolicyInTheTableEnvironment(policy, motors=motors.center)

    rows: list[RowOfTheLog] = []
    number_of_updates = arguments.steps // STEPS_OF_ONE_UPDATE
    start = time.monotonic()
    for update in range(1, number_of_updates + 1):
        set_the_learning_rate(optimizer, SETTINGS.learning_rate * (1.0 - (update - 1) / number_of_updates))
        experience, happened = collect_experience(policy, environments, scale_of_the_rewards)
        result = update_the_networks(policy.networks, optimizer, experience, SETTINGS, order_of_the_samples)
        share_in_the_evaluation = None
        if update % UPDATES_BETWEEN_EVALUATIONS == 0 or update == number_of_updates:
            share_in_the_evaluation = evaluated_share_of_successes(runner)
        row = RowOfTheLog(
            update=update,
            steps=update * STEPS_OF_ONE_UPDATE,
            seconds=round(time.monotonic() - start, 1),
            mean_reward=float(numpy.mean(happened.rewards)),
            share_grasped=float(numpy.mean(happened.shares_grasped)),
            share_lifted=float(numpy.mean(happened.shares_lifted)),
            share_in_the_box=float(numpy.mean(happened.shares_in_the_box)),
            standard_deviation_of_the_actions=float(
                torch.exp(policy.networks.logarithm_of_the_standard_deviation.detach()).mean()
            ),
            approximate_divergence=result.approximate_divergence,
            share_of_successes_in_the_evaluation=share_in_the_evaluation,
        )
        rows.append(row)
        if update % UPDATES_BETWEEN_PRINTED_LINES == 0 or update == number_of_updates:
            print_the_row(row)
            save_the_log(rows, arguments.output / NAME_OF_THE_LOG)
    facts_of_the_training = {
        "seed": arguments.seed,
        "steps": number_of_updates * STEPS_OF_ONE_UPDATE,
        "share_of_the_starts_in_the_middle": share_in_the_middle,
        "stiffness_of_the_motors": list(motors.center.stiffness),
        "spread_of_the_motors": motors.spread,
        "longest_delay_in_physics_steps": longest_delay_of(motors),
        "seconds": rows[-1].seconds,
    }
    save_the_policy(policy, arguments.output / NAME_OF_THE_POLICY_FILE, facts_of_the_training)
    print(f"[학습] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
