"""손으로 정육면체 돌리기를 PPO로 배운다. PPO는 저장소의 것(ppo.py)이고, 물리는 CPU의 스레드가 나눠 셈한다.

정책은 실제 손에서도 아는 것(관절 각도, 바로 앞의 행동, 박자)만 받는다. --sees-the-cube를 주면 카메라로 본 정육면체의
자리와 기울기도 받는다. 가치를 셈하는 신경망은 시뮬레이션만 아는 것(정육면체의 빠르기, 손끝의 자리)까지 받는다. 가치의
신경망은 학습할 때만 쓰므로 그래도 된다. 이런 방식을 비대칭 배우-비평가(asymmetric actor-critic)라고 한다.

학습할 때는 행동에 잡음을 섞어 이것저것 해 본다. 그때 돌린 바퀴 수로는 정책이 스스로 얼마나 돌리는지 알 수 없다. 그래서
가끔 잡음 없이 따로 돌려 본다. 마찰과 무게와 모터의 값을 바꾼 손에서 한다. 믿을 숫자는 이것이다. 저장하는 정책도 이때
가장 잘한 것이다. 마지막 평가(try_the_hand_policies.py)는 다른 손과 다른 시작에서 하므로, 고른 덕을 보지 않는다.

과제의 어느 부분이 얼마나 도왔는지 보려면 하나만 바꾸고 배운다.
  - 커리큘럼을 끈다: --share-with-one-hand 0 --share-at-the-full-width 0
  - 박자를 주지 않는다: --without-the-beat
  - 떨어뜨려도 벌이 없다: --without-the-penalty-of-a-drop
  - 실제로 돌아간 각도 대신 읽은 빠르기를 센다(공개된 과제의 보상): --counts-the-speed-it-reads

실행: python train_a_hand_with_ppo.py --hand <leap 또는 allex> --output <폴더> [--seed 1] [--steps 30000000]
      [--sees-the-cube]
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
from cube_on_the_hand import (
    NUMBER_OF_VALUES_OF_THE_BEAT,
    NUMBER_OF_VALUES_OF_THE_SEEN_CUBE,
    STEPS_OF_AN_EPISODE,
    CubesOnTheHands,
    RewardOfTheTask,
)
from hand_of_the_task import HandOfTheTask
from hands_to_choose import add_the_options_of_the_hand, hand_that_was_asked_for
from policy_of_the_hand import NAME_OF_THE_POLICY_FILE, NetworksOfTheHand, PolicyOfTheHand, save_the_policy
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
from try_the_hand_policies import LARGEST_SHARE_OF_DROPS

DEFAULT_NUMBER_OF_STEPS = 30_000_000
NUMBER_OF_ENVIRONMENTS = 1024
STEPS_PER_COLLECTION = 40
UPDATES_BETWEEN_NEW_VALUES = 5
# 행동을 흔들어 보는 크기(표준편차). 행동은 -1과 1 사이다. 돌리는 법을 찾을 때까지는 크게 두고, 그 뒤로는 끝날 때
# 이만큼까지 고르게 줄인다. 줄이지 않으면 손이 흔들림에 기대어 돌리는 법을 배운다. 그런 정책은 흔들림을 빼면 덜 돌린다.
# 처음부터 줄이면 LEAP 손이 돌리는 법을 늦게 찾는다.
FIRST_DEVIATION_OF_THE_ACTIONS = 0.7
LAST_DEVIATION_OF_THE_ACTIONS = 0.25
SHARE_WITH_THE_FIRST_DEVIATION = 0.4
# 처음에는 모델 그대로의 손에서만 배우고, 돌리는 법을 찾은 뒤에 마찰과 무게와 모터의 값을 벌마다 바꾼다(커리큘럼).
# 처음부터 바꾸면 아직 서툰 손이 절반 넘게 떨어뜨려, 무엇이 정육면체를 돌렸는지 배우지 못한다. 바꾸는 폭은 조금씩
# 넓힌다.
DEFAULT_SHARE_WITH_ONE_HAND = 0.2
DEFAULT_SHARE_AT_THE_FULL_WIDTH = 0.6
EPISODES_TO_LOOK_BACK = 1024
# 잡음 없이 돌려 보는 일. 값을 전체 범위에서 바꾼 손들로 한 번에 128번, 언제나 같은 손과 같은 시작으로 한다.
# 모델 그대로의 손에서 고르면, 값을 바꿔 가며 배우기 전의 정책이 뽑힐 수 있다.
UPDATES_BETWEEN_TRIALS_WITHOUT_NOISE = 50
NUMBER_OF_TRIALS_WITHOUT_NOISE = 128
SEED_OF_THE_TRIALS_WITHOUT_NOISE = 1
# 이만큼 배웠는데도 정육면체를 거의 돌리지 못하면, 더 돌려도 소용없는 것으로 보고 멈춘다.
SHARE_OF_THE_TRAINING_BEFORE_THE_LOOK = 0.3
LEAST_TURNS_AT_THE_LOOK = 0.1
# 가치의 신경망은 한 번 고칠 때 예측을 0.2까지만 바꾼다(clip_range). 떨어뜨리고 받는 벌은 5라, 그대로 두면 그 값을
# 배우는 데 오래 걸린다. 보상을 모두 열로 나누어 가치의 크기를 1보다 작게 맞춘다.
SCALE_OF_THE_REWARDS = 0.1
# 한 번 고칠 때 정책이 얼마나 바뀌는가(앞의 정책과의 KL). 이보다 두 배 넘게 바뀌면 학습률을 줄이고, 절반도 안 바뀌면
# 늘린다. 알맞은 학습률은 손마다, 그리고 배우는 때마다 다르다.
CHANGE_OF_THE_POLICY_TO_KEEP = 0.03
TIMES_THE_LEARNING_RATE_CHANGES = 1.5
SMALLEST_LEARNING_RATE = 1e-5
LARGEST_LEARNING_RATE = 1e-3
NAME_OF_THE_LOG = "training_log.csv"
MILLION = 1_000_000
# 할인율과 엔트로피의 값은 LEAP 손의 과제에 공개된 것을 따르고, 나머지는 저장소의 PPO에서 쓰던 값이다.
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
class PlanOfTheTraining:
    """학습의 share_with_one_hand까지는 모델 그대로의 손에서만, share_at_the_full_width부터는 전체 범위에서 배운다."""

    settings: SettingsOfPpo
    number_of_updates: int
    share_with_one_hand: float
    share_at_the_full_width: float
    # 정책이 카메라로 본 정육면체의 자리와 방향도 받는가.
    sees_the_cube: bool
    # 정책이 1초에 한 바퀴 도는 박자를 받는가.
    hears_the_beat: bool
    seed: int
    # 신경망을 고칠 장치(cpu 또는 cuda). 물리는 언제나 CPU가 셈한다.
    device: str

    def width_of_the_values_at(self, share_done: float) -> float:
        """마찰과 무게와 모터의 값을 바꾸는 폭. 두 때 사이에서는 0에서 1까지 고르게 넓어진다."""
        if share_done >= self.share_at_the_full_width:
            return 1.0
        if share_done <= self.share_with_one_hand:
            return 0.0
        return (share_done - self.share_with_one_hand) / (self.share_at_the_full_width - self.share_with_one_hand)

    def number_of_values_left_out(self) -> int:
        """관측의 끝에서 정책에게 주지 않는 값의 수. 끝에는 박자, 정육면체의 차례로 놓여 있다."""
        if self.sees_the_cube:
            return 0
        if self.hears_the_beat:
            return NUMBER_OF_VALUES_OF_THE_SEEN_CUBE
        return NUMBER_OF_VALUES_OF_THE_BEAT + NUMBER_OF_VALUES_OF_THE_SEEN_CUBE

    def largest_deviation_at(self, share_done: float) -> float:
        """행동을 흔들어 보는 크기의 한도."""
        share_of_the_way = max(0.0, share_done - SHARE_WITH_THE_FIRST_DEVIATION)
        change_over_the_whole_way = LAST_DEVIATION_OF_THE_ACTIONS - FIRST_DEVIATION_OF_THE_ACTIONS
        change = change_over_the_whole_way * share_of_the_way / (1.0 - SHARE_WITH_THE_FIRST_DEVIATION)
        return FIRST_DEVIATION_OF_THE_ACTIONS + change


@dataclass(frozen=True)
class TrialsWithoutNoise:
    """행동에 잡음을 섞지 않은 정책이, 값이 저마다 다른 손들에서 25초 동안 한 일."""

    median_turns: float
    share_of_drops: float

    def score(self) -> tuple[bool, float]:
        """떨어뜨린 비율이 기준 안인 것이 먼저고, 그 안에서는 많이 돌린 것이 낫다."""
        return self.share_of_drops <= LARGEST_SHARE_OF_DROPS, self.median_turns


@dataclass(frozen=True)
class RowOfTheLog:
    update: int
    steps: int
    seconds: float
    median_turns_without_noise: float
    share_of_drops_without_noise: float
    median_turns: float
    ninetieth_percentile_of_the_turns: float
    share_of_drops: float
    standard_deviation_of_the_actions: float
    approximate_divergence: float
    learning_rate: float


class EndedEpisodes:
    """최근에 끝난 에피소드들. 학습이 어떻게 가는지 보는 데 쓴다."""

    def __init__(self) -> None:
        self.turns: list[float] = []
        self.was_dropped: list[bool] = []

    def add(self, turns: numpy.ndarray, was_dropped: numpy.ndarray) -> None:
        self.turns = [*self.turns, *turns.tolist()][-EPISODES_TO_LOOK_BACK:]
        self.was_dropped = [*self.was_dropped, *was_dropped.tolist()][-EPISODES_TO_LOOK_BACK:]


def next_learning_rate(rate: float, change_of_the_policy: float) -> float:
    if change_of_the_policy > 2.0 * CHANGE_OF_THE_POLICY_TO_KEEP:
        rate /= TIMES_THE_LEARNING_RATE_CHANGES
    elif change_of_the_policy < 0.5 * CHANGE_OF_THE_POLICY_TO_KEEP:
        rate *= TIMES_THE_LEARNING_RATE_CHANGES
    return min(max(rate, SMALLEST_LEARNING_RATE), LARGEST_LEARNING_RATE)


class LearningOfTheHand:
    """경험을 모으고 신경망을 고치는 일을 되풀이한다."""

    def __init__(self, environments: CubesOnTheHands, plan: PlanOfTheTraining) -> None:
        self.environments = environments
        self.plan = plan
        self.device = plan.device
        self.updates_done = 0
        # 첫 에피소드는 벌마다 다른 때에 끝나게 한다. 그러지 않으면 모은 경험이 모두 에피소드의 같은 때의 것이 된다.
        environments.steps_done = environments.random_numbers.integers(0, STEPS_OF_AN_EPISODE, environments.number)
        self.seen, self.hidden = self.look()
        self.average_of_the_seen = RunningAverage((self.seen.shape[1],))
        self.average_of_the_hidden = RunningAverage((self.hidden.shape[1],))
        self.networks = NetworksOfTheHand(
            self.seen.shape[1],
            self.hidden.shape[1],
            environments.hand.number_of_motors,
            FIRST_DEVIATION_OF_THE_ACTIONS,
        ).to(self.device)
        self.optimizer = optimizer_for(self.networks, self.plan.settings)
        self.learning_rate = plan.settings.learning_rate
        self.random_numbers = torch.Generator().manual_seed(plan.seed)
        self.ended = EndedEpisodes()

    def look(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        everything = self.environments.what_the_policy_knows()
        seen = everything[:, : everything.shape[1] - self.plan.number_of_values_left_out()]
        return seen, self.environments.what_only_the_simulation_knows()

    def tensor_of(self, seen: numpy.ndarray, hidden: numpy.ndarray) -> torch.Tensor:
        """두 가지를 저마다 고르게 맞춰 한 줄로 잇는다. 정책은 앞부분만 본다."""
        both = [self.average_of_the_seen.normalized(seen), self.average_of_the_hidden.normalized(hidden)]
        return torch.as_tensor(numpy.concatenate(both, axis=1), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def values_of(self, observations: torch.Tensor) -> numpy.ndarray:
        return self.networks.value_of(observations).cpu().numpy().astype(numpy.float64)

    def collect(self) -> CollectedExperience:
        observations, actions, logarithms = [], [], []
        shape = (STEPS_PER_COLLECTION, self.environments.number)
        values, rewards = numpy.zeros(shape), numpy.zeros(shape)
        episode_ended = numpy.zeros(shape, dtype=bool)
        for step in range(STEPS_PER_COLLECTION):
            self.average_of_the_seen.add(self.seen)
            self.average_of_the_hidden.add(self.hidden)
            now = self.tensor_of(self.seen, self.hidden)
            with torch.no_grad():
                distribution = self.networks.distribution_of_the_actions(now)
                chosen = distribution.sample()
                logarithms.append(distribution.log_prob(chosen).sum(dim=1))
            observations.append(now)
            actions.append(chosen)
            values[step] = self.values_of(now)
            happened = self.environments.step(chosen.cpu().numpy().astype(numpy.float64))
            rewards[step] = happened.rewards * SCALE_OF_THE_REWARDS
            episode_ended[step] = happened.was_dropped | happened.time_is_up
            self.seen, self.hidden = self.look()
            only_out_of_time = happened.time_is_up & ~happened.was_dropped
            if only_out_of_time.any():
                # 시간이 다 되어 끝난 것은 실패가 아니다. 이어졌으면 받았을 보상을 가치의 예측으로 더한다.
                to_come = self.values_of(self.tensor_of(self.seen, self.hidden))
                rewards[step] += self.plan.settings.discount * to_come * only_out_of_time
            self.start_the_ended_ones_again(episode_ended[step], happened.turned, happened.was_dropped)
        values_after = self.values_of(self.tensor_of(self.seen, self.hidden))
        advantages, returns = advantages_and_returns(rewards, values, values_after, episode_ended, self.plan.settings)
        return CollectedExperience(
            observations=torch.cat(observations),
            actions=torch.cat(actions),
            logarithms_of_the_probabilities=torch.cat(logarithms),
            values=self.flat(values),
            advantages=self.flat(advantages),
            returns=self.flat(returns),
        )

    def flat(self, numbers: numpy.ndarray) -> torch.Tensor:
        return torch.as_tensor(numbers.reshape(-1), dtype=torch.float32, device=self.device)

    def start_the_ended_ones_again(
        self, ended: numpy.ndarray, turns: numpy.ndarray, was_dropped: numpy.ndarray
    ) -> None:
        if not ended.any():
            return
        self.ended.add(turns[ended], was_dropped[ended])
        self.environments.start_again(numpy.flatnonzero(ended))
        self.seen, self.hidden = self.look()

    def update(self) -> ResultOfAnUpdate:
        share_done = self.updates_done / self.plan.number_of_updates
        if self.updates_done % UPDATES_BETWEEN_NEW_VALUES == 0:
            self.environments.change_the_values(self.plan.width_of_the_values_at(share_done))
        set_the_learning_rate(self.optimizer, self.learning_rate)
        experience = self.collect()
        self.updates_done += 1
        result = update_the_networks(self.networks, self.optimizer, experience, self.plan.settings, self.random_numbers)
        self.learning_rate = next_learning_rate(self.learning_rate, result.approximate_divergence)
        self.networks.shake_the_actions_at_most(self.plan.largest_deviation_at(share_done))
        return result

    def policy(self) -> PolicyOfTheHand:
        return self.networks.policy_with(self.average_of_the_seen)


def try_without_noise(
    hand: HandOfTheTask, policy: PolicyOfTheHand, number_of_threads: int | None
) -> TrialsWithoutNoise:
    environments = CubesOnTheHands(
        hand,
        NUMBER_OF_TRIALS_WITHOUT_NOISE,
        SEED_OF_THE_TRIALS_WITHOUT_NOISE,
        width_of_the_values=1.0,
        number_of_threads=number_of_threads,
    )
    was_dropped = numpy.zeros(environments.number, dtype=bool)
    turns = numpy.zeros(environments.number)
    for _ in range(STEPS_OF_AN_EPISODE):
        happened = environments.step(policy.actions_for(environments.what_the_policy_knows()))
        turns[~was_dropped] = happened.turned[~was_dropped]
        was_dropped |= happened.was_dropped
    return TrialsWithoutNoise(float(numpy.median(turns)), float(was_dropped.mean()))


def row_of(
    learning: LearningOfTheHand, result: ResultOfAnUpdate, trials: TrialsWithoutNoise, seconds: float
) -> RowOfTheLog:
    turns = numpy.array([0.0, *learning.ended.turns])
    deviation = torch.exp(learning.networks.logarithm_of_the_standard_deviation.detach()).mean()
    return RowOfTheLog(
        update=learning.updates_done,
        steps=learning.updates_done * learning.environments.number * STEPS_PER_COLLECTION,
        seconds=round(seconds, 1),
        median_turns_without_noise=round(trials.median_turns, 3),
        share_of_drops_without_noise=round(trials.share_of_drops, 4),
        median_turns=round(float(numpy.median(turns)), 3),
        ninetieth_percentile_of_the_turns=round(float(numpy.percentile(turns, 90)), 3),
        share_of_drops=round(float(numpy.mean([False, *learning.ended.was_dropped])), 4),
        standard_deviation_of_the_actions=round(float(deviation), 4),
        approximate_divergence=round(result.approximate_divergence, 5),
        learning_rate=learning.learning_rate,
    )


def say_the_row(row: RowOfTheLog) -> None:
    print(
        f"  {row.steps / MILLION:6.1f}M 스텝 {row.seconds:6.0f}초 | 25초에 돌린 바퀴 가운데값 "
        f"{row.median_turns_without_noise:5.2f}(떨어뜨림 {row.share_of_drops_without_noise:4.0%}), 잡음을 섞으면 "
        f"{row.median_turns:5.2f}(떨어뜨림 {row.share_of_drops:4.0%}) | "
        f"초당 {row.steps / max(row.seconds, 1.0):,.0f}스텝",
        flush=True,
    )


def stop_if_nothing_was_learned(row: RowOfTheLog) -> None:
    most_turns = max(row.median_turns, row.median_turns_without_noise)
    if most_turns < LEAST_TURNS_AT_THE_LOOK:
        raise SystemExit(
            f"멈춤: {row.steps / MILLION:.1f}M 스텝을 배웠는데, 잡음을 섞든 빼든 25초에 돌린 바퀴의 가운데값이 "
            f"{most_turns:.2f}입니다(기준 {LEAST_TURNS_AT_THE_LOOK} 이상). 더 돌리지 않습니다."
        )


def save_the_log(rows: list[RowOfTheLog], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(RowOfTheLog)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="손으로 정육면체 돌리기를 PPO로 배운다.")
    add_the_options_of_the_hand(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=DEFAULT_NUMBER_OF_STEPS)
    parser.add_argument("--environments", type=int, default=NUMBER_OF_ENVIRONMENTS)
    parser.add_argument(
        "--share-with-one-hand",
        type=float,
        default=DEFAULT_SHARE_WITH_ONE_HAND,
        help="학습의 앞부분 가운데 모델 그대로의 손에서만 배우는 몫",
    )
    parser.add_argument(
        "--share-at-the-full-width",
        type=float,
        default=DEFAULT_SHARE_AT_THE_FULL_WIDTH,
        help="값을 바꾸는 폭이 전체가 되는 때. 이 둘을 모두 0으로 주면 처음부터 전체 범위에서 값을 바꾼다",
    )
    parser.add_argument("--sees-the-cube", action="store_true", help="정책에 카메라로 본 정육면체의 자리와 방향도 준다")
    parser.add_argument("--without-the-beat", action="store_true", help="정책에 박자를 주지 않는다")
    parser.add_argument("--without-the-penalty-of-a-drop", action="store_true", help="떨어뜨려도 벌을 주지 않는다")
    parser.add_argument(
        "--counts-the-speed-it-reads",
        action="store_true",
        help="실제로 돌아간 각도 대신, 공개된 과제처럼 스텝의 끝에 읽은 빠르기를 보상으로 센다",
    )
    parser.add_argument(
        "--goes-on-without-the-look",
        action="store_true",
        help="전체의 30%%를 배운 뒤에 멈출지 보는 일을 하지 않는다(아주 짧게 돌려 볼 때)",
    )
    parser.add_argument("--weight-of-the-entropy", type=float, default=SETTINGS.weight_of_the_entropy)
    parser.add_argument("--threads", type=int, default=None, help="물리를 셈할 CPU 스레드의 수")
    parser.add_argument("--device", default="cpu", help="신경망을 고칠 장치")
    arguments = parser.parse_args()
    if arguments.sees_the_cube and arguments.without_the_beat:
        parser.error("--sees-the-cube와 --without-the-beat는 함께 쓰지 않습니다.")
    arguments.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(arguments.seed)
    hand = hand_that_was_asked_for(arguments)
    reward = RewardOfTheTask(counts_the_angle_really_turned=not arguments.counts_the_speed_it_reads)
    if arguments.without_the_penalty_of_a_drop:
        reward = replace(reward, penalty_of_a_drop=0.0)
    environments = CubesOnTheHands(
        hand, arguments.environments, arguments.seed, number_of_threads=arguments.threads, reward=reward
    )
    number_of_updates = arguments.steps // (arguments.environments * STEPS_PER_COLLECTION)
    plan = PlanOfTheTraining(
        settings=replace(SETTINGS, weight_of_the_entropy=arguments.weight_of_the_entropy),
        number_of_updates=number_of_updates,
        share_with_one_hand=arguments.share_with_one_hand,
        share_at_the_full_width=arguments.share_at_the_full_width,
        sees_the_cube=arguments.sees_the_cube,
        hears_the_beat=not arguments.without_the_beat,
        seed=arguments.seed,
        device=arguments.device,
    )
    learning = LearningOfTheHand(environments, plan)
    update_of_the_look = max(1, round(number_of_updates * SHARE_OF_THE_TRAINING_BEFORE_THE_LOOK))
    rows: list[RowOfTheLog] = []
    best_score = (False, -math.inf)
    steps_of_the_saved_policy = 0
    start = time.monotonic()
    for update in range(1, number_of_updates + 1):
        result = learning.update()
        if update % UPDATES_BETWEEN_TRIALS_WITHOUT_NOISE == 0 or update in (update_of_the_look, number_of_updates):
            trials = try_without_noise(hand, learning.policy(), arguments.threads)
            rows.append(row_of(learning, result, trials, time.monotonic() - start))
            say_the_row(rows[-1])
            save_the_log(rows, arguments.output / NAME_OF_THE_LOG)
            if trials.score() > best_score:
                best_score = trials.score()
                steps_of_the_saved_policy = rows[-1].steps
                save_the_policy(learning.policy(), arguments.output / NAME_OF_THE_POLICY_FILE)
        if update == update_of_the_look and not arguments.goes_on_without_the_look:
            stop_if_nothing_was_learned(rows[-1])
    facts = {
        "hand": arguments.hand,
        "seed": arguments.seed,
        "steps": rows[-1].steps,
        "steps_of_the_saved_policy": steps_of_the_saved_policy,
        "environments": arguments.environments,
        "share_with_one_hand": arguments.share_with_one_hand,
        "share_at_the_full_width": arguments.share_at_the_full_width,
        "sees_the_cube": arguments.sees_the_cube,
        "hears_the_beat": not arguments.without_the_beat,
        **asdict(reward),
        "weight_of_the_entropy": arguments.weight_of_the_entropy,
        "seconds": rows[-1].seconds,
        "device_of_the_networks": arguments.device,
    }
    text = json.dumps(facts, ensure_ascii=False, indent=2) + "\n"
    (arguments.output / "facts_of_the_training.json").write_text(text, encoding="utf-8")
    print(f"[손] 저장: {arguments.output}", flush=True)


if __name__ == "__main__":
    main()
