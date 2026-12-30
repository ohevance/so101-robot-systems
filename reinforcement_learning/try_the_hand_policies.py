"""손의 정책들을 같은 시작에서 1,024번씩 돌려, 돌린 바퀴 수와 떨어뜨린 비율을 잰다.

견주는 것: 가만히 있는 손(처음 자세를 지킴), 아무렇게나 움직이는 손, 학습한 정책들. 한 번은 25초(500스텝)다.
모든 정책을 세 조건에서 돌린다.
  - 모델 그대로.
  - 물리를 두 배 촘촘하게: 모델은 그대로고, 물리를 셈하는 간격만 절반으로 줄인다. 배운 것이 시뮬레이션의 잘못에 기댄
    것인지 가린다. 정육면체를 실제로 밀어서 돌리는 손이면 결과가 달라지지 않는다.
  - 값을 시도마다 바꿈: 마찰과 무게와 모터의 값. 범위는 학습할 때와 같다.

기준은 학습하기 전에 정했고, 두 손에 똑같이 쓴다. 앞의 두 조건에서 모두 지켜야 통과다.
  1. 떨어뜨린 비율이 10% 이하다.
  2. 25초 동안 돌린 바퀴 수의 가운데값이 2바퀴 이상이다.
     한 바퀴를 넘기려면 손가락을 떼었다가 다시 짚는 일을 되풀이해야 한다.

실행: python try_the_hand_policies.py --hand <leap 또는 allex> --policies <정책 폴더> [...] --output-folder <폴더>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy
from cube_on_the_hand import SECONDS_OF_ONE_STEP, STEPS_OF_AN_EPISODE, CubesOnTheHands
from hand_of_the_task import HandOfTheTask
from hands_to_choose import add_the_options_of_the_hand, hand_that_was_asked_for
from policy_of_the_hand import NAME_OF_THE_POLICY_FILE, load_the_policy

NAME_OF_THE_STILL_HAND = "still hand"
NAME_OF_THE_RANDOM_HAND = "random hand"
CONDITION_AS_IT_IS = "as it is"
CONDITION_FINER_PHYSICS = "finer physics"
CONDITION_RANDOMIZED = "randomized"
WORDS_OF_THE_CONDITIONS = {
    CONDITION_AS_IT_IS: "모델 그대로",
    CONDITION_FINER_PHYSICS: "물리를 두 배 촘촘하게",
    CONDITION_RANDOMIZED: "값을 시도마다 바꿈",
}
WIDTHS_OF_THE_CONDITIONS = {CONDITION_AS_IT_IS: 0.0, CONDITION_FINER_PHYSICS: 0.0, CONDITION_RANDOMIZED: 1.0}
CONDITIONS_OF_THE_JUDGMENT = (CONDITION_AS_IT_IS, CONDITION_FINER_PHYSICS)
SECONDS_OF_AN_EPISODE = STEPS_OF_AN_EPISODE * SECONDS_OF_ONE_STEP
LARGEST_SHARE_OF_DROPS = 0.10
LEAST_TURNS = 2.0
DEFAULT_NUMBER_OF_TRIALS = 1024
TRIALS_TO_KEEP_FOR_THE_VIDEO = 8
SEED_OF_THE_STARTS = 20261230
SEED_OF_THE_RANDOM_HAND = 7
NAME_OF_THE_TABLE = "hand_policies.csv"
NAME_OF_THE_TABLE_OF_THE_TRIALS = "hand_trials.csv"
NAME_OF_THE_MOVEMENTS = "movements_for_the_video.npz"
PERCENT = 100.0

WayToAct = Callable[[numpy.ndarray], numpy.ndarray]


@dataclass(frozen=True)
class RowOfTheTable:
    policy: str
    condition: str
    trials: int
    share_of_drops: float
    median_turns: float
    tenth_percentile_of_the_turns: float
    ninetieth_percentile_of_the_turns: float
    passes: bool


@dataclass(frozen=True)
class WhatHappened:
    """시도마다의 결과와, 영상에 쓸 앞의 몇 번의 움직임."""

    turns: numpy.ndarray
    seconds_until_the_end: numpy.ndarray
    was_dropped: numpy.ndarray
    movements: numpy.ndarray


class StillHand:
    def __init__(self, number_of_motors: int) -> None:
        self.number_of_motors = number_of_motors

    def __call__(self, observations: numpy.ndarray) -> numpy.ndarray:
        return numpy.zeros((len(observations), self.number_of_motors))


class RandomHand:
    def __init__(self, number_of_motors: int) -> None:
        self.number_of_motors = number_of_motors
        self.random_numbers = numpy.random.default_rng(SEED_OF_THE_RANDOM_HAND)

    def __call__(self, observations: numpy.ndarray) -> numpy.ndarray:
        return self.random_numbers.uniform(-1.0, 1.0, (len(observations), self.number_of_motors))


def run_the_trials(hand: HandOfTheTask, act: WayToAct, condition: str, number_of_trials: int) -> WhatHappened:
    """모든 시도를 끝까지 돌린다. 떨어뜨린 뒤의 움직임은 세지 않는다."""
    if condition == CONDITION_FINER_PHYSICS:
        hand = replace(hand, seconds_of_a_physics_step=hand.seconds_of_a_physics_step / 2)
    environments = CubesOnTheHands(
        hand,
        number_of_trials,
        SEED_OF_THE_STARTS,
        width_of_the_values=WIDTHS_OF_THE_CONDITIONS[condition],
    )
    still_holding = numpy.ones(number_of_trials, dtype=bool)
    turns = numpy.zeros(number_of_trials)
    steps = numpy.zeros(number_of_trials, dtype=numpy.int64)
    movements = []
    for _ in range(STEPS_OF_AN_EPISODE):
        happened = environments.step(act(environments.what_the_policy_knows()))
        turns[still_holding] = happened.turned[still_holding]
        steps += still_holding
        still_holding &= ~happened.was_dropped
        movements.append(environments.states[:TRIALS_TO_KEEP_FOR_THE_VIDEO, environments.columns_of_the_positions])
    return WhatHappened(turns, steps * SECONDS_OF_ONE_STEP, ~still_holding, numpy.array(movements))


def row_of(policy: str, condition: str, happened: WhatHappened) -> RowOfTheTable:
    share_of_drops = float(happened.was_dropped.mean())
    median_turns = float(numpy.median(happened.turns))
    return RowOfTheTable(
        policy=policy,
        condition=condition,
        trials=len(happened.turns),
        share_of_drops=round(share_of_drops, 4),
        median_turns=round(median_turns, 3),
        tenth_percentile_of_the_turns=round(float(numpy.percentile(happened.turns, 10)), 3),
        ninetieth_percentile_of_the_turns=round(float(numpy.percentile(happened.turns, 90)), 3),
        passes=share_of_drops <= LARGEST_SHARE_OF_DROPS and median_turns >= LEAST_TURNS,
    )


def say_the_row(row: RowOfTheTable) -> None:
    print(
        f"  [{WORDS_OF_THE_CONDITIONS[row.condition]}] {row.policy}: {SECONDS_OF_AN_EPISODE:.0f}초에 돌린 바퀴 "
        f"가운데값 {row.median_turns:.2f}(10~90%: {row.tenth_percentile_of_the_turns:.2f}~"
        f"{row.ninetieth_percentile_of_the_turns:.2f}), 떨어뜨림 {row.share_of_drops * PERCENT:.1f}%",
        flush=True,
    )


def save_the_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def rows_of_the_trials(policy: str, condition: str, happened: WhatHappened) -> list[dict[str, object]]:
    return [
        {
            "policy": policy,
            "condition": condition,
            "trial": number,
            "turns": round(float(turns), 4),
            "seconds_until_the_end": round(float(seconds), 2),
            "was_dropped": bool(was_dropped),
        }
        for number, (turns, seconds, was_dropped) in enumerate(
            zip(happened.turns, happened.seconds_until_the_end, happened.was_dropped, strict=True)
        )
    ]


def policies_that_pass(rows: list[RowOfTheTable]) -> list[str]:
    """판정하는 두 조건에서 모두 기준을 지킨 정책들."""
    names = []
    for name in dict.fromkeys(row.policy for row in rows):
        judged = [row.passes for row in rows if row.policy == name and row.condition in CONDITIONS_OF_THE_JUDGMENT]
        if all(judged):
            names.append(name)
    return names


def say_the_judgment(rows: list[RowOfTheTable]) -> None:
    print(
        f"[판정] 모델 그대로에서도, 물리를 두 배 촘촘하게 해도, 가운데값 {LEAST_TURNS:.0f}바퀴 이상이고 떨어뜨림 "
        f"{LARGEST_SHARE_OF_DROPS * PERCENT:.0f}% 이하면 통과"
    )
    passed = policies_that_pass(rows)
    for name in dict.fromkeys(row.policy for row in rows):
        if name in (NAME_OF_THE_STILL_HAND, NAME_OF_THE_RANDOM_HAND):
            continue
        word = "떨어짐"
        if name in passed:
            word = "통과"
        print(f"  {name}: {word}")


def main() -> None:
    parser = argparse.ArgumentParser(description="손의 정책들이 정육면체를 얼마나 돌리는지 잰다.")
    add_the_options_of_the_hand(parser)
    parser.add_argument("--policies", type=Path, nargs="*", default=[], help="정책 폴더들")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=DEFAULT_NUMBER_OF_TRIALS)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)

    hand = hand_that_was_asked_for(arguments)
    ways: dict[str, WayToAct] = {
        NAME_OF_THE_STILL_HAND: StillHand(hand.number_of_motors),
        NAME_OF_THE_RANDOM_HAND: RandomHand(hand.number_of_motors),
    }
    for folder in arguments.policies:
        ways[folder.name] = load_the_policy(folder / NAME_OF_THE_POLICY_FILE).actions_for
    rows = []
    trials = []
    movements = {}
    for condition in WORDS_OF_THE_CONDITIONS:
        for name, act in ways.items():
            happened = run_the_trials(hand, act, condition, arguments.trials)
            rows.append(row_of(name, condition, happened))
            say_the_row(rows[-1])
            trials += rows_of_the_trials(name, condition, happened)
            if condition == CONDITION_AS_IT_IS:
                movements[name] = happened.movements
    say_the_judgment(rows)
    save_the_rows([asdict(row) for row in rows], arguments.output_folder / NAME_OF_THE_TABLE)
    save_the_rows(trials, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_TRIALS)
    numpy.savez_compressed(arguments.output_folder / NAME_OF_THE_MOVEMENTS, **movements)


if __name__ == "__main__":
    main()
