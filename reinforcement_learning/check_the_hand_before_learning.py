"""배우기 전에, 손과 정육면체의 시뮬레이션이 믿을 만한지 확인한다. 두 가지를 본다.

1. 가만히 있는 손이 정육면체를 받치는가. 떨어뜨리면 과제가 잘못 만들어진 것이다.
   왜: LEAP 손을 GPU에서 배운 첫 시도에서, 닿은 곳을 적어 둘 자리가 모자라 정육면체가 손을 뚫고 떨어졌다. 학습은 멈추지
   않고 5시간을 돌았다. 가만히 있는 손을 5초만 돌려 봤으면 시작하자마자 알 수 있었다. 모델 그대로의 손과, 마찰과 무게와
   모터의 값을 바꾼 손을 모두 본다. 값을 바꾼 손에서만 정육면체가 튕겨 나가는 잘못도 있었다.
2. 손가락을 흔들 때 정육면체가 도는 양이, 물리를 두 배 촘촘하게 셈해도 같은가. 다르면 시뮬레이션의 떨림이 정육면체를
   돌리는 것이다.
   왜: ALLEX의 모터를 모델에 적힌 힘 그대로 쓰고 물리를 10ms마다 셈했을 때 그랬다. 그 떨림에 기대어 25초에 4.3바퀴를
   돌리는 움직임까지 찾았는데, 5ms마다 셈하면 0.0바퀴였다.

실행: python check_the_hand_before_learning.py --hand <leap 또는 allex>
"""

import argparse
import sys
from dataclasses import replace

import numpy
from cube_on_the_hand import SECONDS_OF_ONE_STEP, CubesOnTheHands
from hand_of_the_task import HandOfTheTask
from hands_to_choose import add_the_options_of_the_hand, hand_that_was_asked_for

NUMBER_OF_TRIALS = 256
NUMBER_OF_SHAKEN_HANDS = 128
SECONDS_TO_HOLD_THE_CUBE = 5.0
LARGEST_SHARE_OF_DROPS = 0.10
SEED = 20261230
PERCENT = 100.0
MILLISECONDS = 1000.0
WIDTHS_TO_CHECK = {"모델 그대로": 0.0, "값을 바꾼 손": 1.0}
# 흔들기: 0.2초마다 새로 고른 목표로 옮긴다. 크기는 가장 큰 행동의 절반이다.
SECONDS_TO_SHAKE = 10.0
STEPS_A_SHAKE_IS_HELD = 4
SIZE_OF_THE_SHAKES = 0.5
LARGEST_DIFFERENCE_OF_THE_TURNS = 0.05


def share_of_drops_of_a_still_hand(hand: HandOfTheTask, width: float, number_of_threads: int | None) -> float:
    environments = CubesOnTheHands(
        hand, NUMBER_OF_TRIALS, SEED, width_of_the_values=width, number_of_threads=number_of_threads
    )
    nothing = numpy.zeros((NUMBER_OF_TRIALS, hand.number_of_motors))
    was_dropped = numpy.zeros(NUMBER_OF_TRIALS, dtype=bool)
    for _ in range(round(SECONDS_TO_HOLD_THE_CUBE / SECONDS_OF_ONE_STEP)):
        was_dropped |= environments.step(nothing).was_dropped
    return float(was_dropped.mean())


def turns_of_a_shaken_hand(hand: HandOfTheTask, number_of_threads: int | None) -> float:
    """흔드는 동안 정육면체가 돈 바퀴 수의 크기(방향은 보지 않는다)의 평균. 떨어뜨린 뒤는 세지 않는다."""
    environments = CubesOnTheHands(
        hand, NUMBER_OF_SHAKEN_HANDS, SEED, width_of_the_values=0.0, number_of_threads=number_of_threads
    )
    random_numbers = numpy.random.default_rng(SEED)
    still_holding = numpy.ones(NUMBER_OF_SHAKEN_HANDS, dtype=bool)
    turns = numpy.zeros(NUMBER_OF_SHAKEN_HANDS)
    actions = numpy.zeros((NUMBER_OF_SHAKEN_HANDS, hand.number_of_motors))
    for step in range(round(SECONDS_TO_SHAKE / SECONDS_OF_ONE_STEP)):
        if step % STEPS_A_SHAKE_IS_HELD == 0:
            actions = SIZE_OF_THE_SHAKES * random_numbers.uniform(-1.0, 1.0, actions.shape)
        happened = environments.step(actions)
        turns[still_holding] = happened.turned[still_holding]
        still_holding &= ~happened.was_dropped
    return float(numpy.abs(turns).mean())


def word_of(*, is_fine: bool) -> str:
    if is_fine:
        return "통과"
    return "떨어짐"


def holds_the_cube(hand: HandOfTheTask, number_of_threads: int | None) -> bool:
    everything_is_fine = True
    for words, width in WIDTHS_TO_CHECK.items():
        share_of_drops = share_of_drops_of_a_still_hand(hand, width, number_of_threads)
        is_fine = share_of_drops <= LARGEST_SHARE_OF_DROPS
        everything_is_fine &= is_fine
        print(
            f"[확인] {hand.name}({words}): 가만히 있으면 {SECONDS_TO_HOLD_THE_CUBE:.0f}초 동안 "
            f"{NUMBER_OF_TRIALS}번 가운데 {share_of_drops * PERCENT:.1f}%를 떨어뜨림"
            f"(기준 {LARGEST_SHARE_OF_DROPS * PERCENT:.0f}% 이하, {word_of(is_fine=is_fine)})",
            flush=True,
        )
    return everything_is_fine


def turns_the_same_with_finer_physics(hand: HandOfTheTask, number_of_threads: int | None) -> bool:
    step = hand.seconds_of_a_physics_step
    turns = turns_of_a_shaken_hand(hand, number_of_threads)
    finer = replace(hand, seconds_of_a_physics_step=step / 2)
    turns_with_finer_physics = turns_of_a_shaken_hand(finer, number_of_threads)
    is_fine = abs(turns - turns_with_finer_physics) <= LARGEST_DIFFERENCE_OF_THE_TURNS
    print(
        f"[확인] {hand.name}: {SECONDS_TO_SHAKE:.0f}초 흔드는 동안 정육면체가 돈 바퀴 수. 물리를 "
        f"{step * MILLISECONDS:g}ms마다 셈하면 {turns:.3f}, {step / 2 * MILLISECONDS:g}ms마다 셈하면 "
        f"{turns_with_finer_physics:.3f}(기준: 차이 {LARGEST_DIFFERENCE_OF_THE_TURNS} 이하, "
        f"{word_of(is_fine=is_fine)})",
        flush=True,
    )
    return is_fine


def main() -> None:
    parser = argparse.ArgumentParser(description="배우기 전에, 손과 정육면체의 시뮬레이션이 믿을 만한지 확인한다.")
    add_the_options_of_the_hand(parser)
    parser.add_argument("--threads", type=int, default=None, help="물리를 셈할 CPU 스레드의 수")
    arguments = parser.parse_args()
    hand = hand_that_was_asked_for(arguments)
    results = [
        holds_the_cube(hand, arguments.threads),
        turns_the_same_with_finer_physics(hand, arguments.threads),
    ]
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
