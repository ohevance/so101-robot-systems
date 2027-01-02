"""학습하기 전에, 손과 정육면체의 시뮬레이션이 믿을 만한지 확인한다. 두 가지를 확인한다.

1. 가만히 있는 손이 정육면체를 떨어뜨리지 않는가. 떨어뜨리면 과제가 잘못 만들어진 것이다.
   이유: LEAP 손을 GPU에서 처음 학습할 때, 접촉을 저장할 메모리가 모자라서 정육면체가 손을 통과해 떨어졌다. 학습은
   멈추지 않고 5시간 동안 실행됐다. 가만히 있는 손을 5초만 실행해 봤으면 바로 알 수 있었다. 원래 모델의 손과, 마찰과
   무게와 모터의 값을 바꾼 손을 모두 확인한다. 값을 바꾼 손에서만 정육면체가 튕겨 나가는 오류도 있었다.
2. 손가락을 흔들 때 정육면체가 도는 양이, 물리 계산의 시간 간격을 절반으로 줄여도 같은가. 다르면 시뮬레이션의 떨림이
   정육면체를 돌리는 것이다.
   이유: ALLEX의 모터를 모델에 적힌 힘 그대로 쓰고 물리를 10ms 간격으로 계산했을 때 그랬다. 그 떨림을 이용해서 25초에
   4.3바퀴를 돌리는 움직임까지 찾았는데, 5ms 간격으로 계산하면 0.0바퀴였다.

실행: python check_hand_simulation.py --hand <leap 또는 allex>
"""

import argparse
import sys
from dataclasses import replace

import numpy
from cube_rotation_environment import CONTROL_PERIOD_S, ParallelCubeRotationEnvironment
from hand_options import add_hand_options, load_selected_hand
from rotation_hand import RotationHand

EPISODE_COUNT = 256
SHAKEN_HAND_COUNT = 128
HOLDING_DURATION_S = 5.0
MAX_DROP_RATE = 0.10
SEED = 20261230
PERCENT = 100.0
MILLISECONDS_PER_SECOND = 1000.0
CHECKED_RANDOMIZATION_SCALES = {"원래 모델": 0.0, "값을 바꾼 모델": 1.0}
# 흔드는 방법: 0.2초마다 목표를 새로 무작위로 고른다. 크기는 명령의 최댓값의 절반이다.
SHAKING_DURATION_S = 10.0
STEPS_PER_SHAKE = 4
SHAKE_AMPLITUDE = 0.5
MAX_REVOLUTION_DIFFERENCE = 0.05


def measure_still_hand_drop_rate(hand: RotationHand, randomization_scale: float, thread_count: int | None) -> float:
    environment = ParallelCubeRotationEnvironment(
        hand, EPISODE_COUNT, SEED, randomization_scale=randomization_scale, thread_count=thread_count
    )
    zero_actions = numpy.zeros((EPISODE_COUNT, hand.motor_count))
    is_dropped = numpy.zeros(EPISODE_COUNT, dtype=bool)
    for _ in range(round(HOLDING_DURATION_S / CONTROL_PERIOD_S)):
        is_dropped |= environment.step(zero_actions).is_dropped
    return float(is_dropped.mean())


def measure_shaken_hand_revolutions(hand: RotationHand, thread_count: int | None) -> float:
    """흔드는 동안 정육면체가 돈 바퀴 수의 절댓값의 평균을 측정한다. 떨어뜨린 뒤에 돈 것은 세지 않는다."""
    environment = ParallelCubeRotationEnvironment(
        hand, SHAKEN_HAND_COUNT, SEED, randomization_scale=0.0, thread_count=thread_count
    )
    random_generator = numpy.random.default_rng(SEED)
    is_holding = numpy.ones(SHAKEN_HAND_COUNT, dtype=bool)
    revolutions = numpy.zeros(SHAKEN_HAND_COUNT)
    actions = numpy.zeros((SHAKEN_HAND_COUNT, hand.motor_count))
    for step in range(round(SHAKING_DURATION_S / CONTROL_PERIOD_S)):
        if step % STEPS_PER_SHAKE == 0:
            actions = SHAKE_AMPLITUDE * random_generator.uniform(-1.0, 1.0, actions.shape)
        step_result = environment.step(actions)
        revolutions[is_holding] = step_result.revolutions[is_holding]
        is_holding &= ~step_result.is_dropped
    return float(numpy.abs(revolutions).mean())


def format_verdict(*, meets_criterion: bool) -> str:
    if meets_criterion:
        return "통과"
    return "기준에 못 미침"


def is_cube_held_by_still_hand(hand: RotationHand, thread_count: int | None) -> bool:
    meets_all_criteria = True
    for label, randomization_scale in CHECKED_RANDOMIZATION_SCALES.items():
        drop_rate = measure_still_hand_drop_rate(hand, randomization_scale, thread_count)
        meets_criterion = drop_rate <= MAX_DROP_RATE
        meets_all_criteria &= meets_criterion
        print(
            f"[확인] {hand.name}({label}): 가만히 있을 때 {HOLDING_DURATION_S:.0f}초 안에 떨어뜨린 비율 "
            f"{drop_rate * PERCENT:.1f}%(에피소드 {EPISODE_COUNT}개, 기준 {MAX_DROP_RATE * PERCENT:.0f}% 이하, "
            f"{format_verdict(meets_criterion=meets_criterion)})",
            flush=True,
        )
    return meets_all_criteria


def is_rotation_same_with_finer_physics(hand: RotationHand, thread_count: int | None) -> bool:
    timestep_s = hand.physics_timestep_s
    revolutions = measure_shaken_hand_revolutions(hand, thread_count)
    finer_hand = replace(hand, physics_timestep_s=timestep_s / 2)
    revolutions_with_finer_physics = measure_shaken_hand_revolutions(finer_hand, thread_count)
    meets_criterion = abs(revolutions - revolutions_with_finer_physics) <= MAX_REVOLUTION_DIFFERENCE
    print(
        f"[확인] {hand.name}: {SHAKING_DURATION_S:.0f}초 동안 흔들 때 정육면체가 돈 바퀴 수. 물리를 "
        f"{timestep_s * MILLISECONDS_PER_SECOND:g}ms 간격으로 계산하면 {revolutions:.3f}, "
        f"{timestep_s / 2 * MILLISECONDS_PER_SECOND:g}ms 간격으로 계산하면 {revolutions_with_finer_physics:.3f}"
        f"(기준: 차이 {MAX_REVOLUTION_DIFFERENCE} 이하, "
        f"{format_verdict(meets_criterion=meets_criterion)})",
        flush=True,
    )
    return meets_criterion


def main() -> None:
    parser = argparse.ArgumentParser(description="학습하기 전에, 손과 정육면체의 시뮬레이션이 믿을 만한지 확인한다.")
    add_hand_options(parser)
    parser.add_argument("--threads", type=int, default=None, help="물리를 계산할 CPU 스레드의 수")
    arguments = parser.parse_args()
    hand = load_selected_hand(arguments)
    results = [
        is_cube_held_by_still_hand(hand, arguments.threads),
        is_rotation_same_with_finer_physics(hand, arguments.threads),
    ]
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
