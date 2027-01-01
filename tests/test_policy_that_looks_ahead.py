"""앞을 내다보는 정책의 테스트. 신경망 대신 본 것을 적어 두는 가짜를 쓴다."""

from dataclasses import replace

import mujoco
import numpy
import pytest
from camera_policy_of_the_arm import WhatTheArmSees
from motion_of_the_arm_ahead import (
    LONGEST_LOOK_AHEAD_NS,
    NANOSECONDS_OF_ONE_PHYSICS_STEP,
    ArmAtAMoment,
    MotionOfTheArmAhead,
    TargetsOnTheirWay,
)
from policy_that_looks_ahead import ExpectedDelay, PicturesOfAMoment, PolicyThatLooksAhead, PolicyThatSeesTheMoment
from so101_table_environment import (
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)

SPEEDS_OF_THE_CONTROLLER = (2.0, 2.0, 2.0, 2.0, 2.0, 5.0)
ONE_CYCLE_NS = 3 * NANOSECONDS_OF_ONE_PHYSICS_STEP
START = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS)
NOTHING = numpy.zeros((1, 1, 3), dtype=numpy.uint8)


def arm_at_rest(destination: numpy.ndarray) -> ArmAtAMoment:
    return ArmAtAMoment(
        time_ns=0,
        angles=START,
        speeds=numpy.zeros(6),
        commanded=START,
        destination=destination,
        number_of_the_last_targets=0,
    )


def moved(joint: int, change: float) -> numpy.ndarray:
    angles = START.copy()
    angles[joint] += change
    return angles


@pytest.fixture(scope="module")
def ahead() -> MotionOfTheArmAhead:
    return MotionOfTheArmAhead(SPEEDS_OF_THE_CONTROLLER, motors=None)


def test_no_time_ahead_is_the_present(ahead: MotionOfTheArmAhead) -> None:
    then = ahead.arm_at(0, arm_at_rest(moved(0, 0.05)), [])
    assert then.angles == pytest.approx(START)
    assert then.commanded == pytest.approx(START)


def test_the_command_is_divided_as_the_controller_divides_it(ahead: MotionOfTheArmAhead) -> None:
    """0.05rad은 0.02, 0.02, 0.01로 나뉜다. 첫 주기의 것은 바로 나간다."""
    arm = arm_at_rest(moved(0, 0.05))
    for cycles, expected in [(1, 0.02), (2, 0.04), (3, 0.05), (4, 0.05)]:
        then = ahead.arm_at(cycles * ONE_CYCLE_NS, arm, [])
        assert then.commanded[0] - START[0] == pytest.approx(expected), cycles


def test_targets_on_their_way_count_from_their_arrival(ahead: MotionOfTheArmAhead) -> None:
    arm = arm_at_rest(START)
    on_their_way = [TargetsOnTheirWay(2 * ONE_CYCLE_NS, moved(0, 0.5))]
    before = ahead.arm_at(2 * ONE_CYCLE_NS, arm, on_their_way)
    after = ahead.arm_at(3 * ONE_CYCLE_NS, arm, on_their_way)
    assert before.destination == pytest.approx(START)
    assert after.destination == pytest.approx(moved(0, 0.5))
    assert after.commanded[0] - START[0] == pytest.approx(0.02)


def test_the_arm_ahead_is_where_the_simulation_goes(ahead: MotionOfTheArmAhead) -> None:
    """같은 목표를 준 시뮬레이션의 팔과 0.1초 뒤의 자리를 견준다. 아무것도 닿지 않는 움직임이다."""
    environment = So101TableEnvironment(build_the_model_of_the_environment())
    environment.start_a_trial_on(5)
    destination = START + numpy.array([0.1, 0.12, -0.1, 0.1, 0.15, 0.3])
    commanded = START.copy()
    for step in range(30):
        if step % 3 == 0:
            largest_steps = numpy.asarray(SPEEDS_OF_THE_CONTROLLER) * 0.01
            commanded = commanded + numpy.clip(destination - commanded, -largest_steps, largest_steps)
            environment.data.ctrl[environment.indices_of_the_actuators] = commanded
        mujoco.mj_step(environment.model, environment.data)
    then = ahead.arm_at(30 * NANOSECONDS_OF_ONE_PHYSICS_STEP, arm_at_rest(destination), [])
    angles = environment.data.qpos[environment.addresses_of_the_joint_positions]
    assert numpy.max(numpy.abs(angles - START)) > 0.09
    assert then.angles == pytest.approx(angles, abs=1e-6)


def test_the_look_ahead_has_an_end(ahead: MotionOfTheArmAhead) -> None:
    arm = arm_at_rest(moved(0, 1.0))
    at_the_end = ahead.arm_at(LONGEST_LOOK_AHEAD_NS, arm, [])
    far_beyond = ahead.arm_at(100 * LONGEST_LOOK_AHEAD_NS, arm, [])
    assert far_beyond.commanded == pytest.approx(at_the_end.commanded)


class PolicyThatRemembers:
    """본 것을 적어 두고, 어깨를 0.05rad 더 돌리라고 한다."""

    def __init__(self) -> None:
        self.seen: list[WhatTheArmSees] = []

    def new_targets(self, seen: WhatTheArmSees) -> numpy.ndarray:
        self.seen.append(seen)
        new_targets = seen.targets.copy()
        new_targets[0] += 0.05
        return new_targets


def pictures_at(time_ns: int) -> PicturesOfAMoment:
    return PicturesOfAMoment(time_ns, NOTHING, NOTHING)


def test_targets_that_were_sent_and_not_yet_seen_are_counted(ahead: MotionOfTheArmAhead) -> None:
    """지연이 40ms면, 33ms 뒤의 장면을 볼 때 앞의 목표는 아직 닿지 않았다. 그래도 정책은 그것을 안다."""
    remembering = PolicyThatRemembers()
    policy = PolicyThatLooksAhead(remembering, ahead)
    policy.start_again()
    first = policy.new_targets(pictures_at(0), arm_at_rest(START), 40_000_000)
    arm_at_the_second_picture = replace(arm_at_rest(START), time_ns=33_333_333)
    second = policy.new_targets(pictures_at(33_333_333), arm_at_the_second_picture, 40_000_000)
    assert first[0] - START[0] == pytest.approx(0.05)
    assert second[0] - START[0] == pytest.approx(0.10)
    # 앞의 목표는 40ms에 닿고, 둘째 장면의 목표는 73ms에 닿는다. 그사이 어깨는 벌써 돌기 시작한다.
    assert remembering.seen[1].angles[0] - START[0] > 0.01


def test_targets_the_controller_has_received_are_not_counted_twice(ahead: MotionOfTheArmAhead) -> None:
    """예상보다 일찍 닿은 목표다. 보고에 이미 들어 있으므로 오고 있는 것으로 세지 않는다."""
    policy = PolicyThatLooksAhead(PolicyThatRemembers(), ahead)
    first = policy.new_targets(pictures_at(0), arm_at_rest(START), 40_000_000)
    has_come_early = replace(arm_at_rest(first), time_ns=33_333_333, number_of_the_last_targets=1)
    second = policy.new_targets(pictures_at(33_333_333), has_come_early, 40_000_000)
    assert second[0] - START[0] == pytest.approx(0.10)


def test_what_was_sent_before_the_arm_was_taken_over_is_forgotten(ahead: MotionOfTheArmAhead) -> None:
    policy = PolicyThatLooksAhead(PolicyThatRemembers(), ahead)
    policy.new_targets(pictures_at(0), arm_at_rest(START), 40_000_000)
    policy.start_again()
    again = policy.new_targets(pictures_at(33_333_333), arm_at_rest(START), 40_000_000)
    assert again[0] - START[0] == pytest.approx(0.05)


def test_the_policy_without_a_look_ahead_sees_the_arm_as_it_was() -> None:
    remembering = PolicyThatRemembers()
    policy = PolicyThatSeesTheMoment(remembering)
    policy.start_again()
    arm = arm_at_rest(moved(0, 0.05))
    policy.new_targets(pictures_at(0), arm, 40_000_000)
    assert remembering.seen[0].angles is arm.angles
    assert remembering.seen[0].targets is arm.destination


def test_the_expected_delay_is_the_middle_of_the_last_ones() -> None:
    delay = ExpectedDelay(first_guess_ns=20, number_remembered=3)
    assert delay.value_ns() == 20
    for measured in (900, 10, 12, 11):
        delay.remember(measured)
    assert delay.value_ns() == 11
