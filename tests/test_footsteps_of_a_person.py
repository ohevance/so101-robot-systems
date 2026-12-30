"""사람의 발자국을 로봇의 크기로 줄이는 부분의 테스트: 디딘 구간, 붙잡는 방향, 미끄러지지 않음."""

import numpy
import pytest
from footsteps_of_a_person import (
    BodyOfTheRobot,
    footsteps_for,
    held_while_standing,
    nearest_rotations,
    smoothed,
    stretches_of,
    turn_that_brings_up,
    turns_of_the_foot,
    without_short_stands,
)
from motion_capture_file import MotionOfAPerson

NAMES = (
    "Hips",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
)
ROBOT = BodyOfTheRobot(
    length_of_the_leg=0.624,
    half_width_of_the_hips=0.119,
    height_of_the_ankle=0.035,
    height_of_the_pelvis_above_the_hips=0.133,
)


def person_who_lifts_the_left_foot(frames: int = 100) -> MotionOfAPerson:
    """앞의 40프레임은 두 발로 서 있고, 그 뒤 20프레임 동안 왼발을 30cm 앞으로 옮긴 다음 다시 선다."""
    places = numpy.zeros((frames, len(NAMES), 3))
    for sign, first in ((1.0, 1), (-1.0, 5)):
        places[:, first] = (0.0, sign * 0.09, 0.95)
        places[:, first + 1] = (0.0, sign * 0.09, 0.52)
        places[:, first + 2] = (0.0, sign * 0.09, 0.08)
        places[:, first + 3] = (0.13, sign * 0.09, 0.04)
    places[:, 0] = (0.0, 0.0, 1.05)
    share = numpy.clip((numpy.arange(frames) - 40) / 20, 0.0, 1.0)
    for joint in (3, 4):
        places[:, joint, 0] += 0.3 * share
        places[:, joint, 2] += 0.2 * numpy.sin(numpy.pi * share)
    turns = numpy.tile(numpy.eye(3), (frames, len(NAMES), 1, 1))
    return MotionOfAPerson(NAMES, places, turns, 0.02)


def test_the_foot_that_moves_does_not_stand() -> None:
    footsteps = footsteps_for(person_who_lifts_the_left_foot(), ROBOT)
    assert footsteps.stands[:, 1].all()
    assert footsteps.stands[:38, 0].all()
    assert not footsteps.stands[43:58, 0].any()
    assert footsteps.stands[63:, 0].all()


def test_a_standing_foot_stays_where_it_is() -> None:
    footsteps = footsteps_for(person_who_lifts_the_left_foot(), ROBOT)
    assert numpy.ptp(footsteps.feet[:, 1], axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert footsteps.feet[0, 1, 2] == pytest.approx(ROBOT.height_of_the_ankle)


def test_the_steps_are_as_long_as_the_legs_allow_and_as_wide_as_the_hips() -> None:
    """사람의 다리는 0.87m, 로봇의 다리는 0.624m다. 걸음은 그 비로 줄고, 두 발의 사이는 로봇의 골반의 너비가 된다."""
    footsteps = footsteps_for(person_who_lifts_the_left_foot(), ROBOT)
    scale = 0.624 / 0.87
    assert footsteps.feet[-1, 0, 0] - footsteps.feet[0, 0, 0] == pytest.approx(0.3 * scale, abs=1e-6)
    assert footsteps.feet[0, 0, 1] - footsteps.feet[0, 1, 1] == pytest.approx(2 * 0.119, abs=1e-6)


def test_the_stretches_are_found_and_short_ones_are_dropped() -> None:
    flags = numpy.array([True, True, False, True, False, True, True, True])
    assert stretches_of(flags) == [(0, 2), (3, 4), (5, 8)]
    assert without_short_stands(flags, 2).tolist() == [True, True, False, False, False, True, True, True]


def test_the_direction_is_held_while_the_foot_stands() -> None:
    angles = numpy.arange(10.0)
    stands = numpy.zeros(10, dtype=bool)
    stands[0:3] = True
    stands[7:10] = True
    held = held_while_standing(angles, stands)
    assert held[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert held[7:] == pytest.approx([8.0, 8.0, 8.0])
    assert numpy.all(numpy.diff(held) >= 0.0)


def test_smoothing_keeps_a_value_that_does_not_change() -> None:
    values = numpy.full((30, 2), 3.0)
    assert smoothed(values, 2.0) == pytest.approx(values)


def test_a_mixed_matrix_becomes_a_rotation_again() -> None:
    mixed = numpy.eye(3)[None] * 0.7
    assert nearest_rotations(mixed)[0] == pytest.approx(numpy.eye(3))


def test_a_foot_that_is_tilted_in_the_first_pose_is_flat_when_it_stands() -> None:
    """T자로 선 자세의 발이 실제로 선 발과 10도 다르면, 선 발의 방향은 10도 기운 것으로 나온다. 그것을 바로잡는다."""
    motion = person_who_lifts_the_left_foot()
    angle = numpy.radians(10.0)
    tilt = numpy.array(
        [[numpy.cos(angle), 0.0, numpy.sin(angle)], [0.0, 1.0, 0.0], [-numpy.sin(angle), 0.0, numpy.cos(angle)]]
    )
    motion.turns[:, NAMES.index("LeftFoot")] = tilt
    footsteps = footsteps_for(motion, ROBOT)
    turns = turns_of_the_foot(motion, 0, footsteps.stands[:, 0])
    assert turns[0] @ [0.0, 0.0, 1.0] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)


def test_the_smallest_turn_brings_up_to_a_direction() -> None:
    direction = numpy.array([0.6, 0.0, 0.8])
    turn = turn_that_brings_up(direction)
    assert turn @ [0.0, 0.0, 1.0] == pytest.approx(direction)
    assert turn @ turn.T == pytest.approx(numpy.eye(3))
