"""찍은 빠르기를 사람의 몸으로 확인하는 것의 테스트. 옆으로 흔들리는 사람을 만들어, 손으로 셈한 값과 견준다."""

from dataclasses import replace

import numpy
import pytest
from check_the_speed_of_a_recording import (
    PARTS_OF_THE_BODY,
    centers_of_mass_of_the_person,
    fastest_speed_a_person_can_do,
    friction_the_person_needed,
    verdict_on_the_speed,
)
from friction_of_a_moving_body import GRAVITY
from motion_capture_file import MotionOfAPerson

PICTURES = 1200
WIDTH_OF_THE_SWAY = 0.10
PICTURES_OF_A_SWAY = 120


def swaying_person(pictures_in_a_second: float) -> MotionOfAPerson:
    """온몸이 120장마다 한 번씩, 좌우 10cm로 흔들린다."""
    names = []
    for part in PARTS_OF_THE_BODY:
        for joint in (part.first_joint, part.last_joint):
            if joint not in names:
                names.append(joint)
    places = numpy.zeros((PICTURES, len(names), 3))
    turns_of_the_sway = numpy.arange(PICTURES) / PICTURES_OF_A_SWAY
    places[:, :, 1] = WIDTH_OF_THE_SWAY * numpy.sin(2 * numpy.pi * turns_of_the_sway)[:, None]
    places[:, :, 2] = 1.0
    turns = numpy.tile(numpy.eye(3), (PICTURES, len(names), 1, 1))
    return MotionOfAPerson(tuple(names), places, turns, 1.0 / pictures_in_a_second)


def test_the_parts_make_a_whole_body() -> None:
    assert sum(part.share_of_the_weight for part in PARTS_OF_THE_BODY) == pytest.approx(1.0)


def test_the_center_follows_the_body() -> None:
    motion = swaying_person(120.0)
    centers = centers_of_mass_of_the_person(motion)
    numpy.testing.assert_allclose(centers[:, 1], motion.places[:, 0, 1], atol=1e-12)
    numpy.testing.assert_allclose(centers[:, 2], 1.0)


def test_the_friction_is_that_of_the_sway() -> None:
    """1초에 60장이면 2초에 한 번 흔들린다. 가장 큰 옆 가속도는 폭 x (2 x 파이 x 0.5)^2이다."""
    needed = friction_the_person_needed(swaying_person(60.0))
    assert needed == pytest.approx(WIDTH_OF_THE_SWAY * numpy.pi**2 / GRAVITY, rel=0.02)


def test_twice_the_speed_needs_four_times_the_friction() -> None:
    slow, fast = friction_the_person_needed(swaying_person(60.0)), friction_the_person_needed(swaying_person(120.0))
    assert fast / slow == pytest.approx(4.0, rel=0.05)


def test_the_fastest_speed_a_person_can_do() -> None:
    """폭을 넓혀, 120장이면 마찰이 1을 넘고 60장이면 0.3쯤 드는 흔들림을 만든다."""
    motion = swaying_person(120.0)
    wide = replace(motion, places=motion.places * numpy.array([1.0, 3.0, 1.0]))
    assert friction_the_person_needed(wide) > 1.0
    assert fastest_speed_a_person_can_do(wide) == 60.0
    assert fastest_speed_a_person_can_do(motion) == 120.0


def test_no_speed_fits_a_wild_motion() -> None:
    motion = swaying_person(120.0)
    wild = replace(motion, places=motion.places * numpy.array([1.0, 60.0, 1.0]))
    assert fastest_speed_a_person_can_do(wild) == 0.0


def test_the_words_about_a_suspicious_speed() -> None:
    motion = swaying_person(120.0)
    wide = replace(motion, places=motion.places * numpy.array([1.0, 3.0, 1.0]))
    assert "60장으로 찍은 것이 아닌지" in verdict_on_the_speed(wide)
    assert verdict_on_the_speed(motion) == "사람이 할 수 있음"
    assert verdict_on_the_speed(replace(wide, seconds_of_a_frame=1.0 / 60.0)) == "사람이 할 수 있음"
