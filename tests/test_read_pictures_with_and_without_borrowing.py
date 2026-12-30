"""보호 없이 읽기와 빌려 읽기를 견주는 실험의 부품: 장면의 번호를 적고 읽기, 찢어진 장면을 세기, 팔의 흔들림."""

from __future__ import annotations

import math

import numpy
import pytest
from pictures_of_the_swinging_arm import LARGEST_ANGLE_OF_THE_SWING_RAD, PICTURES_PER_SECOND, angle_of_the_swing_rad
from read_pictures_with_and_without_borrowing import (
    PICTURES_OF_A_SWING,
    PicturesSeen,
    number_of_torn_pictures,
    numbers_written_in,
    write_the_number,
)


def blank_picture() -> numpy.ndarray:
    return numpy.full((4, 6, 3), 200, dtype=numpy.uint8)


@pytest.mark.parametrize("number", [0, 1, 255, 256, 300, 65_536])
def test_the_number_is_read_back_from_every_row(number: int) -> None:
    picture = blank_picture()
    write_the_number(number, picture)
    assert list(numbers_written_in(picture)) == [number] * 4


def test_the_number_changes_only_the_first_pixel_of_a_row() -> None:
    picture = blank_picture()
    write_the_number(7, picture)
    assert numpy.all(picture[:, 1:] == 200)


def test_rows_of_two_pictures_show_two_numbers() -> None:
    picture = blank_picture()
    write_the_number(41, picture)
    write_the_number(44, picture[2:])
    assert list(numbers_written_in(picture)) == [41, 41, 44, 44]


def test_only_pictures_with_two_numbers_are_torn() -> None:
    numbers = numpy.array([[1, 1, 1], [2, 2, 3], [4, 4, 4], [5, 6, 7]])
    seen = PicturesSeen(pictures=numpy.zeros((4, 3, 1, 3), dtype=numpy.uint8), numbers_of_the_rows=numbers)
    assert number_of_torn_pictures(seen) == 2


def test_the_arm_is_back_where_it_started_after_a_swing() -> None:
    seconds_of_the_pictures = PICTURES_OF_A_SWING / PICTURES_PER_SECOND
    assert angle_of_the_swing_rad(0.0) == 0.0
    assert angle_of_the_swing_rad(seconds_of_the_pictures) == pytest.approx(0.0, abs=1e-12)
    assert angle_of_the_swing_rad(seconds_of_the_pictures / 4) == pytest.approx(LARGEST_ANGLE_OF_THE_SWING_RAD)
    assert math.degrees(LARGEST_ANGLE_OF_THE_SWING_RAD) == pytest.approx(45.0)
