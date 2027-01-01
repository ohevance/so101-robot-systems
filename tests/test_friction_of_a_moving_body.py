"""무게중심이 움직인 길에서 드는 마찰을 셈하는 것의 테스트. 답을 아는 움직임으로 견준다."""

import numpy
import pytest
from friction_of_a_moving_body import GRAVITY, SMALLEST_SUPPORT, friction_needed, smoothed_over_time

SECONDS_OF_A_FRAME = 0.02


def path_with(accelerations: tuple[float, float, float], frames: int = 100) -> numpy.ndarray:
    """그 가속도로 고르게 빨라지는 무게중심."""
    seconds = numpy.arange(frames)[:, None] * SECONDS_OF_A_FRAME
    return 0.5 * numpy.array(accelerations) * seconds**2


def test_a_standing_body_needs_no_friction() -> None:
    needed = friction_needed(numpy.tile([0.1, 0.2, 0.8], (80, 1)), SECONDS_OF_A_FRAME)
    numpy.testing.assert_allclose(needed, 0.0, atol=1e-9)


def test_a_body_pushed_sideways_needs_the_share_of_the_gravity() -> None:
    needed = friction_needed(path_with((3.0, 4.0, 0.0)), SECONDS_OF_A_FRAME)
    assert needed[50] == pytest.approx(5.0 / GRAVITY, rel=1e-3)


def test_a_body_that_rises_presses_harder_on_the_floor() -> None:
    rising = friction_needed(path_with((3.0, 0.0, 2.0)), SECONDS_OF_A_FRAME)
    assert rising[50] == pytest.approx(3.0 / (GRAVITY + 2.0), rel=1e-3)


def test_a_body_in_the_air_is_left_out() -> None:
    falling = friction_needed(path_with((3.0, 0.0, -GRAVITY * (1.0 - SMALLEST_SUPPORT / 2))), SECONDS_OF_A_FRAME)
    numpy.testing.assert_array_equal(falling, 0.0)


def test_the_first_and_the_last_frames_are_not_judged() -> None:
    needed = friction_needed(path_with((3.0, 0.0, 0.0)), SECONDS_OF_A_FRAME)
    assert needed[0] == 0.0
    assert needed[-1] == 0.0


def test_smoothing_keeps_the_number_of_frames_and_a_constant() -> None:
    values = numpy.tile([1.0, -2.0, 3.0], (40, 1))
    numpy.testing.assert_allclose(smoothed_over_time(values, 13), values)
