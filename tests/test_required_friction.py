"""무게중심이 움직인 기록에서 필요한 마찰 계수를 바르게 계산하는지, 답을 아는 움직임으로 확인한다."""

import numpy
import pytest
from required_friction import GRAVITY_MPS2, MIN_SUPPORT_RATIO, compute_required_friction, smooth_with_hann_window

FRAME_PERIOD_S = 0.02


def make_accelerating_path(accelerations: tuple[float, float, float], frame_count: int = 100) -> numpy.ndarray:
    """무게중심이 주어진 가속도로 일정하게 빨라지는 기록을 만든다."""
    time_s = numpy.arange(frame_count)[:, None] * FRAME_PERIOD_S
    return 0.5 * numpy.array(accelerations) * time_s**2


def test_still_body_requires_no_friction() -> None:
    required_friction = compute_required_friction(numpy.tile([0.1, 0.2, 0.8], (80, 1)), FRAME_PERIOD_S)
    numpy.testing.assert_allclose(required_friction, 0.0, atol=1e-9)


def test_horizontal_acceleration_requires_friction() -> None:
    required_friction = compute_required_friction(make_accelerating_path((3.0, 4.0, 0.0)), FRAME_PERIOD_S)
    assert required_friction[50] == pytest.approx(5.0 / GRAVITY_MPS2, rel=1e-3)


def test_upward_acceleration_reduces_required_friction() -> None:
    rising_friction = compute_required_friction(make_accelerating_path((3.0, 0.0, 2.0)), FRAME_PERIOD_S)
    assert rising_friction[50] == pytest.approx(3.0 / (GRAVITY_MPS2 + 2.0), rel=1e-3)


def test_airborne_frames_are_excluded() -> None:
    falling_friction = compute_required_friction(
        make_accelerating_path((3.0, 0.0, -GRAVITY_MPS2 * (1.0 - MIN_SUPPORT_RATIO / 2))), FRAME_PERIOD_S
    )
    numpy.testing.assert_array_equal(falling_friction, 0.0)


def test_first_and_last_frames_are_zero() -> None:
    required_friction = compute_required_friction(make_accelerating_path((3.0, 0.0, 0.0)), FRAME_PERIOD_S)
    assert required_friction[0] == 0.0
    assert required_friction[-1] == 0.0


def test_smoothing_keeps_frame_count_and_constant_values() -> None:
    values = numpy.tile([1.0, -2.0, 3.0], (40, 1))
    numpy.testing.assert_allclose(smooth_with_hann_window(values, 13), values)
