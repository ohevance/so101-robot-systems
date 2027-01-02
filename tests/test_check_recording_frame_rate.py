"""재생 속도를 바르게 판정하는지 확인한다. 옆으로 흔들리는 사람의 동작을 만들고, 식으로 계산한 답과 비교한다."""

from dataclasses import replace

import numpy
import pytest
from check_recording_frame_rate import (
    BODY_SEGMENTS,
    compute_human_center_of_mass_m,
    compute_max_required_friction,
    describe_frame_rate_verdict,
    find_fastest_feasible_frame_rate_hz,
)
from motion_capture_file import HumanMotion
from required_friction import GRAVITY_MPS2

FRAME_COUNT = 1200
SWAY_AMPLITUDE_M = 0.10
SWAY_PERIOD_FRAMES = 120


def make_swaying_motion(frame_rate_hz: float) -> HumanMotion:
    """온몸이 120프레임마다 한 번씩, 좌우로 10cm 흔들리는 동작을 만든다."""
    joint_names = []
    for segment in BODY_SEGMENTS:
        for joint in (segment.first_joint, segment.last_joint):
            if joint not in joint_names:
                joint_names.append(joint)
    positions_m = numpy.zeros((FRAME_COUNT, len(joint_names), 3))
    sway_phases = numpy.arange(FRAME_COUNT) / SWAY_PERIOD_FRAMES
    positions_m[:, :, 1] = SWAY_AMPLITUDE_M * numpy.sin(2 * numpy.pi * sway_phases)[:, None]
    positions_m[:, :, 2] = 1.0
    rotations = numpy.tile(numpy.eye(3), (FRAME_COUNT, len(joint_names), 1, 1))
    return HumanMotion(tuple(joint_names), positions_m, rotations, 1.0 / frame_rate_hz)


def test_segment_masses_sum_to_whole_body() -> None:
    assert sum(segment.mass_fraction for segment in BODY_SEGMENTS) == pytest.approx(1.0)


def test_center_of_mass_follows_body() -> None:
    motion = make_swaying_motion(120.0)
    center_of_mass_m = compute_human_center_of_mass_m(motion)
    numpy.testing.assert_allclose(center_of_mass_m[:, 1], motion.positions_m[:, 0, 1], atol=1e-12)
    numpy.testing.assert_allclose(center_of_mass_m[:, 2], 1.0)


def test_required_friction_matches_sway_acceleration() -> None:
    """1초에 60프레임이면 2초에 한 번 흔들린다. 수평 가속도의 최댓값은 흔들리는 폭 x (2 x 원주율 x 0.5)^2이다."""
    max_friction = compute_max_required_friction(make_swaying_motion(60.0))
    assert max_friction == pytest.approx(SWAY_AMPLITUDE_M * numpy.pi**2 / GRAVITY_MPS2, rel=0.02)


def test_double_speed_requires_four_times_friction() -> None:
    slow_friction, fast_friction = (
        compute_max_required_friction(make_swaying_motion(60.0)),
        compute_max_required_friction(make_swaying_motion(120.0)),
    )
    assert fast_friction / slow_friction == pytest.approx(4.0, rel=0.05)


def test_fastest_feasible_frame_rate_is_found() -> None:
    """흔들리는 폭을 넓혀서, 필요한 마찰 계수가 120프레임이면 1을 넘고 60프레임이면 약 0.3인 동작을 만든다."""
    motion = make_swaying_motion(120.0)
    wide = replace(motion, positions_m=motion.positions_m * numpy.array([1.0, 3.0, 1.0]))
    assert compute_max_required_friction(wide) > 1.0
    assert find_fastest_feasible_frame_rate_hz(wide) == 60.0
    assert find_fastest_feasible_frame_rate_hz(motion) == 120.0


def test_no_frame_rate_fits_impossible_motion() -> None:
    motion = make_swaying_motion(120.0)
    wild = replace(motion, positions_m=motion.positions_m * numpy.array([1.0, 60.0, 1.0]))
    assert find_fastest_feasible_frame_rate_hz(wild) == 0.0


def test_verdict_names_suspicious_frame_rate() -> None:
    motion = make_swaying_motion(120.0)
    wide = replace(motion, positions_m=motion.positions_m * numpy.array([1.0, 3.0, 1.0]))
    assert "60프레임으로 찍은 것인지" in describe_frame_rate_verdict(wide)
    assert describe_frame_rate_verdict(motion) == "사람이 할 수 있음"
    assert describe_frame_rate_verdict(replace(wide, frame_period_s=1.0 / 60.0)) == "사람이 할 수 있음"
