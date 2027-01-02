"""사람의 발 위치를 로봇의 크기에 맞게 줄이는지 확인한다: 바닥을 딛고 있는 구간, 고정한 방향, 미끄러지지 않는 발."""

import numpy
import pytest
from footstep_retargeting import (
    RobotDimensions,
    compute_foot_rotations,
    compute_robot_footsteps,
    compute_rotation_from_up_to,
    find_nearest_rotations,
    find_true_intervals,
    hold_angles_during_stance,
    remove_short_stances,
    smooth_over_frames,
)
from motion_capture_file import HumanMotion

JOINT_NAMES = (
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
ROBOT_DIMENSIONS = RobotDimensions(
    leg_length_m=0.624,
    hip_half_width_m=0.119,
    ankle_height_m=0.035,
    pelvis_height_above_hips_m=0.133,
)


def make_motion_with_left_step(frames: int = 100) -> HumanMotion:
    """처음 40프레임은 두 발로 서 있는다. 그다음 20프레임 동안 왼발을 30cm 앞으로 옮기고 다시 선다."""
    positions_m = numpy.zeros((frames, len(JOINT_NAMES), 3))
    for sign, first_index in ((1.0, 1), (-1.0, 5)):
        positions_m[:, first_index] = (0.0, sign * 0.09, 0.95)
        positions_m[:, first_index + 1] = (0.0, sign * 0.09, 0.52)
        positions_m[:, first_index + 2] = (0.0, sign * 0.09, 0.08)
        positions_m[:, first_index + 3] = (0.13, sign * 0.09, 0.04)
    positions_m[:, 0] = (0.0, 0.0, 1.05)
    step_progress = numpy.clip((numpy.arange(frames) - 40) / 20, 0.0, 1.0)
    for joint_index in (3, 4):
        positions_m[:, joint_index, 0] += 0.3 * step_progress
        positions_m[:, joint_index, 2] += 0.2 * numpy.sin(numpy.pi * step_progress)
    rotations = numpy.tile(numpy.eye(3), (frames, len(JOINT_NAMES), 1, 1))
    return HumanMotion(JOINT_NAMES, positions_m, rotations, 0.02)


def test_moving_foot_is_not_in_stance() -> None:
    footsteps = compute_robot_footsteps(make_motion_with_left_step(), ROBOT_DIMENSIONS)
    assert footsteps.is_stance[:, 1].all()
    assert footsteps.is_stance[:38, 0].all()
    assert not footsteps.is_stance[43:58, 0].any()
    assert footsteps.is_stance[63:, 0].all()


def test_stance_foot_does_not_move() -> None:
    footsteps = compute_robot_footsteps(make_motion_with_left_step(), ROBOT_DIMENSIONS)
    assert numpy.ptp(footsteps.foot_positions_m[:, 1], axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert footsteps.foot_positions_m[0, 1, 2] == pytest.approx(ROBOT_DIMENSIONS.ankle_height_m)


def test_step_scales_with_leg_length_and_hip_width() -> None:
    """사람의 다리는 0.87m, 로봇의 다리는 0.624m다. 걸음의 길이는 그 비율로 줄고, 두 발의 간격은 로봇의 골반 너비와
    같아진다."""
    footsteps = compute_robot_footsteps(make_motion_with_left_step(), ROBOT_DIMENSIONS)
    scale = 0.624 / 0.87
    assert footsteps.foot_positions_m[-1, 0, 0] - footsteps.foot_positions_m[0, 0, 0] == pytest.approx(
        0.3 * scale, abs=1e-6
    )
    assert footsteps.foot_positions_m[0, 0, 1] - footsteps.foot_positions_m[0, 1, 1] == pytest.approx(
        2 * 0.119, abs=1e-6
    )


def test_intervals_are_found_and_short_ones_are_removed() -> None:
    flags = numpy.array([True, True, False, True, False, True, True, True])
    assert find_true_intervals(flags) == [(0, 2), (3, 4), (5, 8)]
    assert remove_short_stances(flags, 2).tolist() == [True, True, False, False, False, True, True, True]


def test_angle_is_held_during_stance() -> None:
    angles = numpy.arange(10.0)
    is_stance = numpy.zeros(10, dtype=bool)
    is_stance[0:3] = True
    is_stance[7:10] = True
    held_angles = hold_angles_during_stance(angles, is_stance)
    assert held_angles[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert held_angles[7:] == pytest.approx([8.0, 8.0, 8.0])
    assert numpy.all(numpy.diff(held_angles) >= 0.0)


def test_smoothing_keeps_constant_values() -> None:
    values = numpy.full((30, 2), 3.0)
    assert smooth_over_frames(values, 2.0) == pytest.approx(values)


def test_scaled_matrix_becomes_rotation() -> None:
    mixed = numpy.eye(3)[None] * 0.7
    assert find_nearest_rotations(mixed)[0] == pytest.approx(numpy.eye(3))


def test_tilted_first_pose_foot_is_flat_in_stance() -> None:
    """T자로 선 자세의 발과 실제로 선 발의 방향이 10도 다르면, 선 발이 10도 기울어진 것으로 나온다. 그것을 바로잡는지
    확인한다."""
    motion = make_motion_with_left_step()
    angle = numpy.radians(10.0)
    tilt = numpy.array(
        [[numpy.cos(angle), 0.0, numpy.sin(angle)], [0.0, 1.0, 0.0], [-numpy.sin(angle), 0.0, numpy.cos(angle)]]
    )
    motion.rotations[:, JOINT_NAMES.index("LeftFoot")] = tilt
    footsteps = compute_robot_footsteps(motion, ROBOT_DIMENSIONS)
    rotations = compute_foot_rotations(motion, 0, footsteps.is_stance[:, 0])
    assert rotations[0] @ [0.0, 0.0, 1.0] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)


def test_rotation_brings_up_axis_to_direction() -> None:
    direction = numpy.array([0.6, 0.0, 0.8])
    rotation = compute_rotation_from_up_to(direction)
    assert rotation @ [0.0, 0.0, 1.0] == pytest.approx(direction)
    assert rotation @ rotation.T == pytest.approx(numpy.eye(3))
