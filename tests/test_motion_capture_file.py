"""모션 캡처 파일(BVH)을 바르게 읽는지 확인한다: 위치, 회전을 곱하는 순서, 단위와 축."""

from pathlib import Path

import numpy
import pytest
from motion_capture_file import METERS_PER_FILE_UNIT, HumanMotion, compute_axis_rotations, read_motion_file

SMALL_FILE = """HIERARCHY
ROOT Hips
{
    OFFSET 0.0 0.0 0.0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    JOINT LeftUpLeg
    {
        OFFSET 1.0 0.0 0.0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT LeftLeg
        {
            OFFSET 0.0 -4.0 0.0
            CHANNELS 3 Zrotation Yrotation Xrotation
            End Site
            {
                OFFSET 0.0 -1.0 0.0
            }
        }
    }
    JOINT Spine1
    {
        OFFSET 0.0 2.0 0.0
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site
        {
            OFFSET 0.0 1.0 0.0
        }
    }
}
MOTION
Frames: 2
Frame Time: .0083333
0 10 0 0 0 0 0 0 0 0 0 0 0 0 0
0 10 5 0 90 0 0 0 -90 0 0 0 0 0 0
"""


@pytest.fixture
def small_motion(tmp_path: Path) -> HumanMotion:
    path = tmp_path / "small.bvh"
    path.write_text(SMALL_FILE, encoding="utf-8")
    return read_motion_file(path)


def test_joints_are_read_in_file_order(small_motion: HumanMotion) -> None:
    assert small_motion.joint_names == ("Hips", "LeftUpLeg", "LeftLeg", "Spine1")
    assert small_motion.frame_period_s == pytest.approx(1 / 120, abs=1e-5)


def test_first_pose_uses_robot_axes(small_motion: HumanMotion) -> None:
    """파일의 위(Y)는 로봇의 z, 앞(Z)은 x, 왼쪽(X)은 y가 된다."""
    positions_in_file_units = small_motion.positions_m[0] / METERS_PER_FILE_UNIT
    assert positions_in_file_units[0] == pytest.approx([0.0, 0.0, 10.0])
    assert positions_in_file_units[1] == pytest.approx([0.0, 1.0, 10.0])
    assert positions_in_file_units[2] == pytest.approx([0.0, 1.0, 6.0])
    assert positions_in_file_units[3] == pytest.approx([0.0, 0.0, 12.0])


def test_hip_rotation_moves_leg(small_motion: HumanMotion) -> None:
    """골반이 수직축을 중심으로 90도 돌면, 왼쪽(y)에 있던 다리가 뒤쪽(-x)으로 간다."""
    positions_in_file_units = small_motion.positions_m[1] / METERS_PER_FILE_UNIT
    assert positions_in_file_units[0] == pytest.approx([5.0, 0.0, 10.0])
    assert positions_in_file_units[1] == pytest.approx([4.0, 0.0, 10.0])
    assert numpy.linalg.norm(positions_in_file_units[2] - positions_in_file_units[1]) == pytest.approx(4.0)
    assert positions_in_file_units[2, 2] == pytest.approx(10.0)


def test_rotations_are_relative_to_first_pose(small_motion: HumanMotion) -> None:
    assert small_motion.rotations[0] == pytest.approx(numpy.tile(numpy.eye(3), (4, 1, 1)))
    hip_forward = small_motion.rotations[1, 0] @ [1.0, 0.0, 0.0]
    assert hip_forward == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


@pytest.mark.parametrize(
    ("axis", "before", "after"),
    [("X", [0, 1, 0], [0, 0, 1]), ("Y", [0, 0, 1], [1, 0, 0]), ("Z", [1, 0, 0], [0, 1, 0])],
)
def test_quarter_turn_follows_right_hand_rule(axis: str, before: list[int], after: list[int]) -> None:
    rotation = compute_axis_rotations(axis, numpy.array([90.0]))[0]
    assert rotation @ before == pytest.approx(after, abs=1e-12)


@pytest.mark.parametrize(("name", "frame_rate_hz"), [("61_01", 60.0), ("36_02", 120.0), ("99_01", 119.99)])
def test_frame_rate_comes_from_verified_subject_list(tmp_path: Path, name: str, frame_rate_hz: float) -> None:
    """목록에서 확인한 사람이면, 파일에 적힌 값이 아니라 목록의 값을 쓴다. 모르는 사람이면 파일의 값을 쓴다."""
    path = tmp_path / f"{name}.bvh"
    path.write_text(SMALL_FILE, encoding="utf-8")
    assert 1.0 / read_motion_file(path).frame_period_s == pytest.approx(frame_rate_hz, abs=0.02)
