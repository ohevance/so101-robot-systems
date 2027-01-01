"""모션 캡처 파일(BVH)을 읽는 부분의 테스트: 자리, 회전의 차례, 단위와 축."""

from pathlib import Path

import numpy
import pytest
from motion_capture_file import METERS_OF_ONE_UNIT, read_the_motion, rotations_about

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
def small_motion(tmp_path: Path) -> object:
    path = tmp_path / "small.bvh"
    path.write_text(SMALL_FILE, encoding="utf-8")
    return read_the_motion(path)


def test_the_joints_and_their_order_are_read(small_motion: object) -> None:
    assert small_motion.names == ("Hips", "LeftUpLeg", "LeftLeg", "Spine1")
    assert small_motion.seconds_of_a_frame == pytest.approx(1 / 120, abs=1e-5)


def test_the_first_pose_stands_with_the_left_side_to_the_left(small_motion: object) -> None:
    """파일의 위(Y)는 로봇의 z, 앞(Z)은 x, 왼쪽(X)은 y가 된다."""
    in_units = small_motion.places[0] / METERS_OF_ONE_UNIT
    assert in_units[0] == pytest.approx([0.0, 0.0, 10.0])
    assert in_units[1] == pytest.approx([0.0, 1.0, 10.0])
    assert in_units[2] == pytest.approx([0.0, 1.0, 6.0])
    assert in_units[3] == pytest.approx([0.0, 0.0, 12.0])


def test_a_turn_of_the_hips_carries_the_leg_with_it(small_motion: object) -> None:
    """골반이 위쪽 축으로 90도 돌면, 왼쪽(y)에 있던 다리는 뒤쪽(-x)으로 간다."""
    in_units = small_motion.places[1] / METERS_OF_ONE_UNIT
    assert in_units[0] == pytest.approx([5.0, 0.0, 10.0])
    assert in_units[1] == pytest.approx([4.0, 0.0, 10.0])
    assert numpy.linalg.norm(in_units[2] - in_units[1]) == pytest.approx(4.0)
    assert in_units[2, 2] == pytest.approx(10.0)


def test_the_turns_are_measured_from_the_first_pose(small_motion: object) -> None:
    assert small_motion.turns[0] == pytest.approx(numpy.tile(numpy.eye(3), (4, 1, 1)))
    ahead_of_the_hips = small_motion.turns[1, 0] @ [1.0, 0.0, 0.0]
    assert ahead_of_the_hips == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


@pytest.mark.parametrize(
    ("axis", "before", "after"),
    [("X", [0, 1, 0], [0, 0, 1]), ("Y", [0, 0, 1], [1, 0, 0]), ("Z", [1, 0, 0], [0, 1, 0])],
)
def test_a_quarter_turn_follows_the_right_hand(axis: str, before: list[int], after: list[int]) -> None:
    turn = rotations_about(axis, numpy.array([90.0]))[0]
    assert turn @ before == pytest.approx(after, abs=1e-12)


@pytest.mark.parametrize(("name", "pictures_in_a_second"), [("61_01", 60.0), ("36_02", 120.0), ("99_01", 119.99)])
def test_the_speed_comes_from_the_list_of_the_university(
    tmp_path: Path, name: str, pictures_in_a_second: float
) -> None:
    """목록에서 확인한 피험자는 파일에 적힌 것보다 목록이 먼저다. 모르는 피험자는 파일을 따른다."""
    path = tmp_path / f"{name}.bvh"
    path.write_text(SMALL_FILE, encoding="utf-8")
    assert 1.0 / read_the_motion(path).seconds_of_a_frame == pytest.approx(pictures_in_a_second, abs=0.02)
