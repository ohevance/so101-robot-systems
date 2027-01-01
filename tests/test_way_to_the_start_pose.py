"""팔을 시작 자세로 되돌리는 길의 테스트."""

import mujoco
import numpy
import pytest
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS, build_the_model_of_the_environment
from way_to_the_start_pose import (
    GRIPPER_THAT_HOLDS_NOTHING,
    HEIGHT_ABOVE_EVERYTHING,
    HEIGHT_TO_LET_GO,
    NEAR_ENOUGH,
    middle_of_the_places_the_policy_knows,
    way_that_puts_down_what_is_held,
    way_to_the_start_pose,
)

# 2026-12-29의 실패한 시도에서 팔이 멈춰 있던 각도 둘.
STUCK_AT_THE_BOX = numpy.array([-0.526, 0.451, -0.158, 0.729, -0.291, 0.114])
STUCK_ON_ITS_SIDE = numpy.array([-1.432, 1.03, -1.43, 1.099, -2.724, 0.128])


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


@pytest.mark.parametrize("angles", [STUCK_AT_THE_BOX, STUCK_ON_ITS_SIDE])
def test_the_hand_goes_straight_up_before_it_goes_home(model: mujoco.MjModel, angles: numpy.ndarray) -> None:
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    first_place = follower.place_of_the_hand_at(angles)
    way = way_to_the_start_pose(model, angles)
    places = [follower.place_of_the_hand_at(pose) for pose in way[:-1]]
    heights = [place[2] for place in places]
    assert len(places) > 0
    assert heights == sorted(heights)
    assert heights[-1] == pytest.approx(HEIGHT_ABOVE_EVERYTHING, abs=0.011)
    for place in places:
        assert numpy.linalg.norm(place[:2] - first_place[:2]) < 0.01, place


def test_the_way_ends_at_the_start_pose(model: mujoco.MjModel) -> None:
    way = way_to_the_start_pose(model, STUCK_AT_THE_BOX)
    assert way[-1].tolist() == list(START_POSE_OF_THE_ARM_IN_RADIANS)


def test_an_arm_that_is_already_there_goes_nowhere(model: mujoco.MjModel) -> None:
    start_pose = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS)
    just_inside = start_pose + numpy.array([0.0, NEAR_ENOUGH - 1e-6, 0.0, 0.0, 0.0, 0.0])
    just_outside = start_pose + numpy.array([0.0, NEAR_ENOUGH + 1e-6, 0.0, 0.0, 0.0, 0.0])
    assert len(way_to_the_start_pose(model, just_inside)) == 1
    assert len(way_to_the_start_pose(model, just_outside)) > 1


def test_a_hand_that_is_already_high_only_opens_and_goes_home(model: mujoco.MjModel) -> None:
    high = numpy.array([0.0, -0.6, 0.3, 0.5, 0.0, 0.0])
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    assert follower.place_of_the_hand_at(high)[2] > HEIGHT_ABOVE_EVERYTHING
    assert len(way_to_the_start_pose(model, high)) == 2


def test_the_gripper_lets_go_before_the_hand_moves(model: mujoco.MjModel) -> None:
    first = way_to_the_start_pose(model, STUCK_AT_THE_BOX)[0]
    assert first[:5].tolist() == STUCK_AT_THE_BOX[:5].tolist()
    assert first[5] == GRIPPER_THAT_HOLDS_NOTHING


def test_a_gripper_that_is_open_wider_stays_so(model: mujoco.MjModel) -> None:
    angles = STUCK_AT_THE_BOX.copy()
    angles[5] = 1.2
    assert way_to_the_start_pose(model, angles)[0][5] == 1.2


def test_what_is_held_is_let_go_only_above_the_known_place(model: mujoco.MjModel) -> None:
    grip = -0.17
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    way = way_that_puts_down_what_is_held(model, STUCK_AT_THE_BOX, grip)
    poses_that_hold = [pose for pose in way[:-1] if pose[5] == grip]
    poses_that_let_go = way[len(poses_that_hold) :]
    assert all(pose[5] != grip for pose in poses_that_let_go)
    last_place = follower.place_of_the_hand_at(poses_that_hold[-1])
    assert last_place == pytest.approx([*middle_of_the_places_the_policy_knows(), HEIGHT_TO_LET_GO], abs=0.003)
    first_open = poses_that_let_go[0]
    assert first_open[5] == GRIPPER_THAT_HOLDS_NOTHING
    assert first_open[:5].tolist() == poses_that_hold[-1][:5].tolist()
    assert way[-1].tolist() == list(START_POSE_OF_THE_ARM_IN_RADIANS)
