"""디딘 발이 미끄러진 거리를 재는 것의 테스트. MuJoCo Playground가 없으면 건너뛴다."""

import mujoco
import numpy
import pytest

pytest.importorskip("mujoco_playground.robots.g1.sim")

from g1_that_tracks_a_motion import G1ThatTracksAMotion, ReferenceMotion  # noqa: E402  위의 것이 없으면 건너뛴다.
from mujoco_playground.robots.g1.sim import device  # noqa: E402
from slides_of_the_feet import (  # noqa: E402
    SIDES,
    give_the_soles_a_friction,
    slides_since,
    soles_of,
    standing_feet_of,
)

STEPS_TO_SETTLE = 15
SPEED_OF_THE_PUSH = 1.0


def standing_robot(friction: float) -> G1ThatTracksAMotion:
    """무릎을 조금 굽히고 두 발로 선 로봇."""
    robot = G1ThatTracksAMotion(ReferenceMotion(*[numpy.zeros((2, 40, 4))] * 6))
    give_the_soles_a_friction(robot.model, friction)
    robot.data.qpos[:3] = device.KNEES_BENT_ROOT_POS
    robot.data.qpos[3:7] = device.KNEES_BENT_ROOT_QUAT
    robot.data.qpos[7:] = robot.middle_pose
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(STEPS_TO_SETTLE):
        robot.go_to(robot.middle_pose)
    return robot


def centimeters_slid_after_a_push(friction: float) -> float:
    robot = standing_robot(friction)
    robot.data.qvel[1] += SPEED_OF_THE_PUSH
    total = 0.0
    for _ in range(STEPS_TO_SETTLE):
        standing = standing_feet_of(robot)
        robot.go_to(robot.middle_pose)
        total += 100.0 * sum(slide.meters() for slide in slides_since(standing, robot))
    return total


def test_the_friction_is_given_to_every_sole() -> None:
    robot = standing_robot(0.35)
    for side in SIDES:
        soles = soles_of(robot.model, side)
        assert soles
        numpy.testing.assert_allclose(robot.model.geom_friction[soles, 0], 0.35)


def test_both_feet_of_a_standing_robot_are_found_on_the_floor() -> None:
    feet = standing_feet_of(standing_robot(0.6))
    assert len(feet) == len(SIDES)
    for foot in feet:
        assert foot.place[2] == pytest.approx(0.0, abs=0.01)


def test_the_feet_slide_further_on_a_slippery_floor() -> None:
    assert centimeters_slid_after_a_push(0.1) > 3.0 * centimeters_slid_after_a_push(1.0)
