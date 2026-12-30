"""G1로 옮긴 동작이 쓸 만한지 잰다.

디딘 발이 미끄러지는가, 발이 바닥에 잠기는가, 팔다리가 사람과 같은 쪽을 가리키는가, 관절이 너무 빠르지 않은가를 본다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from footsteps_of_a_person import Footsteps
from human_motion_on_the_g1 import (
    LIMBS,
    NUMBER_OF_AXES,
    NUMBER_OF_VALUES_OF_THE_BASE,
    SIDES,
    G1ThatFollowsAPerson,
)

CENTIMETERS = 100.0

# 학습하기 전에 정한 기준. 가장 빠른 관절의 20rad/s는 이 로봇의 모터 가운데 가장 느린 것(무릎)의 빠르기다.
LARGEST_SLIP_IN_CENTIMETERS_PER_SECOND = 5.0
DEEPEST_SOLE_THAT_PASSES_IN_CENTIMETERS = -2.0
LARGEST_ANGLE_BETWEEN_THE_LIMBS_IN_DEGREES = 5.0
FASTEST_JOINT_THAT_PASSES_IN_RADIANS_PER_SECOND = 20.0


@dataclass(frozen=True)
class CheckOfAMotion:
    """동작 하나를 잰 값."""

    seconds: float
    slip_while_standing_in_centimeters_per_second: float
    deepest_sole_in_centimeters: float
    angle_between_the_limbs_in_degrees: float
    fastest_joint_in_radians_per_second: float

    @property
    def passes(self) -> bool:
        """네 기준을 모두 지키는가."""
        return (
            self.slip_while_standing_in_centimeters_per_second <= LARGEST_SLIP_IN_CENTIMETERS_PER_SECOND
            and self.deepest_sole_in_centimeters >= DEEPEST_SOLE_THAT_PASSES_IN_CENTIMETERS
            and self.angle_between_the_limbs_in_degrees <= LARGEST_ANGLE_BETWEEN_THE_LIMBS_IN_DEGREES
            and self.fastest_joint_in_radians_per_second <= FASTEST_JOINT_THAT_PASSES_IN_RADIANS_PER_SECOND
        )


class SolesOfTheG1:
    """발바닥에서 가장 낮은 점의 높이를 잰다. 발바닥은 충돌용 캡슐 일곱 개로 되어 있다."""

    def __init__(self, robot: G1ThatFollowsAPerson) -> None:
        self.model = robot.model
        self.data = mujoco.MjData(robot.model)
        self.capsules_of_the_feet = []
        for side in SIDES:
            capsules = []
            for number in range(self.model.ngeom):
                if self.model.geom(number).name.startswith(f"{side}_foot"):
                    capsules.append(number)
            self.capsules_of_the_feet.append(capsules)

    def lowest_points(self, poses: numpy.ndarray) -> numpy.ndarray:
        """[프레임, 왼쪽/오른쪽]의 가장 낮은 점의 높이(m)."""
        heights = numpy.zeros((len(poses), len(SIDES)))
        for frame, pose in enumerate(poses):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            for side, capsules in enumerate(self.capsules_of_the_feet):
                heights[frame, side] = self.lowest_point_of(capsules)
        return heights

    def lowest_point_of(self, capsules: list[int]) -> float:
        centers = self.data.geom_xpos[capsules, 2]
        turns = self.data.geom_xmat[capsules].reshape(-1, NUMBER_OF_AXES, NUMBER_OF_AXES)
        radii = self.model.geom_size[capsules, 0]
        reaches = numpy.abs(turns[:, 2, 2]) * self.model.geom_size[capsules, 1]
        return float(numpy.min(centers - reaches - radii))


def places_of_the_feet(robot: G1ThatFollowsAPerson, poses: numpy.ndarray) -> numpy.ndarray:
    """[프레임, 왼쪽/오른쪽, 3]의 발목의 자리."""
    data = mujoco.MjData(robot.model)
    places = numpy.zeros((len(poses), len(SIDES), NUMBER_OF_AXES))
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(robot.model, data)
        places[frame] = data.xpos[robot.feet]
    return places


def angles_between_the_limbs(
    robot: G1ThatFollowsAPerson, poses: numpy.ndarray, directions: numpy.ndarray
) -> numpy.ndarray:
    """[프레임, 뼈]의 사람과 로봇의 방향 차이(도)."""
    data = mujoco.MjData(robot.model)
    angles = numpy.zeros((len(poses), len(LIMBS)))
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(robot.model, data)
        arrows = data.xpos[robot.ends] - data.xpos[robot.starts]
        arrows /= numpy.linalg.norm(arrows, axis=1, keepdims=True)
        alike = numpy.clip(numpy.sum(arrows * directions[frame], axis=1), -1.0, 1.0)
        angles[frame] = numpy.degrees(numpy.arccos(alike))
    return angles


def check_the_motion(
    robot: G1ThatFollowsAPerson,
    poses: numpy.ndarray,
    footsteps: Footsteps,
    directions: numpy.ndarray,
    seconds_of_a_frame: float,
) -> CheckOfAMotion:
    """옮긴 동작 하나를 잰다."""
    places = places_of_the_feet(robot, poses)
    speeds = numpy.linalg.norm(numpy.gradient(places, seconds_of_a_frame, axis=0)[:, :, :2], axis=2)
    lowest = SolesOfTheG1(robot).lowest_points(poses)
    joints = poses[:, NUMBER_OF_VALUES_OF_THE_BASE:]
    speeds_of_the_joints = numpy.abs(numpy.gradient(joints, seconds_of_a_frame, axis=0))
    return CheckOfAMotion(
        seconds=len(poses) * seconds_of_a_frame,
        slip_while_standing_in_centimeters_per_second=CENTIMETERS * float(numpy.median(speeds[footsteps.stands])),
        deepest_sole_in_centimeters=CENTIMETERS * float(numpy.min(lowest)),
        angle_between_the_limbs_in_degrees=float(numpy.mean(angles_between_the_limbs(robot, poses, directions))),
        fastest_joint_in_radians_per_second=float(numpy.max(speeds_of_the_joints)),
    )
