"""실제 팔(SO-101 팔로워)과 시뮬레이션의 팔을 같은 말로 부린다.

정책과 MuJoCo는 각도를 rad로 말한다. LeRobot은 팔의 관절 다섯을 도로, 집게를 0(닫힘)에서 100(열림)으로 말한다.
UnitsOfTheFollower가 둘 사이를 바꾼다.
실제 팔의 각도 0은 로봇 파일의 각도 0과 다르다(영점). 그 차이도 거기서 더하고 뺀다.
영점은 사진에서 찾는다(find_the_camera_and_the_zeros.py).

FollowerInTheSimulation은 LeRobot 0.7.0의 SO-101 팔로워(SOFollower)와 같은 이름의 함수 둘을 갖는다.
  get_observation()  관절마다 지금의 각도를 읽는다.
  send_action(값)     관절마다 목표 각도를 보낸다.
그래서 정책을 돌리는 코드(run_the_reach_policy_on_the_arm.py)는 앞에 있는 것이 실제 팔인지 시뮬레이션인지 모른다.
시뮬레이션의 팔은 실제 팔의 기록에서 찾은 모터를 달고, 각도를 센서의 한 칸으로 반올림해 돌려준다.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol

import mujoco
import numpy
from motors_of_the_so101 import (
    RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR,
    MotorValues,
    move_with_a_delay,
    put_the_motors_into,
)
from so101_reach_environment import build_the_model_of_the_reach_environment
from so101_table_environment import PHYSICS_STEPS_PER_CONTROL_STEP, START_POSE_OF_THE_ARM_IN_RADIANS
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NAME_OF_THE_JAW = NAMES_OF_THE_ARM_JOINTS[-1]
ENDING_OF_THE_KEYS = ".pos"
VALUE_OF_THE_OPEN_JAW = 100.0
ZEROS_OF_THE_ROBOT_FILE = (0.0,) * len(NAMES_OF_THE_ARM_JOINTS)


class Follower(Protocol):
    """정책을 돌리는 코드가 팔에 바라는 것 둘. LeRobot의 SOFollower가 이 둘을 갖고 있다."""

    def get_observation(self) -> Mapping[str, float]:
        """관절마다 지금의 각도를 돌려준다. 이름은 'shoulder_pan.pos' 꼴이다."""

    def send_action(self, action: dict[str, float]) -> Mapping[str, float]:
        """관절마다 목표 각도를 보낸다."""


class UnitsOfTheFollower:
    """MuJoCo의 rad와 LeRobot의 값(팔은 도, 집게는 0~100) 사이를 바꾼다.

    zeros는 관절마다, LeRobot이 읽은 각도에 더하면 로봇 파일의 각도가 되는 값(rad)이다.
    limits_of_the_jaw는 집게가 다 닫힌 각도와 다 벌린 각도다. 주지 않으면 로봇 파일의 것이다.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        zeros: Sequence[float] = ZEROS_OF_THE_ROBOT_FILE,
        limits_of_the_jaw: tuple[float, float] | None = None,
    ) -> None:
        self.zeros = numpy.asarray(zeros, dtype=numpy.float64)
        closed, opened = model.joint(NAME_OF_THE_JAW).range
        if limits_of_the_jaw is not None:
            closed, opened = limits_of_the_jaw
        self.angle_of_the_closed_jaw = float(closed)
        self.width_of_the_jaw = float(opened) - float(closed)

    def radians_from(self, values: Mapping[str, float]) -> numpy.ndarray:
        """LeRobot이 준 값을 관절 여섯의 rad로 바꾼다. 순서는 NAMES_OF_THE_ARM_JOINTS와 같다."""
        radians = []
        for name in NAMES_OF_THE_ARM_JOINTS:
            value = float(values[name + ENDING_OF_THE_KEYS])
            if name == NAME_OF_THE_JAW:
                radians.append(self.angle_of_the_closed_jaw + self.width_of_the_jaw * value / VALUE_OF_THE_OPEN_JAW)
            else:
                radians.append(numpy.deg2rad(value))
        return numpy.array(radians) + self.zeros

    def values_from(self, radians: numpy.ndarray) -> dict[str, float]:
        """관절 여섯의 rad를 LeRobot에 보낼 값으로 바꾼다."""
        values = {}
        for name, angle in zip(NAMES_OF_THE_ARM_JOINTS, radians - self.zeros, strict=True):
            value = float(numpy.rad2deg(angle))
            if name == NAME_OF_THE_JAW:
                value = (float(angle) - self.angle_of_the_closed_jaw) / self.width_of_the_jaw * VALUE_OF_THE_OPEN_JAW
            values[name + ENDING_OF_THE_KEYS] = value
        return values


class FollowerInTheSimulation:
    """MuJoCo의 팔을 LeRobot의 팔로워처럼 부린다. 목표를 한 번 보내면 제어 주기 하나(1/30초)가 지나간다.

    units를 주면, 영점이 그만큼 다른 팔처럼 읽고 듣는다.
    """

    def __init__(self, motors: MotorValues, units: UnitsOfTheFollower | None = None) -> None:
        self.model = build_the_model_of_the_reach_environment()
        put_the_motors_into(self.model, motors)
        self.physics_steps_of_the_delay = motors.physics_steps_of_the_delay
        self.data = mujoco.MjData(self.model)
        if units is None:
            units = UnitsOfTheFollower(self.model)
        self.units = units
        self.addresses_of_the_angles = [int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.indices_of_the_actuators = [self.model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        self.go_back_to_the_start_pose()

    def go_back_to_the_start_pose(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.addresses_of_the_angles] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.data.ctrl[self.indices_of_the_actuators] = START_POSE_OF_THE_ARM_IN_RADIANS
        mujoco.mj_forward(self.model, self.data)

    def get_observation(self) -> dict[str, float]:
        angles = self.data.qpos[self.addresses_of_the_angles]
        ticks = numpy.round(angles / RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR)
        return self.units.values_from(ticks * RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        move_with_a_delay(
            self.model,
            self.data,
            self.indices_of_the_actuators,
            self.units.radians_from(action),
            self.physics_steps_of_the_delay,
            PHYSICS_STEPS_PER_CONTROL_STEP,
        )
        mujoco.mj_forward(self.model, self.data)
        return action
