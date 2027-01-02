"""실제 팔(SO-101 팔로워)과 시뮬레이션의 팔을 같은 방법으로 움직이게 해 준다.

정책과 MuJoCo는 각도를 rad로 쓴다. LeRobot은 팔의 관절 5개를 도로, 집게를 0(닫힘)에서 100(열림)까지의 값으로 쓴다.
UnitsOfTheFollower가 두 단위를 서로 바꾼다.
실제 팔의 각도 0은 로봇 모델의 각도 0과 다르다(영점의 차이). 이 차이도 UnitsOfTheFollower가 더하고 뺀다.
영점은 카메라 이미지로 추정한다(estimate_camera_and_joint_zeros.py).

SimulatedFollower는 LeRobot 0.7.0의 SO-101 팔로워(SOFollower)와 이름이 같은 함수 2개를 갖는다.
  get_observation()  관절마다 지금의 각도를 읽는다.
  send_action(값)     관절마다 목표 각도를 보낸다.
그래서 정책을 실행하는 코드(run_reach_policy_on_arm.py)는 연결된 팔이 실제 팔인지 시뮬레이션인지 구분하지 않아도 된다.
시뮬레이션의 팔에는 실제 팔의 기록에서 찾은 모터 값을 넣고, 각도는 센서의 최소 단위(0.088도)로 반올림해서 돌려준다.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol

import mujoco
import numpy
from motors_of_the_so101 import (
    RADIANS_PER_TICK,
    MotorValues,
    put_the_motors_into,
    step_with_delay,
)
from so101_reach_environment import build_the_model_of_the_reach_environment
from so101_table_environment import PHYSICS_STEPS_PER_CONTROL_STEP, START_POSE_OF_THE_ARM_IN_RADIANS
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

JAW_NAME = NAMES_OF_THE_ARM_JOINTS[-1]
POSITION_KEY_SUFFIX = ".pos"
OPEN_JAW_VALUE = 100.0
ROBOT_FILE_ZEROS = (0.0,) * len(NAMES_OF_THE_ARM_JOINTS)


class Follower(Protocol):
    """정책을 실행하는 코드가 팔에 필요로 하는 함수 2개. LeRobot의 SOFollower에도 이 두 함수가 있다."""

    def get_observation(self) -> Mapping[str, float]:
        """관절마다 지금의 각도를 돌려준다. 이름은 'shoulder_pan.pos' 형식이다."""

    def send_action(self, action: dict[str, float]) -> Mapping[str, float]:
        """관절마다 목표 각도를 보낸다."""


class UnitsOfTheFollower:
    """MuJoCo의 rad와 LeRobot의 값(팔은 도, 집게는 0~100) 사이를 바꾼다.

    zeros는 관절마다, LeRobot이 읽은 각도에 더하면 로봇 모델의 각도가 되는 값(rad)이다.
        jaw_limits는 집게를 다 닫은 각도와 다 벌린 각도다. 주지 않으면 로봇 모델의 값을 쓴다.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        zeros: Sequence[float] = ROBOT_FILE_ZEROS,
        jaw_limits: tuple[float, float] | None = None,
    ) -> None:
        self.zeros = numpy.asarray(zeros, dtype=numpy.float64)
        closed, opened = model.joint(JAW_NAME).range
        if jaw_limits is not None:
            closed, opened = jaw_limits
        self.closed_jaw_angle_rad = float(closed)
        self.jaw_range_rad = float(opened) - float(closed)

    def convert_to_radians(self, values: Mapping[str, float]) -> numpy.ndarray:
        """LeRobot이 준 값을 관절 6개의 각도(rad)로 바꾼다. 순서는 NAMES_OF_THE_ARM_JOINTS와 같다."""
        joint_positions_rad = []
        for name in NAMES_OF_THE_ARM_JOINTS:
            value = float(values[name + POSITION_KEY_SUFFIX])
            if name == JAW_NAME:
                joint_positions_rad.append(self.closed_jaw_angle_rad + self.jaw_range_rad * value / OPEN_JAW_VALUE)
            else:
                joint_positions_rad.append(numpy.deg2rad(value))
        return numpy.array(joint_positions_rad) + self.zeros

    def convert_to_follower_values(self, joint_positions_rad: numpy.ndarray) -> dict[str, float]:
        """관절 6개의 각도(rad)를 LeRobot에 보낼 값으로 바꾼다."""
        values = {}
        for name, angle in zip(NAMES_OF_THE_ARM_JOINTS, joint_positions_rad - self.zeros, strict=True):
            value = float(numpy.rad2deg(angle))
            if name == JAW_NAME:
                value = (float(angle) - self.closed_jaw_angle_rad) / self.jaw_range_rad * OPEN_JAW_VALUE
            values[name + POSITION_KEY_SUFFIX] = value
        return values


class SimulatedFollower:
    """MuJoCo의 팔을 LeRobot의 팔로워와 같은 방법으로 움직인다. 목표를 한 번 보내면 제어 주기 하나(1/30초)가 지나간다.

    units를 주면, 영점이 그만큼 다른 팔처럼 각도를 읽고 목표를 받는다.
    """

    def __init__(self, motors: MotorValues, units: UnitsOfTheFollower | None = None) -> None:
        self.model = build_the_model_of_the_reach_environment()
        put_the_motors_into(self.model, motors)
        self.delay_physics_steps = motors.delay_physics_steps
        self.data = mujoco.MjData(self.model)
        if units is None:
            units = UnitsOfTheFollower(self.model)
        self.units = units
        self.addresses_of_the_angles = [int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.indices_of_the_actuators = [self.model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        self.return_to_start_pose()

    def return_to_start_pose(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.addresses_of_the_angles] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.data.ctrl[self.indices_of_the_actuators] = START_POSE_OF_THE_ARM_IN_RADIANS
        mujoco.mj_forward(self.model, self.data)

    def get_observation(self) -> dict[str, float]:
        angles = self.data.qpos[self.addresses_of_the_angles]
        ticks = numpy.round(angles / RADIANS_PER_TICK)
        return self.units.convert_to_follower_values(ticks * RADIANS_PER_TICK)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        step_with_delay(
            self.model,
            self.data,
            self.indices_of_the_actuators,
            self.units.convert_to_radians(action),
            self.delay_physics_steps,
            PHYSICS_STEPS_PER_CONTROL_STEP,
        )
        mujoco.mj_forward(self.model, self.data)
        return action
