"""시뮬레이션의 팔에 일부러 일으키는 고장. 실제 팔로는 할 수 없는 시험을 하려고 만들었다.

FaultyFollower는 시뮬레이션의 팔을 감싸고 있다가, 정해 둔 스텝부터 고장을 일으킨다. 정책을 실행하는 코드는 고장이 난
것을 알지 못한다. 고장과 상관없이 팔의 실제 각도는 real_angles에, 모터들이 내던 토크(N·m)는 torques에 스텝마다
저장한다.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy
from follower_of_the_so101 import POSITION_KEY_SUFFIX, SimulatedFollower
from run_reach_policy_on_arm import SimulationClock
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NO_FAULT = "고장 없음"
BLOCKED = "관절이 막힘"
NO_POWER = "모터의 힘이 빠짐"
FROZEN = "읽은 각도가 바뀌지 않음"
JUMP = "읽은 각도가 튐"
NO_ANSWER = "통신이 끊김"
LATE = "제어가 늦음"

BLOCKED_JOINT_FRICTION = 50.0
JUMP_ANGLE_DEG = 40.0
LATE_STEP_DURATION_S = 0.1


@dataclass(frozen=True)
class Fault:
    """고장 하나: 종류, 관절의 번호, 시작하는 스텝, 고장이 계속되는 스텝의 수."""

    kind: str
    joint: int
    first_step: int
    step_count: int

    def is_active_at(self, step: int) -> bool:
        return self.first_step <= step < self.first_step + self.step_count


class FaultyFollower:
    """LeRobot의 팔로워와 이름이 같은 함수 2개를 갖는다. 목표를 한 번 보낼 때마다 한 스텝으로 센다."""

    def __init__(self, follower: SimulatedFollower, clock: SimulationClock, fault: Fault) -> None:
        self.follower = follower
        self.clock = clock
        self.fault = fault
        self.step = -1
        self.last_valid_values = follower.get_observation()
        self.real_angles: list[numpy.ndarray] = []
        self.torques: list[numpy.ndarray] = []

    def get_observation(self) -> Mapping[str, float]:
        values = dict(self.follower.get_observation())
        if not self.fault.is_active_at(self.step):
            self.last_valid_values = values
            return values
        if self.fault.kind == NO_ANSWER:
            message = "시험을 위해 일으킨 고장: 모터가 대답하지 않습니다."
            raise ConnectionError(message)
        if self.fault.kind == FROZEN:
            return self.last_valid_values
        if self.fault.kind == JUMP:
            values[NAMES_OF_THE_ARM_JOINTS[self.fault.joint] + POSITION_KEY_SUFFIX] += JUMP_ANGLE_DEG
        return values

    def send_action(self, action: dict[str, float]) -> Mapping[str, float]:
        self.step += 1
        if self.step == self.fault.first_step:
            self.stop_joint()
        if self.fault.kind == LATE and self.fault.is_active_at(self.step):
            self.clock.wait_until(self.clock.read_time_s() + LATE_STEP_DURATION_S)
        self.follower.send_action(action)
        self.real_angles.append(self.follower.data.qpos[self.follower.addresses_of_the_angles])
        self.torques.append(numpy.abs(self.follower.data.actuator_force[self.follower.indices_of_the_actuators]))
        return action

    def stop_joint(self) -> None:
        """관절이 막히는 고장은 그 관절의 마찰을 50N·m으로 올리고, 힘이 빠지는 고장은 모터의 토크를 0으로 만든다."""
        model = self.follower.model
        name = NAMES_OF_THE_ARM_JOINTS[self.fault.joint]
        if self.fault.kind == BLOCKED:
            model.dof_frictionloss[int(model.joint(name).dofadr[0])] = BLOCKED_JOINT_FRICTION
        if self.fault.kind == NO_POWER:
            model.actuator_gainprm[model.actuator(name).id] = 0.0
            model.actuator_biasprm[model.actuator(name).id] = 0.0
