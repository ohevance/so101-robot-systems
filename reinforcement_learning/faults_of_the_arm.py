"""시뮬레이션의 팔에 넣는 고장. 실제 팔로는 할 수 없는 시험을 하려고 만든다.

FollowerWithAFault는 시뮬레이션의 팔을 감싸고 있다가, 정해 둔 스텝부터 고장을 낸다. 정책을 돌리는 코드는 고장이 난 것을
모른다. 고장과 상관없이 팔의 진짜 각도는 real_angles에, 모터들이 내던 힘(N·m)은 torques에 스텝마다 적어 둔다.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy
from follower_of_the_so101 import ENDING_OF_THE_KEYS, FollowerInTheSimulation
from run_the_reach_policy_on_the_arm import ClockOfTheSimulation
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NO_FAULT = "고장 없음"
BLOCKED = "관절이 막힘"
NO_POWER = "모터의 힘이 빠짐"
FROZEN = "읽은 각도가 굳음"
JUMP = "읽은 각도가 튐"
NO_ANSWER = "통신이 끊김"
LATE = "제어가 늦음"

FRICTION_OF_A_BLOCKED_JOINT = 50.0
DEGREES_OF_A_JUMP = 40.0
SECONDS_OF_A_LATE_STEP = 0.1


@dataclass(frozen=True)
class Fault:
    """고장 하나: 종류, 관절의 번호, 시작하는 스텝, 이어지는 스텝의 수."""

    kind: str
    joint: int
    first_step: int
    number_of_steps: int

    def is_on_at(self, step: int) -> bool:
        return self.first_step <= step < self.first_step + self.number_of_steps


class FollowerWithAFault:
    """LeRobot의 팔로워와 같은 함수 둘을 갖는다. 스텝은 목표를 보낼 때마다 하나씩 센다."""

    def __init__(self, follower: FollowerInTheSimulation, clock: ClockOfTheSimulation, fault: Fault) -> None:
        self.follower = follower
        self.clock = clock
        self.fault = fault
        self.step = -1
        self.last_good_values = follower.get_observation()
        self.real_angles: list[numpy.ndarray] = []
        self.torques: list[numpy.ndarray] = []

    def get_observation(self) -> Mapping[str, float]:
        values = dict(self.follower.get_observation())
        if not self.fault.is_on_at(self.step):
            self.last_good_values = values
            return values
        if self.fault.kind == NO_ANSWER:
            message = "시험으로 넣은 고장: 모터가 대답하지 않습니다."
            raise ConnectionError(message)
        if self.fault.kind == FROZEN:
            return self.last_good_values
        if self.fault.kind == JUMP:
            values[NAMES_OF_THE_ARM_JOINTS[self.fault.joint] + ENDING_OF_THE_KEYS] += DEGREES_OF_A_JUMP
        return values

    def send_action(self, action: dict[str, float]) -> Mapping[str, float]:
        self.step += 1
        if self.step == self.fault.first_step:
            self.break_the_joint()
        if self.fault.kind == LATE and self.fault.is_on_at(self.step):
            self.clock.wait_until(self.clock.now() + SECONDS_OF_A_LATE_STEP)
        self.follower.send_action(action)
        self.real_angles.append(self.follower.data.qpos[self.follower.addresses_of_the_angles])
        self.torques.append(numpy.abs(self.follower.data.actuator_force[self.follower.indices_of_the_actuators]))
        return action

    def break_the_joint(self) -> None:
        """막힘은 관절의 마찰을 50N·m으로 올리고, 힘이 빠짐은 모터가 내는 힘을 0으로 만든다."""
        model = self.follower.model
        name = NAMES_OF_THE_ARM_JOINTS[self.fault.joint]
        if self.fault.kind == BLOCKED:
            model.dof_frictionloss[int(model.joint(name).dofadr[0])] = FRICTION_OF_A_BLOCKED_JOINT
        if self.fault.kind == NO_POWER:
            model.actuator_gainprm[model.actuator(name).id] = 0.0
            model.actuator_biasprm[model.actuator(name).id] = 0.0
