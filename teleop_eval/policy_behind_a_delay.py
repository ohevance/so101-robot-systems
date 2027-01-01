"""장면을 본 때부터 목표가 모터에 닿기까지 시간이 걸리는 세계에서 정책을 돌린다. 물리와 판정은 과제 환경의 것이다.

과제 환경은 정책이 목표를 낼 때까지 멈춰 기다린다. 실제 로봇과 ROS 2로 도는 팔은 기다리지 않는다. 그 차이(지연)만 넣고
나머지는 모두 같게 해서, 성공률이 달라진 까닭이 지연인지 가린다.

  장면 k가 찍힘 ──── 지연 ────> 장면 k를 보고 낸 목표가 제어기에 닿음 ── 나눠 보내기 ──> 모터
  그동안 모터는 앞의 목표를 따라가고, 다음 장면은 그대로 1/30초 뒤에 찍힌다.

나눠 보내기는 ROS 2의 제어기(JointTargetGate)가 하는 일이다. 1초에 100번, 한 번에 정한 폭까지만 목표를 옮긴다.
"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy
from motion_of_the_arm_ahead import NANOSECONDS_OF_ONE_PHYSICS_STEP, PHYSICS_STEPS_OF_ONE_CYCLE, ArmAtAMoment
from numpy.typing import NDArray
from policy_that_looks_ahead import PicturesOfAMoment, PolicyOfTheRunningArm
from so101_pick_policy import TrialToRun
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    So101TableEnvironment,
)
from so101_table_scene import NAME_OF_THE_BLOCK, NUMBER_OF_POSITION_VALUES, NUMBER_OF_QUATERNION_VALUES

SECONDS_OF_ONE_CYCLE = PHYSICS_STEPS_OF_ONE_CYCLE * SECONDS_OF_ONE_PHYSICS_STEP


class CamerasOfTheTable(Protocol):
    """위쪽과 손목 카메라의 그림. PicturesOfThePickTask가 이 꼴이다."""

    def look(self, data: mujoco.MjData) -> tuple[NDArray[numpy.uint8], NDArray[numpy.uint8]]: ...


@dataclass(frozen=True)
class TargetsToArrive:
    """제어기로 가고 있는 목표와, 닿을 물리 스텝."""

    step_of_the_arrival: int
    targets: NDArray[numpy.float64]


@dataclass(frozen=True)
class WhatStandsBetween:
    """정책과 모터 사이에 있는 것: 지연(물리 스텝)과, 목표를 옮길 수 있는 가장 빠른 속도(rad/s)."""

    physics_steps_of_the_delay: int
    largest_speeds: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.physics_steps_of_the_delay < 0:
            raise ValueError(f"지연은 0보다 작을 수 없습니다: {self.physics_steps_of_the_delay}")
        if min(self.largest_speeds) <= 0.0:
            raise ValueError(f"속도의 한계는 0보다 커야 합니다: {self.largest_speeds}")


@dataclass(frozen=True)
class OutcomeOfATrial:
    is_success: bool
    seconds: float


class TableBehindADelay:
    def __init__(
        self, environment: So101TableEnvironment, cameras: CamerasOfTheTable, between: WhatStandsBetween
    ) -> None:
        self._delay = between.physics_steps_of_the_delay
        self._largest_step_in_a_cycle = numpy.asarray(between.largest_speeds) * SECONDS_OF_ONE_CYCLE
        self._environment = environment
        self._cameras = cameras
        self._destination = numpy.zeros(len(between.largest_speeds))
        self._number_of_the_last_targets = 0

    def run(self, policy: PolicyOfTheRunningArm, trial: TrialToRun) -> OutcomeOfATrial:
        for outcome in self.steps_of(policy, trial):
            last_outcome = outcome
        return last_outcome

    def steps_of(self, policy: PolicyOfTheRunningArm, trial: TrialToRun) -> Iterator[OutcomeOfATrial]:
        """정책이 판단할 때마다(1/30초) 그때까지의 결과를 낸다. 성공하거나 시간이 다 되면 끝난다."""
        environment = self._environment
        environment.start_a_trial_on(trial.number_of_the_place)
        self._put_the_block_where_the_trial_says(trial)
        self._destination = environment.data.ctrl[environment.indices_of_the_actuators].copy()
        self._number_of_the_last_targets = 0
        policy.start_again()
        targets_on_their_way: deque[TargetsToArrive] = deque()
        control_steps_in_the_box = 0
        for control_step in range(CONTROL_STEPS_OF_ONE_TRIAL):
            first_physics_step = control_step * PHYSICS_STEPS_PER_CONTROL_STEP
            new_targets = policy.new_targets(
                self._pictures_at(first_physics_step),
                self._arm_at(first_physics_step),
                self._delay * NANOSECONDS_OF_ONE_PHYSICS_STEP,
            )
            targets_on_their_way.append(TargetsToArrive(first_physics_step + self._delay, new_targets))
            for physics_step in range(first_physics_step, first_physics_step + PHYSICS_STEPS_PER_CONTROL_STEP):
                self._take_the_targets_that_arrived(targets_on_their_way, physics_step)
                if physics_step % PHYSICS_STEPS_OF_ONE_CYCLE == 0:
                    self._move_the_command_toward_the_destination()
                mujoco.mj_step(environment.model, environment.data)
            if environment.judgment_of_the_block().block_is_in_the_box():
                control_steps_in_the_box += 1
            else:
                control_steps_in_the_box = 0
            is_success = control_steps_in_the_box >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
            yield OutcomeOfATrial(is_success=is_success, seconds=seconds_after(control_step + 1))
            if is_success:
                return

    def _put_the_block_where_the_trial_says(self, trial: TrialToRun) -> None:
        environment = self._environment
        block = environment.model.joint(NAME_OF_THE_BLOCK)
        first_position = int(block.qposadr[0])
        first_quaternion = first_position + NUMBER_OF_POSITION_VALUES
        environment.data.qpos[first_position : first_position + 2] = (trial.forward, trial.left)
        environment.data.qpos[first_quaternion : first_quaternion + NUMBER_OF_QUATERNION_VALUES] = (
            numpy.cos(trial.turn / 2),
            0.0,
            0.0,
            numpy.sin(trial.turn / 2),
        )
        mujoco.mj_forward(environment.model, environment.data)

    def _pictures_at(self, physics_step: int) -> PicturesOfAMoment:
        top_picture, wrist_picture = self._cameras.look(self._environment.data)
        return PicturesOfAMoment(physics_step * NANOSECONDS_OF_ONE_PHYSICS_STEP, top_picture, wrist_picture)

    def _arm_at(self, physics_step: int) -> ArmAtAMoment:
        environment = self._environment
        return ArmAtAMoment(
            time_ns=physics_step * NANOSECONDS_OF_ONE_PHYSICS_STEP,
            angles=environment.data.qpos[environment.addresses_of_the_joint_positions].copy(),
            speeds=environment.data.qvel[environment.addresses_of_the_joint_velocities].copy(),
            commanded=environment.data.ctrl[environment.indices_of_the_actuators].copy(),
            # 제어기에 이미 닿은 목표다. 오고 있는 목표는 제어기가 아직 모른다.
            destination=self._destination,
            number_of_the_last_targets=self._number_of_the_last_targets,
        )

    def _take_the_targets_that_arrived(self, on_their_way: deque[TargetsToArrive], physics_step: int) -> None:
        while len(on_their_way) > 0 and on_their_way[0].step_of_the_arrival <= physics_step:
            self._destination = on_their_way.popleft().targets
            self._number_of_the_last_targets += 1

    def _move_the_command_toward_the_destination(self) -> None:
        environment = self._environment
        commanded = environment.data.ctrl[environment.indices_of_the_actuators]
        change = numpy.clip(
            self._destination - commanded, -self._largest_step_in_a_cycle, self._largest_step_in_a_cycle
        )
        environment.data.ctrl[environment.indices_of_the_actuators] = commanded + change


def seconds_after(control_steps: int) -> float:
    return control_steps * PHYSICS_STEPS_PER_CONTROL_STEP * SECONDS_OF_ONE_PHYSICS_STEP
