"""안전 장치의 시험에 쓰는 시도: 시도마다 다른 팔, 목표 셋, 고장 하나.

시도 하나의 차례: 목표 하나에 4초를 주고, 새 목표를 준 지 0.5초 뒤에 고장을 넣는다. 고장은 그 목표로 갈 때 가장 많이
움직일 관절에 넣는다. 손목 돌림은 빼고 고른다. 손끝의 자리를 거의 바꾸지 않아, 막혀도 정책이 고집하지 않는 관절이다.
그 목표의 시간이 끝나면 목표를 하나 더 준다. 안전 장치가 멈추면 1초를 더 돌려 멈춘 뒤의 힘을 본다.

팔은 기록에서 찾은 모터의 값을 1/1.5배에서 1.5배 사이로 바꾼 것이고, 같은 번호의 시도는 언제나 같은 팔이다.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
from faults_of_the_arm import NO_FAULT, Fault, FollowerWithAFault
from follower_of_the_so101 import FollowerInTheSimulation
from guard_of_the_arm import GuardOfTheArm
from limits_of_the_guard import LimitsOfTheGuard
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues
from policies_in_onnx import PolicyInOnnx
from run_the_reach_policy_on_the_arm import (
    ClockOfTheSimulation,
    RunnerOfTheReachPolicy,
    StepOfTheRun,
    reach_one_target,
)
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm
from so101_reach_environment import CONTROL_STEPS_FOR_ONE_TARGET, LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
from so101_reach_policy import targets_of_the_evaluation
from so101_table_environment import CONTROL_STEPS_PER_SECOND

SPREAD_OF_THE_ARMS = 1.5
LONGEST_DELAY_OF_THE_ARMS = 8
SEED_OF_THE_ARMS = 20261229
STEPS_BEFORE_THE_FAULT = CONTROL_STEPS_FOR_ONE_TARGET + CONTROL_STEPS_PER_SECOND // 2
STEPS_UNTIL_THE_END = 10**9
JOINTS_THAT_MOVE_THE_FINGERTIP = 4
NUMBER_OF_THE_TARGET_WITH_THE_FAULT = 1
MILLIMETERS_PER_METER = 1000.0
# 안전 장치가 없는 것과 같게 하는 한계. 한 스텝에 0.05rad와 관절의 범위만 남는다(학습할 때와 같다). 각도를 읽지 못한
# 스텝에는 앞의 목표를 그대로 두지만, 그런 스텝이 이어져도 멈추지 않는다.
NO_LIMITS = LimitsOfTheGuard(
    largest_change_of_an_angle=numpy.inf,
    largest_distance_without_progress=numpy.inf,
    smallest_gap=-numpy.inf,
    steps_to_look_ahead=0,
    longest_step=numpy.inf,
    steps_in_a_row_before_a_stop=STEPS_UNTIL_THE_END,
)


@dataclass(frozen=True)
class RunOfATrial:
    """시도 하나를 돌린 것. steps에는 정책이 읽은 각도가, follower에는 고장과 상관없이 팔의 진짜 각도가 있다."""

    follower: FollowerWithAFault
    steps: list[StepOfTheRun]

    def is_stopped(self) -> bool:
        return self.steps[-1].judgment.is_stopped

    def seconds_until_the_stop(self) -> float | None:
        """고장이 시작된 때부터 안전 장치가 멈출 때까지. 멈추지 않았으면 None이다."""
        for number, step in enumerate(self.steps):
            if step.judgment.is_stopped:
                return (number - STEPS_BEFORE_THE_FAULT) / CONTROL_STEPS_PER_SECOND
        return None


class TrialsOfTheGuard:
    """정책 하나로 시도를 돌린다. 팔의 모양을 셈하는 것(ShapeOfTheArm)은 모든 시도가 함께 쓴다."""

    def __init__(self, file_of_the_policy: Path, motors_of_the_records: MotorValues, number_of_trials: int) -> None:
        self.policy = PolicyInOnnx(file_of_the_policy)
        self.shape = ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, motors_of_the_records.stiffness)
        self.targets = targets_of_the_evaluation(number_of_trials)
        varied = MotorsOfTheTraining(motors_of_the_records, SPREAD_OF_THE_ARMS, LONGEST_DELAY_OF_THE_ARMS)
        random_numbers = numpy.random.default_rng(SEED_OF_THE_ARMS)
        self.arms = [varied.random_motors(random_numbers) for _ in range(number_of_trials)]

    def run(self, trial: int, fault: Fault, targets: numpy.ndarray, *, has_the_guard: bool) -> RunOfATrial:
        limits = NO_LIMITS
        if has_the_guard:
            limits = LimitsOfTheGuard()
        clock = ClockOfTheSimulation()
        follower = FollowerWithAFault(FollowerInTheSimulation(self.arms[trial]), clock, fault)
        runner = RunnerOfTheReachPolicy(self.policy, follower, GuardOfTheArm(limits, self.shape), clock)
        steps = []
        for target in targets:
            steps.extend(reach_one_target(runner, target))
            if steps[-1].judgment.is_stopped:
                for _ in range(CONTROL_STEPS_PER_SECOND):
                    steps.append(runner.one_step_toward(target, 0.0))
                break
        return RunOfATrial(follower, steps)

    def joint_that_will_move_most(self, trial: int) -> int:
        """고장이 없을 때, 고장을 넣을 때부터 그 목표의 끝까지 가장 많이 움직이는 관절."""
        steps = self.run(trial, no_fault(), self.targets[trial], has_the_guard=False).steps
        start = steps[STEPS_BEFORE_THE_FAULT].angles
        end = steps[2 * CONTROL_STEPS_FOR_ONE_TARGET - 1].angles
        return int(numpy.argmax(numpy.abs(end - start)[:JOINTS_THAT_MOVE_THE_FINGERTIP]))

    def is_reached(self, done: RunOfATrial, number_of_the_target: int, target: numpy.ndarray) -> bool:
        """그 목표의 시간이 끝났을 때 진짜 손끝이 1.5cm 안에 있었는가. 그 전에 멈췄으면 거짓이다."""
        last_step = (number_of_the_target + 1) * CONTROL_STEPS_FOR_ONE_TARGET - 1
        if last_step >= len(done.steps) or done.steps[last_step].judgment.is_stopped:
            return False
        position = self.shape.position_of_the_gripper(done.follower.real_angles[last_step])
        return float(numpy.linalg.norm(position - target)) <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS

    def smallest_gap_of(self, done: RunOfATrial, first_step: int, last_step: int) -> float:
        """그 스텝들 동안 팔이 책상이나 제 몸에 가장 가까웠던 거리(mm). 0 이하면 닿은 것이다."""
        some_angles = done.follower.real_angles[first_step:last_step]
        return min(self.shape.smallest_gap_at(angles) for angles in some_angles) * MILLIMETERS_PER_METER


def no_fault() -> Fault:
    return Fault(NO_FAULT, 0, STEPS_UNTIL_THE_END, 0)
