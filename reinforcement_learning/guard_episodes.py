"""안전 장치를 평가할 때 쓰는 에피소드: 에피소드마다 다른 팔, 목표 3개, 고장 하나.

에피소드 하나의 순서: 목표 하나에 4초를 주고, 새 목표를 준 지 0.5초 뒤에 고장을 일으킨다. 고장은 그 목표로 갈 때 가장
많이 움직일 관절에 일으킨다. 손목을 회전시키는 관절은 뺀다. 이 관절은 손끝의 위치를 거의 바꾸지 않아서, 막혀도 정책이
계속 밀지 않는다. 그 목표의 시간이 끝나면 목표를 하나 더 준다. 안전 장치가 멈추면 1초를 더 실행해서 멈춘 뒤의 힘을
측정한다.

팔은 기록에서 찾은 모터의 값을 1/1.5배에서 1.5배 사이로 바꾼 것이고, 같은 번호의 에피소드는 항상 같은 팔이다.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
from arm_faults import NO_FAULT, Fault, FaultyFollower
from arm_guard import ArmGuard
from arm_shape import MAX_CHECKED_GAP_M, ArmShape
from follower_of_the_so101 import SimulatedFollower
from guard_limits import GuardLimits
from motors_of_the_so101 import MotorValues, TrainingMotors
from policies_in_onnx import OnnxPolicy
from run_reach_policy_on_arm import (
    ReachPolicyRunner,
    RunStep,
    SimulationClock,
    move_to_target,
)
from so101_reach_environment import CONTROL_STEPS_PER_TARGET, SUCCESS_THRESHOLD_M
from so101_reach_policy import targets_of_the_evaluation
from so101_table_environment import CONTROL_STEPS_PER_SECOND

ARM_SPREAD = 1.5
MAX_ARM_DELAY_PHYSICS_STEPS = 8
ARM_SEED = 20261229
STEPS_BEFORE_FAULT = CONTROL_STEPS_PER_TARGET + CONTROL_STEPS_PER_SECOND // 2
MAX_EPISODE_STEP_COUNT = 10**9
FINGERTIP_JOINTS = 4
FAULT_TARGET_INDEX = 1
MILLIMETERS_PER_METER = 1000.0
# 안전 장치가 없는 것과 같게 만드는 한계값. 한 스텝에 0.05rad라는 제한과 관절의 범위만 남는다(학습할 때와 같다).
# 각도를 읽지 못한 스텝에는 직전 목표를 그대로 두지만, 그런 스텝이 계속되어도 멈추지 않는다.
NO_LIMITS = GuardLimits(
    max_position_change_rad=numpy.inf,
    max_stalled_distance_rad=numpy.inf,
    min_gap_m=-numpy.inf,
    look_ahead_steps=0,
    max_step_duration_s=numpy.inf,
    stop_step_count=MAX_EPISODE_STEP_COUNT,
)


@dataclass(frozen=True)
class EpisodeRun:
    """에피소드 하나를 실행한 기록. steps에는 정책이 읽은 각도가, follower에는 고장과 상관없이 팔의 실제 각도가
    있다."""

    follower: FaultyFollower
    steps: list[RunStep]

    def is_stopped(self) -> bool:
        return self.steps[-1].judgment.is_stopped

    def compute_time_to_stop_s(self) -> float | None:
        """고장이 시작된 시점부터 안전 장치가 멈출 때까지의 시간. 멈추지 않았으면 None이다."""
        for step_index, step in enumerate(self.steps):
            if step.judgment.is_stopped:
                return (step_index - STEPS_BEFORE_FAULT) / CONTROL_STEPS_PER_SECOND
        return None


class GuardEpisodeRunner:
    """정책 하나로 에피소드를 실행한다. 팔의 모양을 계산하는 것(ArmShape)은 모든 에피소드가 함께 쓴다."""

    def __init__(self, policy_file: Path, record_motors: MotorValues, episode_count: int) -> None:
        self.policy = OnnxPolicy(policy_file)
        self.shape = ArmShape(MAX_CHECKED_GAP_M, record_motors.stiffness)
        self.targets = targets_of_the_evaluation(episode_count)
        randomized = TrainingMotors(record_motors, ARM_SPREAD, MAX_ARM_DELAY_PHYSICS_STEPS)
        random_generator = numpy.random.default_rng(ARM_SEED)
        self.arms = [randomized.sample_motors(random_generator) for _ in range(episode_count)]

    def run(self, episode: int, fault: Fault, targets: numpy.ndarray, *, has_guard: bool) -> EpisodeRun:
        limits = NO_LIMITS
        if has_guard:
            limits = GuardLimits()
        clock = SimulationClock()
        follower = FaultyFollower(SimulatedFollower(self.arms[episode]), clock, fault)
        runner = ReachPolicyRunner(self.policy, follower, ArmGuard(limits, self.shape), clock)
        steps = []
        for target in targets:
            steps.extend(move_to_target(runner, target))
            if steps[-1].judgment.is_stopped:
                for _ in range(CONTROL_STEPS_PER_SECOND):
                    steps.append(runner.step_toward(target, 0.0))
                break
        return EpisodeRun(follower, steps)

    def find_most_moving_joint(self, episode: int) -> int:
        """고장이 없을 때, 고장을 일으킬 시점부터 그 목표가 끝날 때까지 가장 많이 움직이는 관절."""
        steps = self.run(episode, make_no_fault(), self.targets[episode], has_guard=False).steps
        start = steps[STEPS_BEFORE_FAULT].angles
        end = steps[2 * CONTROL_STEPS_PER_TARGET - 1].angles
        return int(numpy.argmax(numpy.abs(end - start)[:FINGERTIP_JOINTS]))

    def is_reached(self, done: EpisodeRun, target_index: int, target: numpy.ndarray) -> bool:
        """그 목표의 시간이 끝났을 때 실제 손끝이 1.5cm 안에 있었는지. 그 전에 멈췄으면 거짓이다."""
        last_step = (target_index + 1) * CONTROL_STEPS_PER_TARGET - 1
        if last_step >= len(done.steps) or done.steps[last_step].judgment.is_stopped:
            return False
        position = self.shape.compute_gripper_position(done.follower.real_angles[last_step])
        return float(numpy.linalg.norm(position - target)) <= SUCCESS_THRESHOLD_M

    def compute_min_gap(self, done: EpisodeRun, first_step: int, last_step: int) -> float:
        """그 스텝들 동안 팔이 책상이나 자기 몸에 가장 가까웠던 거리(mm). 0 이하이면 닿은 것이다."""
        some_angles = done.follower.real_angles[first_step:last_step]
        return min(self.shape.compute_min_gap(angles) for angles in some_angles) * MILLIMETERS_PER_METER


def make_no_fault() -> Fault:
    return Fault(NO_FAULT, 0, MAX_EPISODE_STEP_COUNT, 0)
