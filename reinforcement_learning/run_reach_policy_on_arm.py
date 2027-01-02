"""ONNX로 바꾼 팔 뻗기 정책으로 팔을 움직인다. 실제 팔과 시뮬레이션의 팔을 같은 코드로 움직인다.

한 스텝(1/30초)의 순서
  1. 팔에서 관절 각도를 읽는다.
  2. 학습할 때와 같은 함수(make_observation)로 관측을 만든다. 속도는 직전에 읽은 각도와의 차이로, 손끝의 위치는 읽은
     각도로 계산한다.
  3. 정책이 관절 목표를 옮길 양을 계산한다.
  4. 안전 장치(arm_guard.py)가 그 목표를 보내도 되는지 판단한다.
  5. 판단한 목표를 팔에 보내고, 1/30초가 될 때까지 기다린다.

--arm simulation이면 실제 팔의 기록에서 찾은 모터 값을 적용한 시뮬레이션의 팔을, --arm real이면 LeRobot의 SO-101
팔로워를 쓴다. 실제 팔에서는 Enter를 누르면 그 자세에서 멈춘다.
실제 팔의 각도 0은 로봇 모델의 각도 0과 다르다. 그래서 실제 팔에는 카메라 이미지로 추정한 영점(--scene)이 꼭 있어야
한다.

실행: python run_reach_policy_on_arm.py --policy <policy.onnx> --motors <모터 값의 json> --arm simulation
      python run_reach_policy_on_arm.py --policy <policy.onnx> --motors <모터 값의 json> --arm real
      --scene <scene_of_the_pictures.json> --port <포트> --id <팔의 이름>
      [--target-count 6] [--record <기록 파일.npz>]
"""

import argparse
import select
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy
from arm_guard import ArmGuard, Judgment
from arm_shape import MAX_CHECKED_GAP_M, ArmShape
from follower_of_the_so101 import Follower, SimulatedFollower, UnitsOfTheFollower
from guard_limits import GAP_UNCHANGED, STOP_REQUESTED_BY_PERSON, GuardLimits
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from motors_of_the_so101 import load_the_motors
from policies_in_onnx import OnnxPolicy
from scene_in_the_pictures import load_the_scene
from so101_reach_environment import (
    CONTROL_STEPS_PER_TARGET,
    DEFAULT_TASK,
    MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    REACHING_JOINT_COUNT,
    SUCCESS_THRESHOLD_M,
    ObservationParts,
    make_observation,
)
from so101_reach_policy import targets_of_the_evaluation
from so101_table_environment import (
    CONTROL_STEPS_PER_SECOND,
    HIGHEST_ACTION,
    LOWEST_ACTION,
    NUMBER_OF_JOINTS,
    START_POSE_OF_THE_ARM_IN_RADIANS,
)
from so101_table_scene import NUMBER_OF_POSITION_VALUES

CONTROL_STEP_S = 1.0 / CONTROL_STEPS_PER_SECOND
START_POSE_MOVE_DURATION_S = 4.0
CENTIMETERS_PER_METER = 100.0
SIMULATED_ARM = "simulation"
REAL_ARM = "real"


class Clock(Protocol):
    """시간을 읽고 기다리는 기능. 실제 팔에서는 진짜 시계를, 시뮬레이션에서는 스텝을 세는 시계를 쓴다."""

    def read_time_s(self) -> float:
        """지금의 시각(초)."""

    def wait_until(self, moment: float) -> None:
        """그 시각까지 기다린다."""


class WallClock:
    """진짜 시계. 컴퓨터의 시각이 바뀌어도 영향을 받지 않는 monotonic을 쓴다."""

    def read_time_s(self) -> float:
        return time.monotonic()

    def wait_until(self, moment: float) -> None:
        remaining_time_s = moment - time.monotonic()
        if remaining_time_s > 0.0:
            time.sleep(remaining_time_s)


class SimulationClock:
    """기다리면 곧바로 그 시각이 되는 시계. 시뮬레이션을 실제 시간보다 빨리 실행한다."""

    def __init__(self) -> None:
        self.moment = 0.0

    def read_time_s(self) -> float:
        return self.moment

    def wait_until(self, moment: float) -> None:
        self.moment = max(self.moment, moment)


@dataclass(frozen=True)
class RunStep:
    """한 스텝의 기록. 각도의 단위는 rad다."""

    elapsed_s: float
    angles: numpy.ndarray
    judgment: Judgment
    gripper_position: numpy.ndarray


def never_request_stop() -> bool:
    return False


def has_person_pressed_enter() -> bool:
    """Enter를 눌렀는지 확인한다. 기다리지 않고 바로 돌려준다."""
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    return bool(ready)


class ReachPolicyRunner:
    """정책 하나로 팔 하나를 움직인다."""

    def __init__(
        self,
        policy: OnnxPolicy,
        follower: Follower,
        guard: ArmGuard,
        clock: Clock,
        is_stop_requested: Callable[[], bool] = never_request_stop,
        units: UnitsOfTheFollower | None = None,
    ) -> None:
        self.policy = policy
        self.follower = follower
        self.guard = guard
        self.clock = clock
        self.is_stop_requested = is_stop_requested
        if units is None:
            units = UnitsOfTheFollower(guard.shape.model)
        self.units = units
        self.start_from_current_pose()

    def start_from_current_pose(self) -> None:
        angles = self.read_joint_positions()
        if not numpy.all(numpy.isfinite(angles)):
            message = "팔에서 각도를 읽지 못해 시작하지 않습니다."
            raise ConnectionError(message)
        self.guard.start_from(angles)
        self.angles_before = self.guard.angles
        self.read_time_s = self.clock.read_time_s()

    def read_joint_positions(self) -> numpy.ndarray:
        """팔에서 각도를 읽는다. 통신이 안 되면 LeRobot이 ConnectionError를 낸다. 그때는 NaN(값이 없음)을 돌려준다."""
        try:
            return self.units.convert_to_radians(self.follower.get_observation())
        except ConnectionError:
            return numpy.full(NUMBER_OF_JOINTS, numpy.nan)

    def move_to(self, pose: Sequence[float], duration_s: float) -> None:
        """관절 6개를 그 자세까지 일정한 속도로 옮긴다. 정책은 쓰지 않는다."""
        start_positions = self.guard.targets
        step_count = max(1, round(duration_s * CONTROL_STEPS_PER_SECOND))
        for step in range(1, step_count + 1):
            self.read_arm()
            self.send_guarded_targets(start_positions + (numpy.asarray(pose) - start_positions) * step / step_count)

    def step_toward(self, target_position: numpy.ndarray, remaining_time_fraction: float) -> RunStep:
        self.read_arm()
        observation = self.make_observation(target_position, remaining_time_fraction)
        action = self.policy.action_without_noise(observation).astype(numpy.float64)
        change = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION) * MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD
        requested_targets = self.guard.targets.copy()
        requested_targets[:REACHING_JOINT_COUNT] += change
        judgment = self.send_guarded_targets(requested_targets)
        gripper_position = self.guard.shape.compute_gripper_position(self.guard.angles)
        return RunStep(self.read_time_s, self.guard.angles, judgment, gripper_position)

    def read_arm(self) -> None:
        self.angles_before = self.guard.angles
        moment_before = self.read_time_s
        angles = self.read_joint_positions()
        self.read_time_s = self.clock.read_time_s()
        self.step_before_duration_s = self.read_time_s - moment_before
        self.guard.check(angles, self.step_before_duration_s)

    def make_observation(self, target_position: numpy.ndarray, remaining_time_fraction: float) -> numpy.ndarray:
        angles = self.guard.angles
        speeds = numpy.zeros_like(angles)
        if self.step_before_duration_s > 0.0:
            speeds = (angles - self.angles_before) / self.step_before_duration_s
        parts = ObservationParts(
            angles=angles[:REACHING_JOINT_COUNT],
            speeds=speeds[:REACHING_JOINT_COUNT],
            joint_targets=self.guard.targets[:REACHING_JOINT_COUNT],
            target_position=target_position,
            gripper_position=self.guard.shape.compute_gripper_position(angles),
            remaining_time_fraction=remaining_time_fraction,
        )
        return make_observation(parts, DEFAULT_TASK)

    def send_guarded_targets(self, requested_targets: numpy.ndarray) -> Judgment:
        """안전 장치의 판단을 받아 목표를 보내고, 이 스텝의 1/30초가 끝날 때까지 기다린다."""
        if self.is_stop_requested():
            self.guard.stop(STOP_REQUESTED_BY_PERSON)
        judgment = self.guard.judge(requested_targets)
        self.follower.send_action(self.units.convert_to_follower_values(judgment.targets))
        self.clock.wait_until(self.read_time_s + CONTROL_STEP_S)
        return judgment


def move_to_target(runner: ReachPolicyRunner, target_position: numpy.ndarray) -> list[RunStep]:
    """목표 하나에 4초를 준다. 안전 장치가 멈추면 거기서 끝낸다."""
    steps = []
    for target_number in range(CONTROL_STEPS_PER_TARGET):
        steps.append(runner.step_toward(target_position, 1.0 - target_number / CONTROL_STEPS_PER_TARGET))
        if steps[-1].judgment.is_stopped:
            break
    return steps


def connect_real_follower(port: str, arm_name: str) -> Follower:
    """LeRobot의 SO-101 팔로워에 연결한다. 영점을 다시 잡지 않고, 저장해 둔 값과 다르면 LeRobot이 알려 준다."""
    # LeRobot은 실제 팔을 쓸 때만 필요하다. 그래서 여기서 불러온다.
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    follower = SOFollower(SOFollowerRobotConfig(port=port, id=arm_name))
    follower.connect(calibrate=False)
    return follower


def make_requested_runner(arguments: argparse.Namespace) -> ReachPolicyRunner:
    policy = OnnxPolicy(arguments.policy)
    motors = load_the_motors(arguments.motors)
    shape = ArmShape(MAX_CHECKED_GAP_M, motors.stiffness)
    guard = ArmGuard(GuardLimits(), shape)
    if arguments.arm == REAL_ARM:
        if arguments.scene is None:
            message = (
                "실제 팔에는 카메라 이미지로 추정한 영점이 있어야 합니다(--scene)."
                " 없으면 손끝이 목표에서 몇 cm 벗어납니다."
            )
            raise ValueError(message)
        units = UnitsOfTheFollower(shape.model, load_the_scene(arguments.scene).zeros, LIMITS_OF_THE_REAL_JAW)
        follower = connect_real_follower(arguments.port, arguments.id)
        return ReachPolicyRunner(policy, follower, guard, WallClock(), has_person_pressed_enter, units)
    return ReachPolicyRunner(policy, SimulatedFollower(motors), guard, SimulationClock())


def print_target_result(target_number: int, target: numpy.ndarray, steps: list[RunStep]) -> None:
    distance = float(numpy.linalg.norm(steps[-1].gripper_position - target))
    verdict_text = "닿음"
    if distance > SUCCESS_THRESHOLD_M:
        verdict_text = "닿지 못함"
    if steps[-1].judgment.is_stopped:
        verdict_text = f"멈춤({steps[-1].judgment.reason})"
    was_corrected = sum(step.judgment.reason != GAP_UNCHANGED for step in steps)
    print(
        f"  목표 {target_number}: 마지막에 {distance * CENTIMETERS_PER_METER:.2f}cm 남음, {verdict_text} | "
        f"안전 장치가 개입한 스텝 {was_corrected} / {len(steps)}",
        flush=True,
    )


def save_run(steps: list[RunStep], targets: list[numpy.ndarray], path: Path) -> None:
    """스텝마다의 시각, 읽은 각도, 보낸 목표, 판단, 손끝의 위치, 가고 있던 목표를 파일 하나에 저장한다."""
    numpy.savez_compressed(
        path,
        seconds=numpy.array([step.elapsed_s for step in steps]),
        angles=numpy.array([step.angles for step in steps]),
        targets_of_the_joints=numpy.array([step.judgment.targets for step in steps]),
        reasons=numpy.array([step.judgment.reason for step in steps]),
        positions_of_the_gripper=numpy.array([step.gripper_position for step in steps]),
        positions_of_the_target=numpy.array(targets),
    )
    print(f"[기록] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX로 바꾼 팔 뻗기 정책으로 팔을 움직인다.")
    parser.add_argument("--policy", type=Path, required=True, help="정책의 ONNX 파일")
    parser.add_argument("--arm", choices=[SIMULATED_ARM, REAL_ARM], default=SIMULATED_ARM)
    parser.add_argument("--motors", type=Path, required=True, help="실제 팔의 기록에서 찾은 모터 값의 json")
    parser.add_argument("--scene", type=Path, default=None, help="영점이 적힌 scene_of_the_pictures.json")
    parser.add_argument("--port", default="", help="실제 팔이 연결된 포트")
    parser.add_argument("--id", default="", help="LeRobot에 저장해 둔 팔의 이름(영점의 파일 이름)")
    parser.add_argument("--target-count", type=int, default=2 * NUMBER_OF_TARGETS_IN_ONE_EPISODE)
    parser.add_argument("--record", type=Path, default=None, help="스텝마다의 기록을 저장할 파일(.npz)")
    arguments = parser.parse_args()

    runner = make_requested_runner(arguments)
    print("[시작 자세] 4초 동안 시작 자세로 옮깁니다.")
    runner.move_to(START_POSE_OF_THE_ARM_IN_RADIANS, START_POSE_MOVE_DURATION_S)
    episodes = -(-arguments.target_count // NUMBER_OF_TARGETS_IN_ONE_EPISODE)
    targets = targets_of_the_evaluation(episodes).reshape(-1, NUMBER_OF_POSITION_VALUES)[: arguments.target_count]
    all_steps = []
    step_targets = []
    for target_number, target in enumerate(targets, start=1):
        steps = move_to_target(runner, target)
        print_target_result(target_number, target, steps)
        all_steps.extend(steps)
        step_targets.extend([target] * len(steps))
        if steps[-1].judgment.is_stopped:
            break
    if arguments.record is not None:
        save_run(all_steps, step_targets, arguments.record)


if __name__ == "__main__":
    main()
