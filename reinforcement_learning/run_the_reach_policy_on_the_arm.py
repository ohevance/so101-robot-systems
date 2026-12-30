"""ONNX로 바꾼 팔 뻗기 정책으로 팔을 움직인다. 실제 팔과 시뮬레이션의 팔이 같은 코드로 돈다.

한 스텝(1/30초)의 차례
  1. 팔에서 관절 각도를 읽는다.
  2. 학습할 때와 같은 함수(observation_from)로 관측을 만든다. 속도는 앞에 읽은 각도와의 차이로, 손끝의 자리는 읽은
     각도로 셈한다.
  3. 정책이 관절 목표를 옮길 양을 낸다.
  4. 안전 장치(guard_of_the_arm.py)가 그 목표를 보내도 되는지 판단한다.
  5. 판단한 목표를 팔에 보내고, 1/30초가 될 때까지 기다린다.

--arm simulation이면 실제 팔의 기록에서 찾은 모터를 단 시뮬레이션의 팔을, --arm real이면 LeRobot의 SO-101 팔로워를 쓴다.
실제 팔에서는 Enter를 누르면 그 자리에 멈춘다.
실제 팔의 각도 0은 로봇 파일의 각도 0과 다르다. 그래서 실제 팔에는 사진에서 찾은 영점(--scene)이 꼭 있어야 한다.

실행: python run_the_reach_policy_on_the_arm.py --policy <policy.onnx> --motors <모터 값의 json> --arm simulation
      python run_the_reach_policy_on_the_arm.py --policy <policy.onnx> --motors <모터 값의 json> --arm real
      --scene <scene_of_the_pictures.json> --port <포트> --id <팔의 이름>
      [--number-of-targets 6] [--record <기록 파일.npz>]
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
from follower_of_the_so101 import Follower, FollowerInTheSimulation, UnitsOfTheFollower
from guard_of_the_arm import GuardOfTheArm, Judgment
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from limits_of_the_guard import ASKED_BY_THE_PERSON, GOES_AS_ASKED, LimitsOfTheGuard
from motors_of_the_so101 import load_the_motors
from policies_in_onnx import PolicyInOnnx
from scene_in_the_pictures import load_the_scene
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm
from so101_reach_environment import (
    CONTROL_STEPS_FOR_ONE_TARGET,
    DEFAULT_TASK,
    LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    NUMBER_OF_REACHING_JOINTS,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    PartsOfAnObservation,
    observation_from,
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

SECONDS_OF_ONE_STEP = 1.0 / CONTROL_STEPS_PER_SECOND
SECONDS_TO_GO_TO_THE_START_POSE = 4.0
CENTIMETERS_PER_METER = 100.0
ARM_IN_THE_SIMULATION = "simulation"
REAL_ARM = "real"


class Clock(Protocol):
    """시간을 읽고 기다리는 것. 실제 팔에서는 진짜 시계를, 시뮬레이션에서는 스텝을 세는 시계를 쓴다."""

    def now(self) -> float:
        """지금의 시각(초)."""

    def wait_until(self, moment: float) -> None:
        """그 시각까지 기다린다."""


class ClockOnTheWall:
    """진짜 시계. 시각을 맞추는 일에 흔들리지 않는 monotonic을 쓴다."""

    def now(self) -> float:
        return time.monotonic()

    def wait_until(self, moment: float) -> None:
        seconds_left = moment - time.monotonic()
        if seconds_left > 0.0:
            time.sleep(seconds_left)


class ClockOfTheSimulation:
    """기다리면 곧바로 그 시각이 되는 시계. 시뮬레이션을 실제 시간보다 빨리 돌린다."""

    def __init__(self) -> None:
        self.moment = 0.0

    def now(self) -> float:
        return self.moment

    def wait_until(self, moment: float) -> None:
        self.moment = max(self.moment, moment)


@dataclass(frozen=True)
class StepOfTheRun:
    """한 스텝의 기록. 각도의 단위는 rad다."""

    seconds: float
    angles: numpy.ndarray
    judgment: Judgment
    position_of_the_gripper: numpy.ndarray


def nobody_wants_to_stop() -> bool:
    return False


def the_person_pressed_enter() -> bool:
    """Enter를 눌렀는가. 기다리지 않고 바로 돌아온다."""
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    return bool(ready)


class RunnerOfTheReachPolicy:
    """정책 하나로 팔 하나를 움직인다."""

    def __init__(
        self,
        policy: PolicyInOnnx,
        follower: Follower,
        guard: GuardOfTheArm,
        clock: Clock,
        person_wants_to_stop: Callable[[], bool] = nobody_wants_to_stop,
        units: UnitsOfTheFollower | None = None,
    ) -> None:
        self.policy = policy
        self.follower = follower
        self.guard = guard
        self.clock = clock
        self.person_wants_to_stop = person_wants_to_stop
        if units is None:
            units = UnitsOfTheFollower(guard.shape.model)
        self.units = units
        self.start_from_here()

    def start_from_here(self) -> None:
        angles = self.angles_of_the_follower()
        if not numpy.all(numpy.isfinite(angles)):
            message = "팔에서 각도를 읽지 못해 시작하지 않습니다."
            raise ConnectionError(message)
        self.guard.start_from(angles)
        self.angles_before = self.guard.angles
        self.moment_of_the_reading = self.clock.now()

    def angles_of_the_follower(self) -> numpy.ndarray:
        """팔에서 각도를 읽는다. 통신이 안 되면 LeRobot이 ConnectionError를 낸다. 그때는 NaN(값이 없음)을 돌려준다."""
        try:
            return self.units.radians_from(self.follower.get_observation())
        except ConnectionError:
            return numpy.full(NUMBER_OF_JOINTS, numpy.nan)

    def go_to(self, pose: Sequence[float], seconds: float) -> None:
        """관절 여섯을 그 자세까지 고르게 옮긴다. 정책은 쓰지 않는다."""
        start = self.guard.targets
        number_of_steps = max(1, round(seconds * CONTROL_STEPS_PER_SECOND))
        for step in range(1, number_of_steps + 1):
            self.read_the_arm()
            self.send_after_the_guard(start + (numpy.asarray(pose) - start) * step / number_of_steps)

    def one_step_toward(self, position_of_the_target: numpy.ndarray, share_of_the_time_left: float) -> StepOfTheRun:
        self.read_the_arm()
        observation = self.observation(position_of_the_target, share_of_the_time_left)
        action = self.policy.action_without_noise(observation).astype(numpy.float64)
        change = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION) * LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP
        wanted_targets = self.guard.targets.copy()
        wanted_targets[:NUMBER_OF_REACHING_JOINTS] += change
        judgment = self.send_after_the_guard(wanted_targets)
        position_of_the_gripper = self.guard.shape.position_of_the_gripper(self.guard.angles)
        return StepOfTheRun(self.moment_of_the_reading, self.guard.angles, judgment, position_of_the_gripper)

    def read_the_arm(self) -> None:
        self.angles_before = self.guard.angles
        moment_before = self.moment_of_the_reading
        angles = self.angles_of_the_follower()
        self.moment_of_the_reading = self.clock.now()
        self.seconds_of_the_step_before = self.moment_of_the_reading - moment_before
        self.guard.look_at(angles, self.seconds_of_the_step_before)

    def observation(self, position_of_the_target: numpy.ndarray, share_of_the_time_left: float) -> numpy.ndarray:
        angles = self.guard.angles
        speeds = numpy.zeros_like(angles)
        if self.seconds_of_the_step_before > 0.0:
            speeds = (angles - self.angles_before) / self.seconds_of_the_step_before
        parts = PartsOfAnObservation(
            angles=angles[:NUMBER_OF_REACHING_JOINTS],
            speeds=speeds[:NUMBER_OF_REACHING_JOINTS],
            targets_of_the_joints=self.guard.targets[:NUMBER_OF_REACHING_JOINTS],
            position_of_the_target=position_of_the_target,
            position_of_the_gripper=self.guard.shape.position_of_the_gripper(angles),
            share_of_the_time_left=share_of_the_time_left,
        )
        return observation_from(parts, DEFAULT_TASK)

    def send_after_the_guard(self, wanted_targets: numpy.ndarray) -> Judgment:
        """안전 장치의 판단을 받아 보내고, 이 스텝의 1/30초가 끝날 때까지 기다린다."""
        if self.person_wants_to_stop():
            self.guard.stop(ASKED_BY_THE_PERSON)
        judgment = self.guard.judge(wanted_targets)
        self.follower.send_action(self.units.values_from(judgment.targets))
        self.clock.wait_until(self.moment_of_the_reading + SECONDS_OF_ONE_STEP)
        return judgment


def reach_one_target(runner: RunnerOfTheReachPolicy, position_of_the_target: numpy.ndarray) -> list[StepOfTheRun]:
    """목표 하나에 4초를 준다. 안전 장치가 멈추면 거기서 끝낸다."""
    steps = []
    for number in range(CONTROL_STEPS_FOR_ONE_TARGET):
        steps.append(runner.one_step_toward(position_of_the_target, 1.0 - number / CONTROL_STEPS_FOR_ONE_TARGET))
        if steps[-1].judgment.is_stopped:
            break
    return steps


def real_follower(port: str, name_of_the_arm: str) -> Follower:
    """LeRobot의 SO-101 팔로워를 연다. 영점을 다시 잡지 않고, 저장해 둔 값과 다르면 LeRobot이 알려 준다."""
    # LeRobot은 실제 팔을 쓸 때만 있으면 된다. 그래서 여기서 불러온다.
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    follower = SOFollower(SOFollowerRobotConfig(port=port, id=name_of_the_arm))
    follower.connect(calibrate=False)
    return follower


def runner_asked_by(arguments: argparse.Namespace) -> RunnerOfTheReachPolicy:
    policy = PolicyInOnnx(arguments.policy)
    motors = load_the_motors(arguments.motors)
    shape = ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, motors.stiffness)
    guard = GuardOfTheArm(LimitsOfTheGuard(), shape)
    if arguments.arm == REAL_ARM:
        if arguments.scene is None:
            message = "실제 팔에는 사진에서 찾은 영점이 있어야 합니다(--scene). 없으면 손끝이 몇 cm 어긋납니다."
            raise ValueError(message)
        units = UnitsOfTheFollower(shape.model, load_the_scene(arguments.scene).zeros, LIMITS_OF_THE_REAL_JAW)
        follower = real_follower(arguments.port, arguments.id)
        return RunnerOfTheReachPolicy(policy, follower, guard, ClockOnTheWall(), the_person_pressed_enter, units)
    return RunnerOfTheReachPolicy(policy, FollowerInTheSimulation(motors), guard, ClockOfTheSimulation())


def say_the_target(number: int, target: numpy.ndarray, steps: list[StepOfTheRun]) -> None:
    distance = float(numpy.linalg.norm(steps[-1].position_of_the_gripper - target))
    word = "닿음"
    if distance > LARGEST_ERROR_OF_A_SUCCESS_IN_METERS:
        word = "못 닿음"
    if steps[-1].judgment.is_stopped:
        word = f"멈춤({steps[-1].judgment.reason})"
    stepped_in = sum(step.judgment.reason != GOES_AS_ASKED for step in steps)
    print(
        f"  목표 {number}: 끝에 {distance * CENTIMETERS_PER_METER:.2f}cm 남음, {word} | "
        f"안전 장치가 끼어든 스텝 {stepped_in} / {len(steps)}",
        flush=True,
    )


def save_the_run(steps: list[StepOfTheRun], targets: list[numpy.ndarray], path: Path) -> None:
    """스텝마다의 시각, 읽은 각도, 보낸 목표, 판단, 손끝의 자리, 향하던 목표를 파일 하나에 적는다."""
    numpy.savez_compressed(
        path,
        seconds=numpy.array([step.seconds for step in steps]),
        angles=numpy.array([step.angles for step in steps]),
        targets_of_the_joints=numpy.array([step.judgment.targets for step in steps]),
        reasons=numpy.array([step.judgment.reason for step in steps]),
        positions_of_the_gripper=numpy.array([step.position_of_the_gripper for step in steps]),
        positions_of_the_target=numpy.array(targets),
    )
    print(f"[기록] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX로 바꾼 팔 뻗기 정책으로 팔을 움직인다.")
    parser.add_argument("--policy", type=Path, required=True, help="정책의 ONNX 파일")
    parser.add_argument("--arm", choices=[ARM_IN_THE_SIMULATION, REAL_ARM], default=ARM_IN_THE_SIMULATION)
    parser.add_argument("--motors", type=Path, required=True, help="실제 팔의 기록에서 찾은 모터 값의 json")
    parser.add_argument("--scene", type=Path, default=None, help="영점이 적힌 scene_of_the_pictures.json")
    parser.add_argument("--port", default="", help="실제 팔이 이어진 포트")
    parser.add_argument("--id", default="", help="LeRobot에 저장해 둔 팔의 이름(영점의 파일 이름)")
    parser.add_argument("--number-of-targets", type=int, default=2 * NUMBER_OF_TARGETS_IN_ONE_EPISODE)
    parser.add_argument("--record", type=Path, default=None, help="스텝마다의 기록을 쓸 파일(.npz)")
    arguments = parser.parse_args()

    runner = runner_asked_by(arguments)
    print("[시작 자세] 4초 동안 시작 자세로 옮깁니다.")
    runner.go_to(START_POSE_OF_THE_ARM_IN_RADIANS, SECONDS_TO_GO_TO_THE_START_POSE)
    episodes = -(-arguments.number_of_targets // NUMBER_OF_TARGETS_IN_ONE_EPISODE)
    targets = targets_of_the_evaluation(episodes).reshape(-1, NUMBER_OF_POSITION_VALUES)[: arguments.number_of_targets]
    all_steps = []
    targets_of_the_steps = []
    for number, target in enumerate(targets, start=1):
        steps = reach_one_target(runner, target)
        say_the_target(number, target, steps)
        all_steps.extend(steps)
        targets_of_the_steps.extend([target] * len(steps))
        if steps[-1].judgment.is_stopped:
            break
    if arguments.record is not None:
        save_the_run(all_steps, targets_of_the_steps, arguments.record)


if __name__ == "__main__":
    main()
