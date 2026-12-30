"""영점을 알 때와 모를 때, 팔 뻗기 정책이 목표에 얼마나 가까이 가는지 시뮬레이션에서 견준다.

실제 팔처럼 읽고 듣는 팔(사진에서 찾은 영점만큼 다른 각도를 말하는 시뮬레이션의 팔)에서, 안전 장치를 둔 채로 같은 정책을
같은 목표로 돌린다. 다른 것은 하나다: 정책을 돌리는 코드가 영점을 아는가. 손끝의 자리는 팔의 진짜 각도로 잰다.

기준(재기 전에 정함): 영점을 알면 목표의 95% 이상에 닿는다(끝에 1.5cm 안).

실행: python try_the_zeros_of_the_real_arm.py --policies <policy.onnx들> --motors <모터의 json>
      --scene <scene_of_the_pictures.json> --output <표.csv> [--episodes 20]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy
from follower_of_the_so101 import FollowerInTheSimulation, UnitsOfTheFollower
from guard_of_the_arm import GuardOfTheArm
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from limits_of_the_guard import LimitsOfTheGuard
from motors_of_the_so101 import MotorValues, load_the_motors
from policies_in_onnx import PolicyInOnnx
from run_the_reach_policy_on_the_arm import ClockOfTheSimulation, RunnerOfTheReachPolicy, reach_one_target
from scene_in_the_pictures import load_the_scene
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm
from so101_reach_environment import LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
from so101_reach_policy import targets_of_the_evaluation
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE

LEAST_SHARE_OF_TARGETS_REACHED = 0.95
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


@dataclass(frozen=True)
class ResultOfATarget:
    """목표 하나. thought는 정책을 돌리는 코드가 안다고 여긴 거리, real은 진짜 거리(cm)다. 멈췄으면 닿지 못한 것이다."""

    policy: str
    knows_the_zeros: bool
    episode: int
    target: int
    thought: float
    real: float
    is_stopped: bool

    def is_reached(self) -> bool:
        return not self.is_stopped and self.real <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER


class TrialsWithOtherZeros:
    """실제 팔의 영점을 가진 시뮬레이션의 팔에서 정책을 돌린다."""

    def __init__(self, motors: MotorValues, zeros: tuple[float, ...]) -> None:
        self.motors = motors
        self.shape = ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, motors.stiffness)
        self.units_of_the_arm = UnitsOfTheFollower(self.shape.model, zeros, LIMITS_OF_THE_REAL_JAW)
        self.units_of_the_robot_file = UnitsOfTheFollower(self.shape.model, limits_of_the_jaw=LIMITS_OF_THE_REAL_JAW)

    def run(
        self, policy: PolicyInOnnx, name: str, episode: int, targets: numpy.ndarray, *, knows_the_zeros: bool
    ) -> list[ResultOfATarget]:
        """시작 자세에서 목표 셋에 차례로 간다. 안전 장치가 멈추면 남은 목표는 닿지 못한 것으로 적는다."""
        follower = FollowerInTheSimulation(self.motors, self.units_of_the_arm)
        units = self.units_of_the_robot_file
        if knows_the_zeros:
            units = self.units_of_the_arm
        guard = GuardOfTheArm(LimitsOfTheGuard(), self.shape)
        runner = RunnerOfTheReachPolicy(policy, follower, guard, ClockOfTheSimulation(), units=units)
        results = []
        for number, target in enumerate(targets):
            steps = reach_one_target(runner, target)
            real_place = follower.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
            results.append(
                ResultOfATarget(
                    policy=name,
                    knows_the_zeros=knows_the_zeros,
                    episode=episode,
                    target=number,
                    thought=centimeters_between(steps[-1].position_of_the_gripper, target),
                    real=centimeters_between(real_place, target),
                    is_stopped=steps[-1].judgment.is_stopped,
                )
            )
        return results


def centimeters_between(first: numpy.ndarray, second: numpy.ndarray) -> float:
    return round(float(numpy.linalg.norm(first - second)) * CENTIMETERS_PER_METER, 3)


def say_the_results(results: list[ResultOfATarget]) -> None:
    for knows_the_zeros, words in ((False, "영점을 모름"), (True, "영점을 앎")):
        some = [result for result in results if result.knows_the_zeros == knows_the_zeros]
        share = sum(result.is_reached() for result in some) / len(some)
        thought = float(numpy.median([result.thought for result in some]))
        real = float(numpy.median([result.real for result in some]))
        print(
            f"  {words}: 목표 {len(some)}개 가운데 {share * PERCENT:.1f}%에 닿음 | 남은 거리의 가운데값: "
            f"코드가 여긴 것 {thought:.2f}cm, 진짜 {real:.2f}cm"
        )
        if knows_the_zeros:
            verdict = "떨어짐"
            if share >= LEAST_SHARE_OF_TARGETS_REACHED:
                verdict = "통과"
            print(f"[판정] 기준 {LEAST_SHARE_OF_TARGETS_REACHED * PERCENT:.0f}% 이상 | {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="영점을 알 때와 모를 때의 팔 뻗기를 견준다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책의 ONNX 파일들")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="쓸 표(.csv)")
    parser.add_argument("--episodes", type=int, default=20, help="정책마다의 에피소드의 수(하나에 목표 셋)")
    arguments = parser.parse_args()

    trials = TrialsWithOtherZeros(load_the_motors(arguments.motors), load_the_scene(arguments.scene).zeros)
    results = []
    for path in arguments.policies:
        policy = PolicyInOnnx(path)
        for episode, targets in enumerate(targets_of_the_evaluation(arguments.episodes)):
            for knows_the_zeros in (False, True):
                results += trials.run(policy, path.parent.name, episode, targets, knows_the_zeros=knows_the_zeros)
        print(f"    끝: {path.parent.name}", flush=True)
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "policy",
                "knows_the_zeros",
                "episode",
                "target",
                "thought_in_centimeters",
                "real_in_centimeters",
                "stopped",
            ]
        )
        for one in results:
            writer.writerow(
                [one.policy, one.knows_the_zeros, one.episode, one.target, one.thought, one.real, one.is_stopped]
            )
    say_the_results(results)
    print(f"[저장] {arguments.output}")


if __name__ == "__main__":
    main()
