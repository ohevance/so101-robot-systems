"""관절의 영점을 알 때와 모를 때, 팔 뻗기 정책이 목표에 얼마나 가까이 가는지 시뮬레이션에서 비교한다.

시뮬레이션의 팔이 실제 팔처럼 영점이 다른 각도를 읽고 받게 만든다(영점은 카메라 이미지로 추정한 값이다). 안전 장치를
켠 채로 같은 정책을 같은 목표로 실행한다. 다른 점은 정책을 실행하는 코드가 영점을 아는지 하나뿐이다. 손끝의 위치는
팔의 실제 각도로 계산한다.

합격 기준(측정하기 전에 정했다): 영점을 알면 목표의 95% 이상에 닿는다(4초가 끝났을 때 1.5cm 안).

실행: python evaluate_joint_zero_effect.py --policies <policy.onnx들> --motors <모터의 json>
      --scene <scene_of_the_pictures.json> --output <표.csv> [--episodes 20]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy
from arm_guard import ArmGuard
from arm_shape import MAX_CHECKED_GAP_M, ArmShape
from follower_of_the_so101 import SimulatedFollower, UnitsOfTheFollower
from guard_limits import GuardLimits
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from motors_of_the_so101 import MotorValues, load_the_motors
from policies_in_onnx import OnnxPolicy
from run_reach_policy_on_arm import ReachPolicyRunner, SimulationClock, move_to_target
from scene_in_the_pictures import load_the_scene
from so101_reach_environment import SUCCESS_THRESHOLD_M
from so101_reach_policy import targets_of_the_evaluation
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE

MIN_TARGET_SUCCESS_RATE = 0.95
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


@dataclass(frozen=True)
class ZeroOffsetTargetResult:
    """목표 하나의 결과. believed_distance_cm은 정책을 실행하는 코드가 계산한 거리, actual_distance_cm은 실제 거리다.
    안전 장치가 멈췄으면 닿지 못한 것이다."""

    policy: str
    knows_zeros: bool
    episode_index: int
    target_index: int
    believed_distance_cm: float
    actual_distance_cm: float
    is_stopped: bool

    def is_reached(self) -> bool:
        return not self.is_stopped and self.actual_distance_cm <= SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER


class ZeroOffsetEpisodes:
    """실제 팔과 같은 영점을 가진 시뮬레이션의 팔에서 정책을 실행한다."""

    def __init__(self, motors: MotorValues, zeros: tuple[float, ...]) -> None:
        self.motors = motors
        self.shape = ArmShape(MAX_CHECKED_GAP_M, motors.stiffness)
        self.arm_converter = UnitsOfTheFollower(self.shape.model, zeros, LIMITS_OF_THE_REAL_JAW)
        self.robot_file_converter = UnitsOfTheFollower(self.shape.model, jaw_limits=LIMITS_OF_THE_REAL_JAW)

    def run(
        self, policy: OnnxPolicy, name: str, episode_index: int, targets: numpy.ndarray, *, knows_zeros: bool
    ) -> list[ZeroOffsetTargetResult]:
        """시작 자세에서 목표 3개로 순서대로 간다. 안전 장치가 멈추면 남은 목표는 닿지 못한 것으로 적는다."""
        follower = SimulatedFollower(self.motors, self.arm_converter)
        units = self.robot_file_converter
        if knows_zeros:
            units = self.arm_converter
        guard = ArmGuard(GuardLimits(), self.shape)
        runner = ReachPolicyRunner(policy, follower, guard, SimulationClock(), units=units)
        results = []
        for target_index, target in enumerate(targets):
            steps = move_to_target(runner, target)
            real_position = follower.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
            results.append(
                ZeroOffsetTargetResult(
                    policy=name,
                    knows_zeros=knows_zeros,
                    episode_index=episode_index,
                    target_index=target_index,
                    believed_distance_cm=compute_distance_cm(steps[-1].gripper_position, target),
                    actual_distance_cm=compute_distance_cm(real_position, target),
                    is_stopped=steps[-1].judgment.is_stopped,
                )
            )
        return results


def compute_distance_cm(first: numpy.ndarray, second: numpy.ndarray) -> float:
    return round(float(numpy.linalg.norm(first - second)) * CENTIMETERS_PER_METER, 3)


def print_results(results: list[ZeroOffsetTargetResult]) -> None:
    for knows_zeros, label in ((False, "영점을 모름"), (True, "영점을 앎")):
        shown_results = [result for result in results if result.knows_zeros == knows_zeros]
        success_rate = sum(result.is_reached() for result in shown_results) / len(shown_results)
        believed_distance_cm = float(numpy.median([result.believed_distance_cm for result in shown_results]))
        actual_distance_cm = float(numpy.median([result.actual_distance_cm for result in shown_results]))
        print(
            f"  {label}: 목표 {len(shown_results)}개 가운데 {success_rate * PERCENT:.1f}%에 닿음 | 남은 거리의 중앙값: "
            f"코드가 계산한 거리 {believed_distance_cm:.2f}cm, 실제 거리 {actual_distance_cm:.2f}cm"
        )
        if knows_zeros:
            verdict = "기준에 못 미침"
            if success_rate >= MIN_TARGET_SUCCESS_RATE:
                verdict = "통과"
            print(f"[판정] 기준 {MIN_TARGET_SUCCESS_RATE * PERCENT:.0f}% 이상 | {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="영점을 알 때와 모를 때의 팔 뻗기를 비교한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책의 ONNX 파일들")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="표를 저장할 파일(.csv)")
    parser.add_argument("--episodes", type=int, default=20, help="정책마다의 에피소드의 수(에피소드 하나에 목표 3개)")
    arguments = parser.parse_args()

    episodes = ZeroOffsetEpisodes(load_the_motors(arguments.motors), load_the_scene(arguments.scene).zeros)
    results = []
    for path in arguments.policies:
        policy = OnnxPolicy(path)
        for episode_index, targets in enumerate(targets_of_the_evaluation(arguments.episodes)):
            for knows_zeros in (False, True):
                results += episodes.run(policy, path.parent.name, episode_index, targets, knows_zeros=knows_zeros)
        print(f"    끝: {path.parent.name}", flush=True)
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "policy",
                "knows_zeros",
                "episode_index",
                "target_index",
                "believed_distance_cm",
                "actual_distance_cm",
                "is_stopped",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.policy,
                    result.knows_zeros,
                    result.episode_index,
                    result.target_index,
                    result.believed_distance_cm,
                    result.actual_distance_cm,
                    result.is_stopped,
                ]
            )
    print_results(results)
    print(f"[저장] {arguments.output}")


if __name__ == "__main__":
    main()
