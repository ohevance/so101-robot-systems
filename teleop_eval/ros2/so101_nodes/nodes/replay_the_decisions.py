#!/usr/bin/env python3
"""기록(MCAP)에 남은 판단을 그때 본 것 그대로 다시 해, 같은 목표가 나오는지 본다. 노드를 켜지 않고 돈다.

실행: ros2 run so101_nodes replay_the_decisions.py --recording <기록의 폴더> --policy <student.pt> [--table <표.csv>]

다른 것이 하나라도 있으면 종료 코드 1로 끝난다. 기록한 PC와 CPU의 명령어 집합이 다르면 신경망의 셈이 끝자리에서
다르므로(많아야 1e-7rad) --largest-difference 1e-6을 준다. 정책을 바꾸면 무엇이 달라지는지 볼 때는
--with-another-policy를 준다.
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from camera_policy_of_the_arm import load_the_camera_policy, range_of_the_targets_in_the_training
from decisions_of_a_recording import (
    TOPICS_OF_THE_DECISIONS,
    DecisionsOfARecording,
    RecordedDecision,
    targets_when_decided_again,
)
from messages_of_a_recording import messages_in
from motion_of_the_arm_ahead import MotionOfTheArmAhead
from motors_of_the_so101 import MotorValues, load_the_motors
from numpy.typing import NDArray
from policy_that_looks_ahead import PolicyOfTheRunningArm, PolicyThatLooksAhead, PolicyThatSeesTheMoment
from what_the_messages_say import NANOSECONDS_IN_A_SECOND, sha256_of


@dataclass(frozen=True)
class RowOfTheReplay:
    session: int
    number: int
    time_of_the_pictures_ns: int
    targets: NDArray[numpy.float64]
    targets_again: NDArray[numpy.float64]

    def largest_difference_rad(self) -> float:
        return float(numpy.max(numpy.abs(self.targets_again - self.targets)))


class AnotherPolicyError(ValueError):
    """기록에 적힌 정책과 지금 준 정책이 다르다."""


class PolicyAsRecorded:
    """기록에 적힌 설정대로 만든 정책. 기록의 앞에 있는 PolicyInUse를 읽은 뒤에 한 번 만든다."""

    def __init__(self, arguments: argparse.Namespace) -> None:
        self._arguments = arguments
        self._made_for: object | None = None
        self._policy: PolicyOfTheRunningArm | None = None

    def for_the(self, policy_in_use: object | None) -> PolicyOfTheRunningArm:
        if policy_in_use is None:
            raise AnotherPolicyError("기록에 어느 정책인지가 없습니다(/inference_of_the_policy/policy)")
        if self._made_for is not policy_in_use:
            self._policy = self._policy_like(policy_in_use)
            self._made_for = policy_in_use
        return self._policy

    def _policy_like(self, policy_in_use: object) -> PolicyOfTheRunningArm:
        if not self._arguments.with_another_policy:
            self._refuse_another_policy_than(policy_in_use)
        camera_policy = load_the_camera_policy(self._arguments.policy, range_of_the_targets_in_the_training())
        if not policy_in_use.looks_ahead:
            return PolicyThatSeesTheMoment(camera_policy)
        return PolicyThatLooksAhead(
            camera_policy, MotionOfTheArmAhead(policy_in_use.largest_speeds_rad_per_s, self._motors())
        )

    def _refuse_another_policy_than(self, policy_in_use: object) -> None:
        if sha256_of(self._arguments.policy) != policy_in_use.sha256:
            raise AnotherPolicyError(f"기록의 정책은 {policy_in_use.name}이고 파일이 이것과 다릅니다")
        sha256_of_the_motors = ""
        if self._arguments.motors is not None:
            sha256_of_the_motors = sha256_of(self._arguments.motors)
        if sha256_of_the_motors != policy_in_use.sha256_of_the_motors:
            raise AnotherPolicyError("기록할 때의 모터 값과 지금 준 모터 값이 다릅니다(--motors)")

    def _motors(self) -> MotorValues | None:
        if self._arguments.motors is None:
            return None
        return load_the_motors(self._arguments.motors)


def rows_of(arguments: argparse.Namespace, decisions: DecisionsOfARecording) -> list[RowOfTheReplay]:
    policy_as_recorded = PolicyAsRecorded(arguments)
    rows = []

    def decide_again(decision: RecordedDecision) -> None:
        policy = policy_as_recorded.for_the(decisions.policy_in_use)
        targets_again = targets_when_decided_again(policy, decision)
        rows.append(
            RowOfTheReplay(
                decision.session, decision.number, decision.pictures.time_ns, decision.targets, targets_again
            )
        )

    for topic, message in messages_in(arguments.recording, TOPICS_OF_THE_DECISIONS):
        for decision in decisions.look_at(topic, message):
            decide_again(decision)
    for decision in decisions.finish():
        decide_again(decision)
    return rows


def write_the_table(path: Path, rows: list[RowOfTheReplay]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        joints = range(1, len(rows[0].targets) + 1)
        names = [f"target_{joint}_rad" for joint in joints] + [f"target_again_{joint}_rad" for joint in joints]
        writer.writerow(["session", "number", "time_of_the_pictures_ns", "largest_difference_rad", *names])
        for row in rows:
            values = [row.session, row.number, row.time_of_the_pictures_ns, row.largest_difference_rad()]
            writer.writerow([*values, *row.targets.tolist(), *row.targets_again.tolist()])


def arguments_from_the_command() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="기록의 판단을 다시 해 같은 목표가 나오는지 본다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--motors", type=Path, help="기록할 때 노드에 준 모터 값의 파일. 주지 않았으면 비워 둔다")
    parser.add_argument("--table", type=Path)
    parser.add_argument("--largest-difference", type=float, default=0.0, help="봐줄 차이(rad)")
    parser.add_argument("--with-another-policy", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = arguments_from_the_command()
    # 추론 노드와 같게 한다. 코어를 나눠 쓰면 더하는 차례가 달라져 끝자리가 바뀔 수 있다.
    torch.set_num_threads(1)
    decisions = DecisionsOfARecording()
    started_at = time.monotonic()
    try:
        rows = rows_of(arguments, decisions)
    except AnotherPolicyError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    seconds = time.monotonic() - started_at
    if len(rows) == 0:
        print("다시 할 수 있는 판단이 기록에 하나도 없습니다", file=sys.stderr)
        return 1
    if arguments.table is not None:
        write_the_table(arguments.table, rows)
    differences = numpy.array([row.largest_difference_rad() for row in rows])
    number_that_differ = int(numpy.sum(differences > arguments.largest_difference))
    print(f"다시 한 판단: {len(rows)}개 (기록 {seconds_covered_by(rows):.0f}초를 {seconds:.0f}초에)")
    print(f"그때와 똑같은 목표: {int(numpy.sum(differences == 0.0))}개, 가장 큰 차이 {numpy.max(differences):.3g}rad")
    print(f"봐줄 차이({arguments.largest_difference:g}rad)를 넘은 것: {number_that_differ}개")
    print(f"본 것이 기록에 없어 다시 하지 못한 것: {decisions.number_that_cannot_be_redone}개")
    return int(number_that_differ > 0 or decisions.number_that_cannot_be_redone > 0)


def seconds_covered_by(rows: list[RowOfTheReplay]) -> float:
    return (rows[-1].time_of_the_pictures_ns - rows[0].time_of_the_pictures_ns) / NANOSECONDS_IN_A_SECOND


if __name__ == "__main__":
    sys.exit(main())
