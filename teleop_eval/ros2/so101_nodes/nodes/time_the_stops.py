#!/usr/bin/env python3
"""목표를 보내다가 끊기를 되풀이해, 팔이 멈추기까지 걸린 시간을 잰다.

정책이 죽거나 통신이 끊긴 것과 같은 일이다. 제어기는 0.1초 동안 새 목표가 없으면 제자리를 지켜야 한다. 정책은 꺼 둔다.

실행: ros2 run so101_nodes time_the_stops.py --ros-args -p times:=40 -p folder:=/결과를/둘/폴더
"""

import csv
import sys
from pathlib import Path

import rclpy
from node_that_asks_others import SECONDS_TO_WAIT_FOR_THE_OTHERS, NodeThatAsksOthers
from rclpy.time import Time
from so101_interfaces.msg import ArmReport, JointTargets
from time_to_stop_the_arm import MomentOfTheArm, line_about_the_stops, longest_time_it_took_to_stop_ms
from trials_on_the_running_arm import NAME_OF_THE_SUMMARY

MESSAGES_KEPT = 500
TARGETS_BEFORE_THE_STOP = 10
SECONDS_BETWEEN_TWO_TARGETS = 1 / 30
SECONDS_TO_WAIT_FOR_THE_STOP = 2.0


class HandThatStops(NodeThatAsksOthers):
    """제자리를 목표로 몇 번 보내고, 그만둔다."""

    def __init__(self) -> None:
        super().__init__("time_the_stops")
        self.times = int(self.declare_parameter("times", 40).value)
        self.folder = Path(self.declare_parameter("folder", "/tmp/so101_stops").value)
        self.reports: list[ArmReport] = []
        self._targets = self.create_publisher(JointTargets, "/arm_controller/targets", MESSAGES_KEPT)
        self.create_subscription(ArmReport, "/arm_controller/report", self._keep, MESSAGES_KEPT)

    def _keep(self, report: ArmReport) -> None:
        self.reports.append(report)

    def has_a_report(self) -> bool:
        return len(self.reports) > 0

    def is_holding(self) -> bool:
        return self.has_a_report() and self.reports[-1].state == ArmReport.HOLDING

    def milliseconds_of_one_stop(self) -> float:
        place = self.reports[-1].targets
        session = self.get_clock().now().nanoseconds
        self.reports.clear()
        for sequence in range(1, TARGETS_BEFORE_THE_STOP + 1):
            message = JointTargets()
            message.header.stamp = self.get_clock().now().to_msg()
            message.session = session
            message.sequence = sequence
            message.time_of_the_observation = message.header.stamp
            message.positions = place
            self._targets.publish(message)
            self.listen_for(SECONDS_BETWEEN_TWO_TARGETS)
        if not self.listen_until(self.is_holding, SECONDS_TO_WAIT_FOR_THE_STOP):
            raise TimeoutError("목표가 끊겼는데 팔이 멈추지 않습니다")
        return longest_time_it_took_to_stop_ms([moment_in(report) for report in self.reports])


def moment_in(report: ArmReport) -> MomentOfTheArm:
    return MomentOfTheArm(
        time_ns=Time.from_msg(report.header.stamp).nanoseconds,
        targets_followed=report.accepted,
        is_holding=report.state == ArmReport.HOLDING,
    )


def main() -> int:
    rclpy.init()
    hand = HandThatStops()
    hand.folder.mkdir(parents=True, exist_ok=True)
    if not hand.listen_until(hand.has_a_report, SECONDS_TO_WAIT_FOR_THE_OTHERS):
        print("팔의 보고가 오지 않습니다", file=sys.stderr)
        return 1
    times_ms = [hand.milliseconds_of_one_stop() for _ in range(hand.times)]
    with (hand.folder / "stops.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["number", "longest_time_to_stop_ms"])
        for number, time_ms in enumerate(times_ms, start=1):
            writer.writerow([number, round(time_ms, 3)])
    line = line_about_the_stops(times_ms)
    print(line)
    with (hand.folder / NAME_OF_THE_SUMMARY).open("a", encoding="utf-8") as file:
        file.write(line)
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
