#!/usr/bin/env python3
"""기록(MCAP)에서 한 도막을 꺼내 파일 하나(npz)로 옮긴다. 영상을 만드는 쪽은 ROS를 모른다.

실행: ros2 run so101_nodes take_a_part_out.py --recording <기록의 폴더> --output part.npz <어느 도막인지>

  --from-second 12 --to-second 30    기록이 시작하고 12초부터 30초까지
  --faults <faults.csv> --number 6   try_the_faults.py가 낸 6번째 고장. 2초 앞부터, 되살아나 블록을 다시 넣을 때까지
  --block 2                          행동 트리가 2번째 블록의 일을 시작한 때부터 끝낼 때까지
"""

import argparse
import csv
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy
from messages_of_a_recording import messages_in
from part_of_a_recording import (
    BETWEEN_THE_TROUBLES,
    READY,
    RECOVERING,
    RUNNING,
    PartOfARecording,
    write_the_part,
)
from what_the_messages_say import NANOSECONDS_IN_A_SECOND, nanoseconds_of, picture_from

SCENE = "/simulation/state"
JUDGMENT = "/simulation/judgment"
REPORT = "/arm_controller/report"
TARGETS = "/arm_controller/targets"
DECISIONS = "/inference_of_the_policy/decisions"
SUPERVISOR = "/supervisor_of_the_arm/state"
PROGRESS = "/task_of_the_arm/progress"
TOP = "/cameras/top/image_raw"
WRIST = "/cameras/wrist/image_raw"
TOPICS = (SCENE, JUDGMENT, REPORT, TARGETS, DECISIONS, SUPERVISOR, PROGRESS, TOP, WRIST)
NANOSECONDS_IN_A_MILLISECOND = 1_000_000
SECONDS_BEFORE_THE_FAULT = 2.0
SECONDS_AFTER_THE_END = 0.8


class RecordingWithoutThatPartError(ValueError):
    """기록에 꺼내라고 한 도막이 없다."""


@dataclass(frozen=True)
class Span:
    first_ns: int
    last_ns: int
    fault_ns: int | None = None


def span_between(recording: Path, first_second: float, last_second: float) -> Span:
    for _, message in messages_in(recording, (SCENE,)):
        start_ns = nanoseconds_of(message.header.stamp)
        return Span(
            start_ns + round(first_second * NANOSECONDS_IN_A_SECOND),
            start_ns + round(last_second * NANOSECONDS_IN_A_SECOND),
        )
    raise RecordingWithoutThatPartError("기록에 장면이 없습니다")


def changes_of_the_state(recording: Path) -> Iterator[tuple[int, int]]:
    """감독의 상태가 바뀐 때와 새 상태. 감독은 바뀌지 않아도 0.5초마다 알린다."""
    before = None
    for _, message in messages_in(recording, (SUPERVISOR,)):
        if message.state != before:
            before = message.state
            yield nanoseconds_of(message.header.stamp), message.state


def span_of_the_fault(recording: Path, table: Path, number: int) -> Span:
    """고장을 낸 때는 기록에 없다. 감독이 알아챈 때에서, 표에 적힌 '알아채기까지'를 뺀다."""
    with table.open(encoding="utf-8", newline="") as file:
        rows = {int(row["number"]): row for row in csv.DictReader(file)}
    changes = list(changes_of_the_state(recording))
    recoveries = [place for place, (_, state) in enumerate(changes) if state == RECOVERING]
    if number not in rows or len(recoveries) < number:
        raise RecordingWithoutThatPartError(f"기록과 표에 {number}번째 고장이 함께 있지 않습니다")
    place = recoveries[number - 1]
    noticed_ns = changes[place][0]
    fault_ns = noticed_ns - round(float(rows[number]["time_to_notice_ms"]) * NANOSECONDS_IN_A_MILLISECOND)
    wanted = [READY, RUNNING, READY]
    end_ns = noticed_ns
    for time_ns, state in changes[place + 1 :]:
        end_ns = time_ns
        if len(wanted) > 0 and state == wanted[0]:
            wanted.pop(0)
        if len(wanted) == 0:
            break
    return Span(
        fault_ns - round(SECONDS_BEFORE_THE_FAULT * NANOSECONDS_IN_A_SECOND),
        end_ns + round(SECONDS_AFTER_THE_END * NANOSECONDS_IN_A_SECOND),
        fault_ns,
    )


def span_of_the_block(recording: Path, block: int) -> Span:
    """트리가 그 블록의 일을 시작했다고 알린 때부터 다음 블록의 일을 시작할 때까지. 마지막 블록이면 기록의 끝까지다."""
    first_ns = None
    last_ns = None
    for topic, message in messages_in(recording, (PROGRESS, SCENE)):
        time_ns = nanoseconds_of(message.header.stamp)
        if topic == SCENE:
            last_ns = time_ns
        elif message.block == block and first_ns is None:
            first_ns = time_ns
        elif message.block > block:
            # 다음 블록의 첫 소식은 넣지 않는다.
            last_ns = time_ns - 1
            break
    if first_ns is None:
        raise RecordingWithoutThatPartError(f"기록에 {block}번째 블록이 없습니다")
    return Span(first_ns, last_ns)


class CollectorOfAPart:
    """도막 안의 메시지를 토픽마다 모은다."""

    def __init__(self, span: Span) -> None:
        self._span = span
        self._times_ns: dict[str, list[int]] = {topic: [] for topic in TOPICS}
        self._kept: dict[str, list[object]] = {topic: [] for topic in TOPICS}
        self._state_before: object | None = None

    def look_at(self, topic: str, message: object) -> None:
        time_ns = nanoseconds_of(message.header.stamp)
        if topic == SUPERVISOR and time_ns < self._span.first_ns:
            self._state_before = message
        if not self._span.first_ns <= time_ns <= self._span.last_ns:
            return
        if topic == SUPERVISOR and self._state_before is not None and len(self._kept[SUPERVISOR]) == 0:
            self._keep(SUPERVISOR, self._state_before, self._span.first_ns)
        self._keep(topic, message, time_ns)

    def _keep(self, topic: str, message: object, time_ns: int) -> None:
        self._times_ns[topic].append(time_ns)
        self._kept[topic].append(message)

    def part(self) -> PartOfARecording:
        if len(self._kept[SCENE]) == 0 or len(self._kept[SUPERVISOR]) == 0:
            raise RecordingWithoutThatPartError("그 도막에 장면이나 감독의 소식이 없습니다")
        judged = min(len(self._kept[SCENE]), len(self._kept[JUDGMENT]))
        return PartOfARecording(
            time_of_the_start_ns=numpy.array(self._span.first_ns, dtype=numpy.int64),
            seconds_of_the_scenes=self._seconds_of(SCENE)[:judged],
            positions=numpy.array([scene.positions for scene in self._kept[SCENE][:judged]]),
            seconds_in_the_box=numpy.array([judgment.seconds_in_the_box for judgment in self._kept[JUDGMENT][:judged]]),
            seconds_of_the_reports=self._seconds_of(REPORT),
            angles=numpy.array([report.positions for report in self._kept[REPORT]]),
            commands=numpy.array([report.targets for report in self._kept[REPORT]]),
            seconds_of_the_targets_of_the_policy=self._seconds_of(TARGETS)[self._targets_of_the_policy()],
            seconds_of_the_targets_of_the_mover=self._seconds_of(TARGETS)[~self._targets_of_the_policy()],
            seconds_of_the_states=self._seconds_of(SUPERVISOR),
            states=numpy.array([state.state for state in self._kept[SUPERVISOR]], dtype=numpy.int64),
            reasons=numpy.array([state.why for state in self._kept[SUPERVISOR]], dtype=str),
            troubles=numpy.array(
                [BETWEEN_THE_TROUBLES.join(state.troubles) for state in self._kept[SUPERVISOR]], dtype=str
            ),
            seconds_of_the_leaves=self._seconds_of(PROGRESS),
            leaves=numpy.array([progress.leaf for progress in self._kept[PROGRESS]], dtype=str),
            attempts=numpy.array([progress.attempt for progress in self._kept[PROGRESS]], dtype=numpy.int64),
            seconds_of_the_top_pictures=self._seconds_of(TOP),
            top_pictures=numpy.array([picture_from(picture) for picture in self._kept[TOP]], dtype=numpy.uint8),
            seconds_of_the_wrist_pictures=self._seconds_of(WRIST),
            wrist_pictures=numpy.array([picture_from(picture) for picture in self._kept[WRIST]], dtype=numpy.uint8),
            second_of_the_fault=numpy.array(self._second_of_the_fault()),
        )

    def _targets_of_the_policy(self) -> numpy.ndarray:
        """목표마다 정책이 보낸 것인지. 정책은 판단할 때마다 제 번호(session)를 함께 적는다."""
        sessions = {decision.session for decision in self._kept[DECISIONS]}
        return numpy.array([targets.session in sessions for targets in self._kept[TARGETS]], dtype=bool)

    def _seconds_of(self, topic: str) -> numpy.ndarray:
        return (numpy.array(self._times_ns[topic], dtype=numpy.int64) - self._span.first_ns) / NANOSECONDS_IN_A_SECOND

    def _second_of_the_fault(self) -> float:
        if self._span.fault_ns is None:
            return float("nan")
        return (self._span.fault_ns - self._span.first_ns) / NANOSECONDS_IN_A_SECOND


def arguments_from_the_command() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="기록에서 한 도막을 꺼낸다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-second", type=float)
    parser.add_argument("--to-second", type=float)
    parser.add_argument("--faults", type=Path)
    parser.add_argument("--number", type=int)
    parser.add_argument("--block", type=int)
    arguments = parser.parse_args()
    ways = (
        arguments.from_second is not None and arguments.to_second is not None,
        arguments.faults is not None and arguments.number is not None,
        arguments.block is not None,
    )
    if sum(ways) != 1:
        parser.error("--from-second와 --to-second, --faults와 --number, --block 가운데 하나로 도막을 정한다")
    return arguments


def span_asked_for(arguments: argparse.Namespace) -> Span:
    if arguments.block is not None:
        return span_of_the_block(arguments.recording, arguments.block)
    if arguments.faults is not None:
        return span_of_the_fault(arguments.recording, arguments.faults, arguments.number)
    return span_between(arguments.recording, arguments.from_second, arguments.to_second)


def main() -> int:
    arguments = arguments_from_the_command()
    try:
        collector = CollectorOfAPart(span_asked_for(arguments))
        for topic, message in messages_in(arguments.recording, TOPICS):
            collector.look_at(topic, message)
        part = collector.part()
    except RecordingWithoutThatPartError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    write_the_part(arguments.output, part)
    print(f"{part.last_second():.1f}초, 장면 {len(part.positions)}개를 {arguments.output}에 썼다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
