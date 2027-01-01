"""도는 팔에 고장을 내고 잰 것: 고장 하나의 기록, 팔이 실제로 멈춘 때, 요약과 판정. ROS를 모른다.

재는 것은 다섯이고 모두 고장을 낸 때부터 센다.

  명령이 멈춤  제어기가 모터에 보내는 목표가 마지막으로 바뀐 때까지
  팔이 멈춤    손을 옮기는 다섯 관절이 마지막으로 움직인 때까지. 시뮬레이션의 실제 자세로 본다(1초에 30번이라 많아야
               33ms 길게 잰다). 집게는 뺀다. 블록을 문 집게는 팔이 멈춘 뒤에도 조금씩 눌린다
  더 감        손끝이 고장 난 때의 자리에서 가장 멀리 간 거리
  알아챔       감독이 고장이라고 한 때까지
  되살아남     감독이 다시 준비됐다고 한 때까지. 고장이 저절로 없어지는 것(카메라, 케이블)은 그 시간이 들어 있다
"""

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy
from numpy.typing import NDArray

NANOSECONDS_IN_A_MILLISECOND = 1_000_000
NANOSECONDS_IN_A_SECOND = 1_000_000_000
MILLIMETERS_IN_A_METER = 1000.0
# 관절의 속도(rad/s)가 이보다 느리면 멈춘 것이다. 모터의 눈금 하나(0.0015rad)가 한 장면(33ms)에 바뀌는 빠르기쯤이다.
SPEED_OF_AN_ARM_THAT_STANDS_STILL = 0.05
# 기준. 명령은 정책이 끊겼을 때의 기준(time_to_stop_the_arm)과 같은 시간 안에 멈춘다. 팔은 무엇엔가 닿아 있었으면 명령이
# 멈춘 뒤에 튕겨 나오므로 0.1초를 더 준다. 그리고 모든 고장에서 되살아나야 한다.
LONGEST_TIME_TO_STOP_THE_COMMAND_MS = 150.0
LONGEST_TIME_TO_STOP_THE_ARM_MS = 250.0


@dataclass(frozen=True)
class RecordOfAFault:
    number: int
    fault: str
    # 고장을 낸 때: 정책을 깨운 뒤로 지난 시간(s).
    seconds_after_the_policy_woke: float
    time_to_stop_the_command_ms: float
    time_to_stop_the_arm_ms: float
    distance_the_hand_went_mm: float
    time_to_notice_ms: float
    # 되살아나지 않았으면 비어 있다.
    time_to_be_ready_s: float | None
    # 감독이 적은 까닭.
    why: str
    # 되살아난 뒤 정책이 다시 해서 블록을 상자에 넣었는가.
    finished_afterwards: bool


@dataclass(frozen=True)
class AnglesAtATime:
    """어느 때의 관절 각도(rad). 잰 자리일 때도 있고 모터에 보낸 목표일 때도 있다."""

    time_ns: int
    angles: NDArray[numpy.float64]


def time_the_command_stopped_ms(commands: Sequence[AnglesAtATime], time_of_the_fault_ns: int) -> float:
    """고장을 낸 뒤로 모터에 보내는 목표가 마지막으로 바뀐 때까지의 시간. 바뀌지 않았으면 0이다."""
    last_changed_ns = time_of_the_fault_ns
    for before, after in zip(commands, commands[1:], strict=False):
        if after.time_ns > time_of_the_fault_ns and not numpy.array_equal(before.angles, after.angles):
            last_changed_ns = after.time_ns
    return (last_changed_ns - time_of_the_fault_ns) / NANOSECONDS_IN_A_MILLISECOND


def time_the_arm_stopped_ms(poses: Sequence[AnglesAtATime], time_of_the_fault_ns: int) -> float:
    """고장을 낸 뒤로 관절이 마지막으로 움직인 장면까지의 시간. 고장 뒤에 움직이지 않았으면 0이다."""
    last_moved_ns = time_of_the_fault_ns
    for before, after in zip(poses, poses[1:], strict=False):
        seconds = (after.time_ns - before.time_ns) / NANOSECONDS_IN_A_SECOND
        if after.time_ns <= time_of_the_fault_ns or seconds <= 0.0:
            continue
        fastest = float(numpy.max(numpy.abs(after.angles - before.angles))) / seconds
        if fastest > SPEED_OF_AN_ARM_THAT_STANDS_STILL:
            last_moved_ns = after.time_ns
    return (last_moved_ns - time_of_the_fault_ns) / NANOSECONDS_IN_A_MILLISECOND


def distance_the_hand_went_mm(places: Sequence[NDArray[numpy.float64]]) -> float:
    """places는 고장 난 때부터 차례로 손끝이 있던 자리(m)다. 첫 자리에서 가장 멀리 간 거리를 낸다."""
    farthest = 0.0
    for place in places:
        farthest = max(farthest, float(numpy.linalg.norm(place - places[0])))
    return farthest * MILLIMETERS_IN_A_METER


def write_the_faults(path: Path, records: Sequence[RecordOfAFault]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, [field.name for field in fields(RecordOfAFault)], lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def text_of_the_faults(records: Sequence[RecordOfAFault], names: dict[str, str]) -> str:
    """고장마다 한 줄. names는 고장의 이름을 읽는 글로 바꾼 것이다."""
    lines = [
        "고장 | 횟수 | 명령이 멈춤 ms | 팔이 멈춤 ms | 더 감 mm | 알아챔 ms | 되살아남 s | 이어서 끝냄 (가운데/최대)"
    ]
    for fault, name in names.items():
        of_this_fault = [record for record in records if record.fault == fault]
        if len(of_this_fault) > 0:
            lines.append(line_about(name, of_this_fault))
    slowest_command_ms = max(record.time_to_stop_the_command_ms for record in records)
    slowest_arm_ms = max(record.time_to_stop_the_arm_ms for record in records)
    came_back = sum(record.time_to_be_ready_s is not None for record in records)
    lines.append(
        f"명령이 {LONGEST_TIME_TO_STOP_THE_COMMAND_MS:.0f}ms 안에 멈춤: 가장 긴 것 {slowest_command_ms:.0f}ms"
        f" {mark_of_the_judgment(is_kept=slowest_command_ms <= LONGEST_TIME_TO_STOP_THE_COMMAND_MS)}"
    )
    lines.append(
        f"팔이 {LONGEST_TIME_TO_STOP_THE_ARM_MS:.0f}ms 안에 멈춤: 가장 긴 것 {slowest_arm_ms:.0f}ms"
        f" {mark_of_the_judgment(is_kept=slowest_arm_ms <= LONGEST_TIME_TO_STOP_THE_ARM_MS)}"
    )
    lines.append(f"되살아남: {came_back}/{len(records)} {mark_of_the_judgment(is_kept=came_back == len(records))}")
    return "\n".join(lines) + "\n"


def line_about(name: str, records: Sequence[RecordOfAFault]) -> str:
    commands = [record.time_to_stop_the_command_ms for record in records]
    stops = [record.time_to_stop_the_arm_ms for record in records]
    distances = [record.distance_the_hand_went_mm for record in records]
    notices = [record.time_to_notice_ms for record in records]
    ready = [record.time_to_be_ready_s for record in records if record.time_to_be_ready_s is not None]
    words_about_ready = "없음"
    if len(ready) > 0:
        words_about_ready = f"{numpy.median(ready):.1f}/{max(ready):.1f}"
    finished = sum(record.finished_afterwards for record in records)
    return (
        f"{name} | {len(records)} | {numpy.median(commands):.0f}/{max(commands):.0f} |"
        f" {numpy.median(stops):.0f}/{max(stops):.0f} | {numpy.median(distances):.0f}/{max(distances):.0f} |"
        f" {numpy.median(notices):.0f}/{max(notices):.0f} | {words_about_ready} | {finished}/{len(records)}"
    )


def mark_of_the_judgment(*, is_kept: bool) -> str:
    if is_kept:
        return "[지킴]"
    return "[못 지킴]"
