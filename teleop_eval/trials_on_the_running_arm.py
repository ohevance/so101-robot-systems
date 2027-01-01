"""ROS 2로 도는 팔에서 정책을 여러 번 시험한 결과: 시도 하나의 기록, 걸린 시간의 요약, 합격 판정. ROS를 모른다.

과제 환경의 평가(so101_pick_policy)와 같은 자리에 블록을 놓고 같은 기준(전체 85%, 자리마다 70%)으로 판정한다. 다른 점은
세계가 정책을 기다려 주지 않는다는 것이다. 그래서 걸린 시간도 함께 본다.
"""

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy

NAME_OF_THE_SUMMARY = "summary.txt"
LEAST_SHARE_OF_SUCCESSES = 0.85
LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE = 0.70
# 장면이 찍힌 때부터 그 장면을 보고 낸 목표가 모터로 나가기까지. 다음 장면이 찍히기(1/30초) 전이어야 한다.
LONGEST_PICTURE_TO_MOTOR_IN_MS = 33.3
# 제어 주기는 10ms다. 두 주기의 간격이 이보다 길면 늦은 주기로 센다.
LONGEST_CYCLE_IN_MS = 12.0
LARGEST_SHARE_OF_LATE_CYCLES = 0.001
PERCENTILE_TO_JUDGE = 99.0
PERCENT_IN_ONE = 100


@dataclass(frozen=True)
class RecordOfATrial:
    """시도 하나. 시간은 ms, 자리는 m이다."""

    number: int
    number_of_the_place: int
    forward: float
    left: float
    turn_in_degrees: float
    is_success: bool
    seconds: float
    highest_place_of_the_block: float
    targets_followed: int
    targets_refused: int
    times_it_stopped_following: int
    cycles: int
    late_cycles: int
    longest_cycle_ms: float
    # 주기는 돌았지만 보고가 오지 않은 수. 이 주기들의 간격은 재지 못했다.
    reports_missed: int


@dataclass(frozen=True)
class SummaryOfTimes:
    """잰 시간들의 가운데, 100개 가운데 99번째, 가장 긴 것(ms)."""

    number: int
    median: float
    percentile_99: float
    longest: float


@dataclass(frozen=True)
class VerdictOnTheTrials:
    """재기 전에 정한 기준마다 지켰는지."""

    enough_successes: bool
    enough_successes_on_every_place: bool
    pictures_reach_the_motors_in_time: bool
    cycles_are_on_time: bool

    def passes(self) -> bool:
        return all(asdict(self).values())


def summary_of(times_in_ms: Sequence[float]) -> SummaryOfTimes:
    if len(times_in_ms) == 0:
        raise ValueError("잰 시간이 하나도 없습니다")
    median, percentile_99 = numpy.percentile(times_in_ms, [50.0, PERCENTILE_TO_JUDGE])
    return SummaryOfTimes(len(times_in_ms), float(median), float(percentile_99), float(max(times_in_ms)))


def share_of_successes(records: Sequence[RecordOfATrial]) -> float:
    return sum(record.is_success for record in records) / len(records)


def shares_of_successes_by_place(records: Sequence[RecordOfATrial]) -> dict[int, float]:
    records_of_the_places: dict[int, list[RecordOfATrial]] = {}
    for record in records:
        records_of_the_places.setdefault(record.number_of_the_place, []).append(record)
    shares = {}
    for number_of_the_place, records_of_the_place in sorted(records_of_the_places.items()):
        shares[number_of_the_place] = share_of_successes(records_of_the_place)
    return shares


def verdict_on(records: Sequence[RecordOfATrial], picture_to_motor: SummaryOfTimes) -> VerdictOnTheTrials:
    number_of_cycles = sum(record.cycles for record in records)
    late_cycles = sum(record.late_cycles for record in records)
    lowest_share_of_a_place = min(shares_of_successes_by_place(records).values())
    return VerdictOnTheTrials(
        enough_successes=share_of_successes(records) >= LEAST_SHARE_OF_SUCCESSES,
        enough_successes_on_every_place=lowest_share_of_a_place >= LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE,
        pictures_reach_the_motors_in_time=picture_to_motor.percentile_99 <= LONGEST_PICTURE_TO_MOTOR_IN_MS,
        cycles_are_on_time=late_cycles <= number_of_cycles * LARGEST_SHARE_OF_LATE_CYCLES,
    )


def write_the_records(path: Path, records: Sequence[RecordOfATrial]) -> None:
    names = [field.name for field in fields(RecordOfATrial)]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def text_of_the_summary(records: Sequence[RecordOfATrial], picture_to_motor: SummaryOfTimes) -> str:
    verdict = verdict_on(records, picture_to_motor)
    successes = sum(record.is_success for record in records)
    number_of_cycles = sum(record.cycles for record in records)
    late_cycles = sum(record.late_cycles for record in records)
    longest_cycle = max(record.longest_cycle_ms for record in records)
    lines = [
        f"성공: {successes}/{len(records)} ({share_of_successes(records) * PERCENT_IN_ONE:.1f}%)"
        f" {mark_of(is_kept=verdict.enough_successes)}",
    ]
    for number_of_the_place, share in shares_of_successes_by_place(records).items():
        lines.append(f"  자리 {number_of_the_place}: {share * PERCENT_IN_ONE:.0f}%")
    lines.extend(
        [
            f"자리마다 {LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE * PERCENT_IN_ONE:.0f}% 이상:"
            f" {mark_of(is_kept=verdict.enough_successes_on_every_place)}",
            f"장면에서 모터까지: 가운데 {picture_to_motor.median:.1f}ms, 99% {picture_to_motor.percentile_99:.1f}ms,"
            f" 최대 {picture_to_motor.longest:.1f}ms ({picture_to_motor.number}번)"
            f" {mark_of(is_kept=verdict.pictures_reach_the_motors_in_time)}",
            f"늦은 제어 주기({LONGEST_CYCLE_IN_MS:.0f}ms 초과): {late_cycles}/{number_of_cycles},"
            f" 가장 긴 것 {longest_cycle:.1f}ms {mark_of(is_kept=verdict.cycles_are_on_time)}",
            f"위의 네 가지: {mark_of(is_kept=verdict.passes())}",
        ]
    )
    return "\n".join(lines) + "\n"


def mark_of(*, is_kept: bool) -> str:
    if is_kept:
        return "[지킴]"
    return "[못 지킴]"
