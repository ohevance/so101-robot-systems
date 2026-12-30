"""장면을 넘기는 세 방법을 잰 기록을 표로 줄이고, 재기 전에 정한 기준과 견준다.

measure_the_passing_of_pictures.py가 남긴 폴더를 읽는다. 표 넷(지연, 바쁜 PC에서의 지연, 처리량, 느린 읽는 쪽)과 판정을
화면에 찍고 같은 폴더에 표마다 CSV 하나씩으로 남긴다.

실행: python teleop_eval/summary_of_the_passing_of_pictures.py --folder <measure_the_passing_of_pictures.py의 결과 폴더>
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy
from measure_the_passing_of_pictures import (
    LARGEST_SIZE,
    LATENCY,
    LATENCY_ON_A_BUSY_COMPUTER,
    MIDDLE_SIZE,
    PICTURES_PER_SECOND_OF_THE_CAMERA,
    SIZES,
    SLOW_RECEIVER,
    SMALLEST_SIZE,
    THROUGHPUT,
    WAYS,
    PartOfTheMeasurement,
    SizeOfAPicture,
)
from numpy.typing import NDArray

NANOSECONDS_IN_A_MILLISECOND = 1e6
NANOSECONDS_IN_A_SECOND = 1e9
MIDDLE_PERCENTILE = 50
LATE_PERCENTILE = 99
SENDER = "send"
RECEIVER = "receive"
BORROWING = "borrowing"
WAYS_THROUGH_THE_RING = ("borrowing", "copying")

# 재기 전에 정한 기준(12월 29일)
TIME_BETWEEN_PICTURES_MS = 1000 / PICTURES_PER_SECOND_OF_THE_CAMERA
# 넘기는 데 드는 시간은 한 주기(33.3ms)의 1%를 넘지 않아야 한다. 나머지 99%를 추론과 제어가 쓴다.
LONGEST_HANDOVER_MS = 0.01 * TIME_BETWEEN_PICTURES_MS
# 화소를 옮기지 않으므로 장면이 6.75배 커져도 넘기는 시간은 그대로여야 한다. 재는 값의 흔들림으로 절반을 더 둔다.
LARGEST_GROWTH_OF_THE_HANDOVER = 1.5


@dataclass(frozen=True)
class RunDone:
    part: str
    way: str
    height: int
    role: str
    raw_clock_ns: int
    processor_ns: int
    columns: dict[str, NDArray[numpy.int64]]


@dataclass(frozen=True)
class Latency:
    """카메라의 빠르기로 넘길 때. 시간은 보내는 쪽이 장면을 다 쓴 때부터 잰다."""

    way: str
    height: int
    pictures_sent: int
    pictures_received: int
    until_it_may_read_p50_ms: float
    until_it_may_read_p99_ms: float
    until_it_may_read_longest_ms: float
    until_it_has_read_p50_ms: float
    until_it_has_read_p99_ms: float
    until_it_has_read_longest_ms: float
    processor_time_for_a_picture_ms: float
    torn_pictures: int
    pictures_out_of_order: int


@dataclass(frozen=True)
class Throughput:
    """쉬지 않고 보낼 때 받는 쪽이 온전히 읽은 장면."""

    way: str
    height: int
    pictures_sent: int
    pictures_received: int
    pictures_received_in_a_second: float
    gigabytes_read_in_a_second: float
    torn_pictures: int


@dataclass(frozen=True)
class EffectOfASlowReceiver:
    """받는 쪽이 장면마다 100ms를 쓸 때 카메라 쪽이 밀리는가."""

    way: str
    height: int
    pictures_sent: int
    pictures_received: int
    pictures_a_period_late_or_more: int
    latest_picture_ms: float
    longest_handover_ms: float


@dataclass(frozen=True)
class Judgement:
    question: str
    measured: str
    limit: str
    is_passed: bool


@dataclass(frozen=True)
class Summary:
    latencies: list[Latency]
    latencies_on_a_busy_computer: list[Latency]
    throughputs: list[Throughput]
    slow_receivers: list[EffectOfASlowReceiver]


class RunsOfTheMeasurement:
    """폴더에 남은 모든 실행. 같은 조건의 판들을 이어 붙여 준다."""

    def __init__(self, folder: Path) -> None:
        self._runs = [run_in(row, folder) for row in rows_of(folder / "runs.csv")]

    def values(self, part: str, way: str, height: int, role: str, column: str) -> NDArray[numpy.int64]:
        return numpy.concatenate([run.columns[column] for run in self._matching(part, way, height, role)])

    def raw_seconds(self, part: str, way: str, height: int, role: str) -> float:
        return sum(run.raw_clock_ns for run in self._matching(part, way, height, role)) / NANOSECONDS_IN_A_SECOND

    def processor_ms(self, part: str, way: str, height: int) -> float:
        """두 프로세스가 쓴 CPU 시간의 합."""
        total_ns = 0
        for role in (SENDER, RECEIVER):
            total_ns += sum(run.processor_ns for run in self._matching(part, way, height, role))
        return total_ns / NANOSECONDS_IN_A_MILLISECOND

    def pictures_out_of_order(self, part: str, way: str, height: int) -> int:
        """앞의 것보다 순번이 크지 않은 장면의 수. 판마다 순번이 1부터 다시 시작하므로 판 안에서만 견준다."""
        count = 0
        for run in self._matching(part, way, height, RECEIVER):
            count += int(numpy.count_nonzero(numpy.diff(run.columns["sequence"]) <= 0))
        return count

    def _matching(self, part: str, way: str, height: int, role: str) -> list[RunDone]:
        wanted = (part, way, height, role)
        return [run for run in self._runs if (run.part, run.way, run.height, run.role) == wanted]


def rows_of(file: Path) -> list[dict[str, str]]:
    with file.open(encoding="utf-8", newline="") as table:
        return list(csv.DictReader(table))


def run_in(row: dict[str, str], folder: Path) -> RunDone:
    columns: dict[str, NDArray[numpy.int64]] = {}
    rows = rows_of(folder / row["report"])
    for name in rows[0]:
        columns[name] = numpy.array([int(line[name]) for line in rows], dtype=numpy.int64)
    return RunDone(
        part=row["part"],
        way=row["way"],
        height=int(row["height"]),
        role=row["role"],
        raw_clock_ns=int(row["raw_clock_ns"]),
        processor_ns=int(row["processor_ns"]),
        columns=columns,
    )


def latency_in_the_part(
    part: PartOfTheMeasurement, way: str, size: SizeOfAPicture, runs: RunsOfTheMeasurement
) -> Latency:
    condition = (part.name, way, size.height)
    may_read_ms = runs.values(*condition, RECEIVER, "time_until_it_may_read_ns") / NANOSECONDS_IN_A_MILLISECOND
    has_read_ms = runs.values(*condition, RECEIVER, "time_until_it_has_read_ns") / NANOSECONDS_IN_A_MILLISECOND
    pictures_received = len(may_read_ms)
    return Latency(
        way=way,
        height=size.height,
        pictures_sent=len(runs.values(*condition, SENDER, "number")),
        pictures_received=pictures_received,
        until_it_may_read_p50_ms=float(numpy.percentile(may_read_ms, MIDDLE_PERCENTILE)),
        until_it_may_read_p99_ms=float(numpy.percentile(may_read_ms, LATE_PERCENTILE)),
        until_it_may_read_longest_ms=float(may_read_ms.max()),
        until_it_has_read_p50_ms=float(numpy.percentile(has_read_ms, MIDDLE_PERCENTILE)),
        until_it_has_read_p99_ms=float(numpy.percentile(has_read_ms, LATE_PERCENTILE)),
        until_it_has_read_longest_ms=float(has_read_ms.max()),
        processor_time_for_a_picture_ms=runs.processor_ms(*condition) / pictures_received,
        torn_pictures=torn_pictures_in(condition, runs),
        pictures_out_of_order=runs.pictures_out_of_order(*condition),
    )


def throughput_of(way: str, size: SizeOfAPicture, runs: RunsOfTheMeasurement) -> Throughput:
    condition = (THROUGHPUT.name, way, size.height)
    pictures_received = len(runs.values(*condition, RECEIVER, "sequence"))
    pictures_in_a_second = pictures_received / runs.raw_seconds(*condition, SENDER)
    bytes_of_a_picture = size.height * size.width * 3
    return Throughput(
        way=way,
        height=size.height,
        pictures_sent=len(runs.values(*condition, SENDER, "number")),
        pictures_received=pictures_received,
        pictures_received_in_a_second=pictures_in_a_second,
        gigabytes_read_in_a_second=pictures_in_a_second * bytes_of_a_picture / 1e9,
        torn_pictures=torn_pictures_in(condition, runs),
    )


def effect_of_a_slow_receiver(way: str, size: SizeOfAPicture, runs: RunsOfTheMeasurement) -> EffectOfASlowReceiver:
    condition = (SLOW_RECEIVER.name, way, size.height)
    lateness_ms = runs.values(*condition, SENDER, "lateness_of_the_camera_ns") / NANOSECONDS_IN_A_MILLISECOND
    handover_ms = runs.values(*condition, SENDER, "time_to_hand_over_ns") / NANOSECONDS_IN_A_MILLISECOND
    return EffectOfASlowReceiver(
        way=way,
        height=size.height,
        pictures_sent=len(lateness_ms),
        pictures_received=len(runs.values(*condition, RECEIVER, "sequence")),
        pictures_a_period_late_or_more=int(numpy.count_nonzero(lateness_ms >= TIME_BETWEEN_PICTURES_MS)),
        latest_picture_ms=float(lateness_ms.max()),
        longest_handover_ms=float(handover_ms.max()),
    )


def torn_pictures_in(condition: tuple[str, str, int], runs: RunsOfTheMeasurement) -> int:
    return int(numpy.count_nonzero(runs.values(*condition, RECEIVER, "pixels_of_another_color")))


def summary_of(folder: Path) -> Summary:
    runs = RunsOfTheMeasurement(folder)
    latencies = []
    throughputs = []
    for size in SIZES:
        for way in WAYS:
            latencies.append(latency_in_the_part(LATENCY, way, size, runs))
            throughputs.append(throughput_of(way, size, runs))
    return Summary(
        latencies=latencies,
        latencies_on_a_busy_computer=[
            latency_in_the_part(LATENCY_ON_A_BUSY_COMPUTER, way, LARGEST_SIZE, runs) for way in WAYS
        ],
        throughputs=throughputs,
        slow_receivers=[effect_of_a_slow_receiver(way, MIDDLE_SIZE, runs) for way in WAYS],
    )


def judgements_of(summary: Summary) -> list[Judgement]:
    return [
        judgement_of_the_pixels(summary),
        judgement_of_the_order(summary),
        judgement_of_the_handover(summary),
        judgement_of_the_growth(summary),
        judgement_of_the_processor_time(summary),
        judgement_of_the_camera(summary),
    ]


def latency_in(summary: Summary, way: str, size: SizeOfAPicture) -> Latency:
    for latency in summary.latencies:
        if latency.way == way and latency.height == size.height:
            return latency
    raise ValueError(f"잰 것이 없다: {way} {size.height}")


def judgement_of_the_pixels(summary: Summary) -> Judgement:
    rows = [*summary.latencies, *summary.latencies_on_a_busy_computer, *summary.throughputs]
    torn = sum(row.torn_pictures for row in rows)
    received = sum(row.pictures_received for row in rows)
    return Judgement("찢어진 장면", f"{received:,}장 가운데 {torn}장", "0장", torn == 0)


def judgement_of_the_order(summary: Summary) -> Judgement:
    rows = [*summary.latencies, *summary.latencies_on_a_busy_computer]
    out_of_order = sum(row.pictures_out_of_order for row in rows)
    return Judgement("순번이 되돌아가거나 같은 장면", f"{out_of_order}장", "0장", out_of_order == 0)


def judgement_of_the_handover(summary: Summary) -> Judgement:
    late_ms = latency_in(summary, BORROWING, LARGEST_SIZE).until_it_may_read_p99_ms
    return Judgement(
        "빌려 쓰기에서 1920x1080 장면을 읽을 수 있게 되기까지, p99",
        f"{late_ms:.3f}ms",
        f"{LONGEST_HANDOVER_MS:.3f}ms 이하(한 주기의 1%)",
        late_ms <= LONGEST_HANDOVER_MS,
    )


def judgement_of_the_growth(summary: Summary) -> Judgement:
    smallest_ms = latency_in(summary, BORROWING, SMALLEST_SIZE).until_it_may_read_p50_ms
    largest_ms = latency_in(summary, BORROWING, LARGEST_SIZE).until_it_may_read_p50_ms
    growth = largest_ms / smallest_ms
    return Judgement(
        "빌려 쓰기에서 장면이 6.75배 커질 때 그 시간의 가운데값이 커지는 비율",
        f"{growth:.2f}배",
        f"{LARGEST_GROWTH_OF_THE_HANDOVER}배 이하",
        growth <= LARGEST_GROWTH_OF_THE_HANDOVER,
    )


def judgement_of_the_processor_time(summary: Summary) -> Judgement:
    borrowing_ms = latency_in(summary, BORROWING, LARGEST_SIZE).processor_time_for_a_picture_ms
    others_ms = []
    for way in WAYS:
        if way != BORROWING:
            others_ms.append(latency_in(summary, way, LARGEST_SIZE).processor_time_for_a_picture_ms)
    return Judgement(
        "빌려 쓰기에서 1920x1080 장면 하나에 쓰는 CPU 시간",
        f"{borrowing_ms:.2f}ms",
        f"복사하는 두 방법의 적은 쪽({min(others_ms):.2f}ms)보다 적음",
        borrowing_ms < min(others_ms),
    )


def judgement_of_the_camera(summary: Summary) -> Judgement:
    late_pictures = 0
    for row in summary.slow_receivers:
        if row.way in WAYS_THROUGH_THE_RING:
            late_pictures += row.pictures_a_period_late_or_more
    return Judgement(
        "받는 쪽이 느릴 때, 링으로 보내는 카메라가 한 주기 넘게 밀린 장면",
        f"{late_pictures}장",
        "0장",
        late_pictures == 0,
    )


def print_the_table(title: str, rows: Iterable[object]) -> None:
    """dataclass들을 마크다운 표로 찍는다. 칸의 이름은 필드의 이름이다."""
    listed = [asdict(row) for row in rows]
    names = list(listed[0])
    print(f"\n{title}\n")
    print("| " + " | ".join(names) + " |")
    print("|" + " --- |" * len(names))
    for row in listed:
        print("| " + " | ".join(cell_of(value) for value in row.values()) + " |")


def cell_of(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_the_rows(rows: list[object], file: Path) -> None:
    with file.open("w", encoding="utf-8", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=[field.name for field in fields(rows[0])])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_the_judgements(judgements: list[Judgement]) -> None:
    print("\n재기 전에 정한 기준과 견주기\n")
    for judgement in judgements:
        verdict = "통과하지 못함"
        if judgement.is_passed:
            verdict = "통과"
        print(f"  {verdict}: {judgement.question} = {judgement.measured} (기준: {judgement.limit})")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="장면을 넘기는 세 방법의 기록을 표로 줄인다.")
    parser.add_argument("--folder", type=Path, required=True, help="measure_the_passing_of_pictures.py의 결과 폴더")
    return parser.parse_args()


def main() -> None:
    folder = parsed_arguments().folder
    summary = summary_of(folder)
    judgements = judgements_of(summary)
    print_the_table("지연: 1초에 30장", summary.latencies)
    print_the_table("지연: 코어마다 다른 프로세스가 도는 동안", summary.latencies_on_a_busy_computer)
    print_the_table("처리량: 쉬지 않고", summary.throughputs)
    print_the_table("느린 읽는 쪽: 장면마다 100ms", summary.slow_receivers)
    print_the_judgements(judgements)
    write_the_rows(summary.latencies, folder / "latency.csv")
    write_the_rows(summary.latencies_on_a_busy_computer, folder / "latency_on_a_busy_computer.csv")
    write_the_rows(summary.throughputs, folder / "throughput.csv")
    write_the_rows(summary.slow_receivers, folder / "slow_receiver.csv")
    write_the_rows(judgements, folder / "judgements.csv")


if __name__ == "__main__":
    main()
