"""세 방법을 잰 기록을 줄이는 부분과 기준의 판정. 손으로 쓴 작은 기록으로 시험한다."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
from measure_the_passing_of_pictures import (
    EVERY_PART,
    HEAD_OF_THE_TABLE_OF_RUNS,
    LATENCY,
    RunToDo,
    runs_of,
    times_in_the_line,
    ways_in_the_order_of,
)
from summary_of_the_passing_of_pictures import (
    LONGEST_HANDOVER_MS,
    Judgement,
    Summary,
    judgements_of,
    summary_of,
)

MILLISECOND = 1_000_000


def write_the_table(file: Path, head: list[str], rows: list[list[object]]) -> None:
    with file.open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(head)
        writer.writerows(rows)


def write_a_run(run: RunToDo, folder: Path) -> list[list[object]]:
    """보낸 장면 셋, 받은 장면 셋. 읽을 수 있기까지 0.1, 0.2, 0.3ms이고 다 읽기까지 1ms가 더 걸린다."""
    write_the_table(
        folder / run.report_name("send"),
        ["number", "is_handed_over", "lateness_of_the_camera_ns", "time_to_hand_over_ns"],
        [[number, 1, 0, MILLISECOND] for number in (1, 2, 3)],
    )
    write_the_table(
        folder / run.report_name("receive"),
        ["sequence", "time_until_it_may_read_ns", "time_until_it_has_read_ns", "pixels_of_another_color"],
        [[number, number * MILLISECOND // 10, number * MILLISECOND // 10 + MILLISECOND, 0] for number in (1, 2, 3)],
    )
    rows = []
    for role in ("send", "receive"):
        rows.append(
            [
                run.part.name,
                run.number_of_the_round,
                run.way,
                run.size.height,
                run.size.width,
                role,
                2_000 * MILLISECOND,
                2_000 * MILLISECOND,
                6 * MILLISECOND,
                run.report_name(role),
            ]
        )
    return rows


@pytest.fixture
def folder_of_a_measurement(tmp_path: Path) -> Path:
    rows = []
    for part in EVERY_PART:
        for run in runs_of(part):
            rows.extend(write_a_run(run, tmp_path))
    write_the_table(tmp_path / "runs.csv", list(HEAD_OF_THE_TABLE_OF_RUNS), rows)
    return tmp_path


def test_every_round_starts_with_another_way() -> None:
    assert ways_in_the_order_of(0) == ["borrowing", "copying", "socket"]
    assert ways_in_the_order_of(1) == ["copying", "socket", "borrowing"]
    assert ways_in_the_order_of(3) == ways_in_the_order_of(0)


def test_every_size_and_way_runs_in_every_round() -> None:
    part = replace(LATENCY, rounds=2)
    runs = runs_of(part)
    assert len(runs) == 18
    assert len({run.report_name("send") for run in runs}) == 18


def test_the_line_of_a_process_is_read_by_the_names() -> None:
    times = times_in_the_line("raw_clock_ns=10 ordinary_clock_ns=11 processor_ns=7\n")
    assert (times.raw_clock_ns, times.ordinary_clock_ns, times.processor_ns) == (10, 11, 7)


def test_rounds_of_the_same_condition_are_put_together(folder_of_a_measurement: Path) -> None:
    latency = summary_of(folder_of_a_measurement).latencies[0]
    assert (latency.way, latency.height) == ("borrowing", 480)
    assert latency.pictures_sent == 12
    assert latency.pictures_received == 12
    assert latency.until_it_may_read_p50_ms == pytest.approx(0.2)
    assert latency.until_it_has_read_longest_ms == pytest.approx(1.3)
    # 두 프로세스가 판마다 6ms씩, 네 판이면 48ms이고 받은 장면은 12장이다.
    assert latency.processor_time_for_a_picture_ms == pytest.approx(4.0)


def test_a_new_round_starting_at_one_is_not_out_of_order(folder_of_a_measurement: Path) -> None:
    for latency in summary_of(folder_of_a_measurement).latencies:
        assert latency.pictures_out_of_order == 0


def test_throughput_counts_the_pictures_that_arrived(folder_of_a_measurement: Path) -> None:
    throughput = summary_of(folder_of_a_measurement).throughputs[-1]
    assert (throughput.way, throughput.height) == ("socket", 1080)
    # 받은 12장을 보내는 쪽의 8초(판마다 2초)로 나눈다. 장면 하나는 1920 x 1080 x 3 = 6,220,800바이트다.
    assert throughput.pictures_received_in_a_second == pytest.approx(1.5)
    assert throughput.gigabytes_read_in_a_second == pytest.approx(0.0093312)


def judgement_about(words: str, judgements: list[Judgement]) -> Judgement:
    found = [judgement for judgement in judgements if words in judgement.question]
    assert len(found) == 1
    return found[0]


def with_the_borrowing_latency(summary: Summary, height: int, **changes: float) -> Summary:
    latencies = []
    for latency in summary.latencies:
        if latency.way == "borrowing" and latency.height == height:
            latencies.append(replace(latency, **changes))
        else:
            latencies.append(latency)
    return replace(summary, latencies=latencies)


def test_the_handover_may_take_one_percent_of_the_period(folder_of_a_measurement: Path) -> None:
    summary = summary_of(folder_of_a_measurement)
    at_the_limit = with_the_borrowing_latency(summary, 1080, until_it_may_read_p99_ms=LONGEST_HANDOVER_MS)
    above_the_limit = with_the_borrowing_latency(summary, 1080, until_it_may_read_p99_ms=LONGEST_HANDOVER_MS + 0.001)
    assert judgement_about("p99", judgements_of(at_the_limit)).is_passed
    assert not judgement_about("p99", judgements_of(above_the_limit)).is_passed


def test_the_handover_may_grow_by_half(folder_of_a_measurement: Path) -> None:
    summary = with_the_borrowing_latency(summary_of(folder_of_a_measurement), 480, until_it_may_read_p50_ms=1.0)
    at_the_limit = with_the_borrowing_latency(summary, 1080, until_it_may_read_p50_ms=1.5)
    above_the_limit = with_the_borrowing_latency(summary, 1080, until_it_may_read_p50_ms=1.501)
    assert judgement_about("커지는 비율", judgements_of(at_the_limit)).is_passed
    assert not judgement_about("커지는 비율", judgements_of(above_the_limit)).is_passed


def test_borrowing_must_take_less_processor_time_than_both_others(folder_of_a_measurement: Path) -> None:
    summary = summary_of(folder_of_a_measurement)
    assert not judgement_about("CPU", judgements_of(summary)).is_passed
    less = with_the_borrowing_latency(summary, 1080, processor_time_for_a_picture_ms=3.9)
    assert judgement_about("CPU", judgements_of(less)).is_passed


def test_one_torn_picture_fails_the_judgement(folder_of_a_measurement: Path) -> None:
    summary = summary_of(folder_of_a_measurement)
    assert judgement_about("찢어진", judgements_of(summary)).is_passed
    torn = with_the_borrowing_latency(summary, 480, torn_pictures=1)
    assert not judgement_about("찢어진", judgements_of(torn)).is_passed


def test_only_the_ways_through_the_ring_must_keep_the_camera_on_time(folder_of_a_measurement: Path) -> None:
    summary = summary_of(folder_of_a_measurement)
    late_rows = {}
    for late_way in ("copying", "socket"):
        rows = []
        for row in summary.slow_receivers:
            if row.way == late_way:
                rows.append(replace(row, pictures_a_period_late_or_more=1))
            else:
                rows.append(row)
        late_rows[late_way] = replace(summary, slow_receivers=rows)
    assert not judgement_about("받는 쪽이 느릴 때", judgements_of(late_rows["copying"])).is_passed
    assert judgement_about("받는 쪽이 느릴 때", judgements_of(late_rows["socket"])).is_passed
