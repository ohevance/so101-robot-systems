"""ROS 2로 도는 팔에서 잰 것을 판정하는 셈의 테스트. 기준의 바로 안쪽과 바로 바깥쪽을 한 쌍으로 본다."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest
from trials_on_the_running_arm import (
    RecordOfATrial,
    SummaryOfTimes,
    share_of_successes,
    shares_of_successes_by_place,
    summary_of,
    text_of_the_summary,
    verdict_on,
    write_the_records,
)

A_TRIAL = RecordOfATrial(
    number=1,
    number_of_the_place=1,
    forward=0.2,
    left=0.04,
    turn_in_degrees=5.0,
    is_success=True,
    seconds=3.4,
    highest_place_of_the_block=0.12,
    targets_followed=100,
    targets_refused=0,
    times_it_stopped_following=0,
    cycles=1000,
    late_cycles=0,
    longest_cycle_ms=10.4,
    reports_missed=0,
)
QUICK_PICTURES = SummaryOfTimes(number=100, median=12.0, percentile_99=33.3, longest=40.0)


def trials_with(failures_on_the_places: dict[int, int]) -> list[RecordOfATrial]:
    """다섯 자리에 20번씩. 자리마다 앞의 몇 번을 실패로 둔다."""
    trials = []
    for number_of_the_place in range(1, 6):
        failures = failures_on_the_places.get(number_of_the_place, 0)
        for i in range(20):
            trial = replace(
                A_TRIAL, number=len(trials) + 1, number_of_the_place=number_of_the_place, is_success=i >= failures
            )
            trials.append(trial)
    return trials


def test_85_of_100_are_enough_and_84_are_not() -> None:
    just_enough = trials_with({1: 5, 2: 5, 3: 5})
    one_too_few = trials_with({1: 5, 2: 5, 3: 5, 4: 1})
    assert share_of_successes(just_enough) == pytest.approx(0.85)
    assert verdict_on(just_enough, QUICK_PICTURES).enough_successes
    assert not verdict_on(one_too_few, QUICK_PICTURES).enough_successes


def test_14_of_20_on_one_place_are_enough_and_13_are_not() -> None:
    just_enough = trials_with({3: 6})
    one_too_few = trials_with({3: 7})
    assert shares_of_successes_by_place(just_enough)[3] == pytest.approx(0.70)
    assert verdict_on(just_enough, QUICK_PICTURES).enough_successes_on_every_place
    assert not verdict_on(one_too_few, QUICK_PICTURES).enough_successes_on_every_place


def test_a_picture_must_reach_the_motors_before_the_next_one_is_taken() -> None:
    trials = trials_with({})
    assert verdict_on(trials, QUICK_PICTURES).pictures_reach_the_motors_in_time
    a_little_slower = replace(QUICK_PICTURES, percentile_99=33.4)
    assert not verdict_on(trials, a_little_slower).pictures_reach_the_motors_in_time


def test_one_late_cycle_in_a_thousand_is_allowed() -> None:
    on_the_edge = [replace(A_TRIAL, cycles=2000, late_cycles=2)]
    one_too_many = [replace(A_TRIAL, cycles=2000, late_cycles=3)]
    assert verdict_on(on_the_edge, QUICK_PICTURES).cycles_are_on_time
    assert not verdict_on(one_too_many, QUICK_PICTURES).cycles_are_on_time


def test_the_verdict_passes_only_when_every_part_does() -> None:
    assert verdict_on(trials_with({}), QUICK_PICTURES).passes()
    assert not verdict_on(trials_with({}), replace(QUICK_PICTURES, percentile_99=50.0)).passes()


def test_the_summary_of_times() -> None:
    times = [float(number) for number in range(1, 101)]
    summary = summary_of(times)
    assert summary.number == 100
    assert summary.median == pytest.approx(50.5)
    assert summary.percentile_99 == pytest.approx(99.01)
    assert summary.longest == 100.0


def test_no_times_cannot_be_summed_up() -> None:
    with pytest.raises(ValueError, match="하나도 없습니다"):
        summary_of([])


def test_the_text_marks_what_was_kept_and_what_was_not() -> None:
    text = text_of_the_summary(trials_with({3: 7}), QUICK_PICTURES)
    assert "성공: 93/100 (93.0%) [지킴]" in text
    assert "자리마다 70% 이상: [못 지킴]" in text
    assert text.endswith("위의 네 가지: [못 지킴]\n")


def test_the_records_can_be_read_as_a_table(tmp_path: Path) -> None:
    file = tmp_path / "trials.csv"
    write_the_records(file, [A_TRIAL])
    with file.open(encoding="utf-8", newline="") as opened:
        rows = list(csv.DictReader(opened))
    assert len(rows) == 1
    assert rows[0]["number_of_the_place"] == "1"
    assert rows[0]["is_success"] == "True"
    assert rows[0]["longest_cycle_ms"] == "10.4"
