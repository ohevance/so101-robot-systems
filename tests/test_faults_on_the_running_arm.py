"""고장을 내고 잰 것을 셈하는 부분의 테스트."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from faults_on_the_running_arm import (
    AnglesAtATime,
    RecordOfAFault,
    distance_the_hand_went_mm,
    text_of_the_faults,
    time_the_arm_stopped_ms,
    time_the_command_stopped_ms,
    write_the_faults,
)

MILLISECOND = 1_000_000
FAULT_AT_NS = 1_000 * MILLISECOND
RECORD = RecordOfAFault(
    number=1,
    fault="cable_is_pulled",
    seconds_after_the_policy_woke=1.2,
    time_to_stop_the_command_ms=90.0,
    time_to_stop_the_arm_ms=140.0,
    distance_the_hand_went_mm=12.0,
    time_to_notice_ms=110.0,
    time_to_be_ready_s=2.6,
    why="팔의 보고가 오지 않는다",
    finished_afterwards=True,
)


def series(*pairs: tuple[float, float]) -> list[AnglesAtATime]:
    """(시각 ms, 첫 관절의 각도 rad)들. 둘째 관절은 움직이지 않는다."""
    return [AnglesAtATime(round(time_ms * MILLISECOND), numpy.array([angle, 0.3])) for time_ms, angle in pairs]


def test_the_command_stopped_when_it_changed_for_the_last_time() -> None:
    commands = series((980, 0.10), (990, 0.12), (1010, 0.14), (1060, 0.15), (1070, 0.15), (1080, 0.15))
    assert time_the_command_stopped_ms(commands, FAULT_AT_NS) == pytest.approx(60.0)


def test_a_command_that_no_longer_changed_had_stopped_at_once() -> None:
    commands = series((980, 0.10), (990, 0.12), (1010, 0.12))
    assert time_the_command_stopped_ms(commands, FAULT_AT_NS) == 0.0


@pytest.mark.parametrize(("last_step", "stopped_ms"), [(0.0049, 100.0), (0.0051, 200.0)])
def test_an_arm_slower_than_the_limit_stands_still(last_step: float, stopped_ms: float) -> None:
    """0.1초에 0.005rad가 한계다(0.05rad/s)."""
    poses = series((900, 0.0), (1000, 0.1), (1100, 0.2), (1200, 0.2 + last_step), (1300, 0.2 + last_step))
    assert time_the_arm_stopped_ms(poses, FAULT_AT_NS) == pytest.approx(stopped_ms)


def test_every_joint_is_looked_at() -> None:
    poses = [
        AnglesAtATime(FAULT_AT_NS, numpy.array([0.0, 0.0])),
        AnglesAtATime(FAULT_AT_NS + 100 * MILLISECOND, numpy.array([0.0, -0.1])),
    ]
    assert time_the_arm_stopped_ms(poses, FAULT_AT_NS) == pytest.approx(100.0)


def test_the_distance_is_that_of_the_farthest_place_not_of_the_last() -> None:
    """앞으로 3cm 갔다가 2cm를 돌아왔다."""
    places = [numpy.array([0.20, 0.0, 0.1]), numpy.array([0.23, 0.0, 0.1]), numpy.array([0.21, 0.0, 0.1])]
    assert distance_the_hand_went_mm(places) == pytest.approx(30.0)


def test_the_summary_has_a_line_for_each_fault_and_the_judgment() -> None:
    slow = replace(
        RECORD, number=2, time_to_stop_the_command_ms=150.1, time_to_be_ready_s=None, finished_afterwards=False
    )
    text = text_of_the_faults([RECORD, slow], {"cable_is_pulled": "케이블이 빠짐", "policy_dies": "정책이 죽음"})
    assert "케이블이 빠짐 | 2 | 120/150 | 140/140 | 12/12 | 110/110 | 2.6/2.6 | 1/2" in text
    assert "정책이 죽음" not in text
    assert "명령이 150ms 안에 멈춤: 가장 긴 것 150ms [못 지킴]" in text
    assert "팔이 250ms 안에 멈춤: 가장 긴 것 140ms [지킴]" in text
    assert "되살아남: 1/2 [못 지킴]" in text


def test_a_fault_that_never_healed_is_left_empty_in_the_table(tmp_path: Path) -> None:
    write_the_faults(tmp_path / "faults.csv", [replace(RECORD, time_to_be_ready_s=None)])
    with (tmp_path / "faults.csv").open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert row["time_to_be_ready_s"] == ""
    assert row["fault"] == "cable_is_pulled"
