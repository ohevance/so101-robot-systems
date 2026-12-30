"""장면을 넘기는 세 방법을 두 프로세스로 짧게 돌려, 온전한 장면이 차례대로 가는지 본다. 빌드하지 않았으면 건너뛴다."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from measure_the_passing_of_pictures import (
    HEAD_OF_THE_TABLE_OF_RUNS,
    WAYS,
    PartOfTheMeasurement,
    RunToDo,
    SizeOfAPicture,
    path_of_the_program,
    row_of_a_process,
    times_of_both_processes,
)
from summary_of_the_passing_of_pictures import RunDone, run_in
from the_ring_was_built import REASON_TO_SKIP, may_skip_the_ring

pytestmark = pytest.mark.skipif(may_skip_the_ring(), reason=REASON_TO_SKIP)

SMALL_SIZE = SizeOfAPicture(height=48, width=64)
SHORT_AND_STEADY = PartOfTheMeasurement(
    name="short",
    sizes=(SMALL_SIZE,),
    rounds=1,
    pictures_in_a_run=30,
    pictures_per_second=200,
    time_the_receiver_holds_a_picture_ms=0,
    busy_processes_for_each_core=0,
)
SHORT_WITH_A_SLOW_RECEIVER = replace(SHORT_AND_STEADY, name="slow", time_the_receiver_holds_a_picture_ms=20)


def reports_of(run: RunToDo, folder: Path) -> dict[str, RunDone]:
    reports = {}
    for role, times in times_of_both_processes(run, path_of_the_program(), folder).items():
        row = [str(value) for value in row_of_a_process(run, role, times)]
        reports[role] = run_in(dict(zip(HEAD_OF_THE_TABLE_OF_RUNS, row, strict=True)), folder)
    return reports


@pytest.mark.parametrize("way", WAYS)
def test_whole_pictures_arrive_in_order(way: str, tmp_path: Path) -> None:
    reports = reports_of(RunToDo(SHORT_AND_STEADY, 0, way, SMALL_SIZE), tmp_path)
    received = reports["receive"].columns
    assert len(reports["send"].columns["number"]) == 30
    assert len(received["sequence"]) > 0
    assert numpy.all(numpy.diff(received["sequence"]) > 0)
    assert numpy.all(received["pixels_of_another_color"] == 0)
    assert numpy.all(received["time_until_it_may_read_ns"] <= received["time_until_it_has_read_ns"])


@pytest.mark.parametrize("way", ["borrowing", "copying"])
def test_a_slow_receiver_skips_pictures_of_the_ring(way: str, tmp_path: Path) -> None:
    reports = reports_of(RunToDo(SHORT_WITH_A_SLOW_RECEIVER, 0, way, SMALL_SIZE), tmp_path)
    assert numpy.all(reports["send"].columns["is_handed_over"] == 1)
    assert len(reports["receive"].columns["sequence"]) < 30


def test_a_slow_receiver_gets_every_picture_of_the_socket(tmp_path: Path) -> None:
    reports = reports_of(RunToDo(SHORT_WITH_A_SLOW_RECEIVER, 0, "socket", SMALL_SIZE), tmp_path)
    assert list(reports["receive"].columns["sequence"]) == list(range(1, 31))
