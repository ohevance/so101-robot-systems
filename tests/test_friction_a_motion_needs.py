"""시도를 바닥의 마찰로 나눠 세는 것의 테스트. MuJoCo Playground가 없으면 건너뛴다."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("mujoco_playground.robots.g1.sim")

from friction_a_motion_needs import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    TrialOnAFloor,
    print_the_trials,
    save_the_rows,
)


def test_the_trials_are_counted_by_their_floors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trials = [
        TrialOnAFloor("first", "61_01", 0, 0.35, reached_the_end=False, seconds=4.4),
        TrialOnAFloor("first", "61_01", 1, 0.40, reached_the_end=True, seconds=18.6),
        TrialOnAFloor("first", "61_01", 2, 0.90, reached_the_end=True, seconds=18.6),
    ]
    print_the_trials(trials)
    words = capsys.readouterr().out
    assert "끝까지 1 / 2" in words
    assert "끝까지 1 / 1" in words
    save_the_rows(trials, tmp_path / "trials.csv")
    with (tmp_path / "trials.csv").open(encoding="utf-8") as file:
        assert [row["reached_the_end"] for row in csv.DictReader(file)] == ["False", "True", "True"]
