"""에피소드를 바닥의 마찰 계수에 따라 나눠서 세는지 확인한다. MuJoCo Playground가 없으면 건너뛴다."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("mujoco_playground.robots.g1.sim")

from analyze_motion_friction import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    FloorEpisode,
    print_completions_by_floor,
    save_rows_as_csv,
)


def test_completions_are_counted_by_floor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    episodes = [
        FloorEpisode("first", "61_01", 0, 0.35, is_completed=False, duration_s=4.4),
        FloorEpisode("first", "61_01", 1, 0.40, is_completed=True, duration_s=18.6),
        FloorEpisode("first", "61_01", 2, 0.90, is_completed=True, duration_s=18.6),
    ]
    print_completions_by_floor(episodes)
    printed_text = capsys.readouterr().out
    assert "끝까지 간 에피소드 1 / 2" in printed_text
    assert "끝까지 간 에피소드 1 / 1" in printed_text
    save_rows_as_csv(episodes, tmp_path / "trials.csv")
    with (tmp_path / "trials.csv").open(encoding="utf-8") as file:
        assert [row["is_completed"] for row in csv.DictReader(file)] == ["False", "True", "True"]
