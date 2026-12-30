"""동작이 요구하는 마찰을 셈하는 것의 테스트. MuJoCo Playground가 없으면 건너뛴다."""

import csv
from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco_playground.robots.g1.sim")

from friction_a_motion_needs import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    GRAVITY,
    SMALLEST_SUPPORT,
    TrialOnAFloor,
    friction_needed,
    print_the_trials,
    save_the_rows,
    smoothed_over_time,
)

SECONDS_OF_A_FRAME = 0.02


def path_with(accelerations: tuple[float, float, float], frames: int = 100) -> numpy.ndarray:
    """그 가속도로 고르게 빨라지는 무게중심."""
    seconds = numpy.arange(frames)[:, None] * SECONDS_OF_A_FRAME
    return 0.5 * numpy.array(accelerations) * seconds**2


def test_a_standing_body_needs_no_friction() -> None:
    needed = friction_needed(numpy.tile([0.1, 0.2, 0.8], (80, 1)), SECONDS_OF_A_FRAME)
    numpy.testing.assert_allclose(needed, 0.0, atol=1e-9)


def test_a_body_pushed_sideways_needs_the_share_of_the_gravity() -> None:
    needed = friction_needed(path_with((3.0, 4.0, 0.0)), SECONDS_OF_A_FRAME)
    assert needed[50] == pytest.approx(5.0 / GRAVITY, rel=1e-3)


def test_a_body_that_rises_presses_harder_on_the_floor() -> None:
    rising = friction_needed(path_with((3.0, 0.0, 2.0)), SECONDS_OF_A_FRAME)
    assert rising[50] == pytest.approx(3.0 / (GRAVITY + 2.0), rel=1e-3)


def test_a_body_in_the_air_is_left_out() -> None:
    falling = friction_needed(path_with((3.0, 0.0, -GRAVITY * (1.0 - SMALLEST_SUPPORT / 2))), SECONDS_OF_A_FRAME)
    numpy.testing.assert_array_equal(falling, 0.0)


def test_the_first_and_the_last_frames_are_not_judged() -> None:
    needed = friction_needed(path_with((3.0, 0.0, 0.0)), SECONDS_OF_A_FRAME)
    assert needed[0] == 0.0
    assert needed[-1] == 0.0


def test_smoothing_keeps_the_number_of_frames_and_a_constant() -> None:
    values = numpy.tile([1.0, -2.0, 3.0], (40, 1))
    numpy.testing.assert_allclose(smoothed_over_time(values, 13), values)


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
