"""보행 학습의 기록을 읽는 함수와 판정을 작은 가짜 기록으로 확인한다."""

from pathlib import Path

import pytest
from locomotion_runs import (
    NAME_OF_THE_VELOCITY_ERROR,
    judgment_of,
    mean_at_the_end,
    names_of_the_trainings,
    percent_of_falls,
    read_the_run,
    values_of_each_iteration,
)

SCORE_WITH_A_FALL = """[INFO]: 1024 episodes, mean reward 38.943, mean duration 19.675 s
[INFO]:   time_out: 97.07%
[INFO]:   base_contact: 2.93%
"""
SCORE_WITHOUT_A_FALL = """[INFO]: 1024 episodes, mean reward 38.943, mean duration 20.000 s
[INFO]:   time_out: 100.00%
"""
SETTINGS_OF_THE_ENVIRONMENT = """rewards:
  base_height_l2:
    func: isaaclab.envs.mdp.rewards:base_height_l2
    params:
      target_height: 0.32
    weight: -30.0
  feet_air_time:
    weight: 0.25
"""


def write_a_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def console_with_the_errors(errors: list[float]) -> str:
    text = "a line before the training\n"
    for iteration, error in enumerate(errors):
        text += f"\x1b[1m Learning iteration {iteration}/{len(errors)} \x1b[0m\n"
        text += f"   {NAME_OF_THE_VELOCITY_ERROR}: {error:.4f}\n"
    return text


def write_a_run(folder: Path, name: str, errors: list[float], score: str) -> None:
    training = folder / f"{name}_train"
    write_a_file(training / "console.txt", console_with_the_errors(errors))
    write_a_file(training / "command.txt", "isaaclab train --task Isaac-Velocity-Flat-UnitreeGo2 --seed 1\n")
    write_a_file(training / "params" / "agent.yaml", "seed: 1\nmax_iterations: 60\n")
    write_a_file(training / "params" / "env.yaml", SETTINGS_OF_THE_ENVIRONMENT)
    write_a_file(folder / f"{name}_score_without_pushes" / "console.txt", score)


def test_the_values_are_read_iteration_by_iteration(tmp_path: Path) -> None:
    write_a_file(tmp_path / "console.txt", console_with_the_errors([0.8, 0.5]))
    values = values_of_each_iteration(tmp_path)
    assert values[0][NAME_OF_THE_VELOCITY_ERROR] == pytest.approx(0.8)
    assert values[1][NAME_OF_THE_VELOCITY_ERROR] == pytest.approx(0.5)


def test_the_mean_is_taken_over_the_last_fifty_iterations(tmp_path: Path) -> None:
    write_a_file(tmp_path / "console.txt", console_with_the_errors([0.9] * 10 + [0.1] * 50))
    assert mean_at_the_end(values_of_each_iteration(tmp_path), NAME_OF_THE_VELOCITY_ERROR) == pytest.approx(0.1)


def test_there_is_no_mean_of_a_value_that_was_never_printed(tmp_path: Path) -> None:
    write_a_file(tmp_path / "console.txt", console_with_the_errors([0.9]))
    assert mean_at_the_end(values_of_each_iteration(tmp_path), "Metrics/success_rate") is None


def test_the_falls_are_read_and_no_line_of_falls_means_zero(tmp_path: Path) -> None:
    write_a_file(tmp_path / "with" / "console.txt", SCORE_WITH_A_FALL)
    write_a_file(tmp_path / "without" / "console.txt", SCORE_WITHOUT_A_FALL)
    write_a_file(tmp_path / "broken" / "console.txt", "the run stopped before the score\n")
    assert percent_of_falls(tmp_path / "with") == pytest.approx(2.93)
    assert percent_of_falls(tmp_path / "without") == 0.0
    assert percent_of_falls(tmp_path / "broken") is None
    assert percent_of_falls(tmp_path / "missing") is None


@pytest.mark.parametrize(
    ("falls", "error", "walks"),
    [(5.0, 0.25, "yes"), (5.1, 0.1, "no"), (0.0, 0.7, "no"), (None, 0.1, "unknown"), (0.0, None, "unknown")],
)
def test_both_conditions_are_needed_to_walk(falls: float | None, error: float | None, walks: str) -> None:
    assert judgment_of(falls, error) == walks


def test_a_run_is_read_with_its_settings_and_its_judgment(tmp_path: Path) -> None:
    write_a_run(tmp_path, "lower", [0.2] * 60, SCORE_WITH_A_FALL)
    run = read_the_run(tmp_path, "lower")
    assert (run.task, run.seed, run.iterations) == ("Isaac-Velocity-Flat-UnitreeGo2", "1", "60")
    assert (run.target_height, run.weight_of_the_height) == ("0.32", "-30.0")
    assert run.falls_with_pushes is None
    assert run.walks == "yes"


def test_a_policy_that_only_stands_still_does_not_walk(tmp_path: Path) -> None:
    write_a_run(tmp_path, "still", [0.75] * 60, SCORE_WITHOUT_A_FALL)
    assert read_the_run(tmp_path, "still").walks == "no"


def test_only_the_folders_of_the_trainings_are_named(tmp_path: Path) -> None:
    write_a_run(tmp_path, "go2", [0.2], SCORE_WITH_A_FALL)
    assert names_of_the_trainings(tmp_path) == ["go2"]
