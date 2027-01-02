"""보행 학습의 기록을 바르게 읽고 판정하는지, 작게 만든 가짜 기록으로 확인한다."""

from pathlib import Path

import pytest
from locomotion_runs import (
    VELOCITY_ERROR_METRIC,
    compute_final_mean,
    find_training_names,
    judge_walking,
    parse_iteration_values,
    read_fall_rate_percent,
    read_run,
)

SCORE_TEXT_WITH_FALL = """[INFO]: 1024 episodes, mean reward 38.943, mean duration 19.675 s
[INFO]:   time_out: 97.07%
[INFO]:   base_contact: 2.93%
"""
SCORE_TEXT_WITHOUT_FALL = """[INFO]: 1024 episodes, mean reward 38.943, mean duration 20.000 s
[INFO]:   time_out: 100.00%
"""
ENVIRONMENT_SETTINGS_TEXT = """rewards:
  base_height_l2:
    func: isaaclab.envs.mdp.rewards:base_height_l2
    params:
      target_height: 0.32
    weight: -30.0
  feet_air_time:
    weight: 0.25
"""


def write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_console_text(velocity_errors_mps: list[float]) -> str:
    text = "a line before the training\n"
    for iteration, velocity_error_mps in enumerate(velocity_errors_mps):
        text += f"\x1b[1m Learning iteration {iteration}/{len(velocity_errors_mps)} \x1b[0m\n"
        text += f"   {VELOCITY_ERROR_METRIC}: {velocity_error_mps:.4f}\n"
    return text


def write_run(runs_directory: Path, name: str, velocity_errors_mps: list[float], score: str) -> None:
    training_directory = runs_directory / f"{name}_train"
    write_file(training_directory / "console.txt", make_console_text(velocity_errors_mps))
    write_file(training_directory / "command.txt", "isaaclab train --task Isaac-Velocity-Flat-UnitreeGo2 --seed 1\n")
    write_file(training_directory / "params" / "agent.yaml", "seed: 1\nmax_iterations: 60\n")
    write_file(training_directory / "params" / "env.yaml", ENVIRONMENT_SETTINGS_TEXT)
    write_file(runs_directory / f"{name}_score_without_pushes" / "console.txt", score)


def test_metric_values_are_parsed_by_iteration(tmp_path: Path) -> None:
    write_file(tmp_path / "console.txt", make_console_text([0.8, 0.5]))
    values = parse_iteration_values(tmp_path)
    assert values[0][VELOCITY_ERROR_METRIC] == pytest.approx(0.8)
    assert values[1][VELOCITY_ERROR_METRIC] == pytest.approx(0.5)


def test_final_mean_uses_last_fifty_iterations(tmp_path: Path) -> None:
    write_file(tmp_path / "console.txt", make_console_text([0.9] * 10 + [0.1] * 50))
    assert compute_final_mean(parse_iteration_values(tmp_path), VELOCITY_ERROR_METRIC) == pytest.approx(0.1)


def test_final_mean_of_missing_metric_is_none(tmp_path: Path) -> None:
    write_file(tmp_path / "console.txt", make_console_text([0.9]))
    assert compute_final_mean(parse_iteration_values(tmp_path), "Metrics/success_rate") is None


def test_fall_rate_is_read_and_missing_line_means_zero(tmp_path: Path) -> None:
    write_file(tmp_path / "with" / "console.txt", SCORE_TEXT_WITH_FALL)
    write_file(tmp_path / "without" / "console.txt", SCORE_TEXT_WITHOUT_FALL)
    write_file(tmp_path / "broken" / "console.txt", "the run stopped before the score\n")
    assert read_fall_rate_percent(tmp_path / "with") == pytest.approx(2.93)
    assert read_fall_rate_percent(tmp_path / "without") == 0.0
    assert read_fall_rate_percent(tmp_path / "broken") is None
    assert read_fall_rate_percent(tmp_path / "missing") is None


@pytest.mark.parametrize(
    ("fall_rate_percent", "velocity_error_mps", "walking_verdict"),
    [(5.0, 0.25, "yes"), (5.1, 0.1, "no"), (0.0, 0.7, "no"), (None, 0.1, "unknown"), (0.0, None, "unknown")],
)
def test_walking_requires_both_criteria(
    fall_rate_percent: float | None, velocity_error_mps: float | None, walking_verdict: str
) -> None:
    assert judge_walking(fall_rate_percent, velocity_error_mps) == walking_verdict


def test_run_is_read_with_settings_and_judgment(tmp_path: Path) -> None:
    write_run(tmp_path, "lower", [0.2] * 60, SCORE_TEXT_WITH_FALL)
    run = read_run(tmp_path, "lower")
    assert (run.task, run.seed, run.iterations) == ("Isaac-Velocity-Flat-UnitreeGo2", "1", "60")
    assert (run.target_height, run.height_reward_weight) == ("0.32", "-30.0")
    assert run.fall_rate_with_pushes_percent is None
    assert run.walking_verdict == "yes"


def test_standing_policy_is_not_walking(tmp_path: Path) -> None:
    write_run(tmp_path, "still", [0.75] * 60, SCORE_TEXT_WITHOUT_FALL)
    assert read_run(tmp_path, "still").walking_verdict == "no"


def test_only_training_directories_are_listed(tmp_path: Path) -> None:
    write_run(tmp_path, "go2", [0.2], SCORE_TEXT_WITH_FALL)
    assert find_training_names(tmp_path) == ["go2"]
