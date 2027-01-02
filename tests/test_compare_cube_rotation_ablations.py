"""손의 과제에서 하나만 바꿔서 학습한 정책을 바꾸지 않은 정책과 맞게 비교하는지 확인한다. 로봇 모델이 없어도 실행할 수
있다."""

import csv
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("matplotlib")

REPOSITORY_DIRECTORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "reinforcement_learning"))

import compare_cube_rotation_ablations  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from compare_cube_rotation_ablations import (  # noqa: E402  위와 같은 이유다.
    BASELINE_VARIANT,
    COMPARISON_FIGURE_NAME,
    COMPARISON_TABLE_NAME,
    find_first_passing_million_steps,
    load_variant_results,
    make_comparison_row,
)
from evaluate_cube_rotation_policies import (  # noqa: E402  위와 같은 이유다.
    CONDITION_FINER_PHYSICS,
    CONDITION_NOMINAL,
    CONDITION_RANDOMIZED,
    RESULTS_TABLE_NAME,
)
from train_cube_rotation_with_ppo import TRAINING_LOG_NAME  # noqa: E402  위와 같은 이유다.

CONDITIONS = (CONDITION_NOMINAL, CONDITION_FINER_PHYSICS, CONDITION_RANDOMIZED)


def make_log_entry(million_steps: int, revolutions: float, drop_rate: float) -> dict[str, str]:
    return {
        "environment_steps": str(million_steps * 1_000_000),
        "evaluation_median_revolutions": str(revolutions),
        "evaluation_drop_rate": str(drop_rate),
    }


def write_table(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(directory: Path, variant: str, seed_revolutions: list[float]) -> None:
    """학습 기록에 시드마다 두 시점을 적는다: 500만 스텝에서 마지막 바퀴 수의 절반, 1,000만 스텝에서 마지막 바퀴
    수."""
    rows = []
    for seed, revolutions in enumerate(seed_revolutions, start=1):
        name = f"{variant}_seed_{seed}"
        write_table(
            [make_log_entry(5, revolutions / 2, 0.0), make_log_entry(10, revolutions, 0.0)],
            directory / "policies" / name / TRAINING_LOG_NAME,
        )
        for condition in CONDITIONS:
            rows.append(
                {
                    "policy": name,
                    "condition": condition,
                    "median_revolutions": str(revolutions),
                    "drop_rate": str(0.01 * seed),
                    "meets_criteria": str(revolutions >= 2.0),
                }
            )
    write_table(rows, directory / RESULTS_TABLE_NAME)


def test_both_criteria_must_be_met_at_same_step() -> None:
    log = [
        make_log_entry(2, 2.5, 0.3),
        make_log_entry(4, 1.9, 0.0),
        make_log_entry(6, 2.0, 0.1),
        make_log_entry(8, 5.0, 0.0),
    ]
    assert find_first_passing_million_steps(log) == 6.0
    assert find_first_passing_million_steps(log[:2]) == float("inf")


def test_seeds_are_summarized_by_median_and_max_drop_rate(tmp_path: Path) -> None:
    write_results(tmp_path, "no_beat", [1.0, 3.0, 8.0])
    row = make_comparison_row("leap", "no_beat", load_variant_results(tmp_path, "no_beat"))
    assert (row.seed_count, row.passing_seed_count, row.median_revolutions) == (3, 2, 3.0)
    assert row.max_drop_rate == pytest.approx(0.03)
    # 시드 3개가 기준을 통과한 시점은 통과하지 못함, 1,000만 스텝, 500만 스텝이다. 중앙값은 1,000만 스텝이다.
    assert row.million_steps_to_criteria == 10.0
    assert load_variant_results(tmp_path, "no_penalty") is None


def test_final_policy_is_reported_separately_from_saved_policy(tmp_path: Path) -> None:
    """저장되지 못한 정책이어도, 학습을 마쳤을 때 얼마나 돌리고 떨어뜨렸는지는 표에 적힌다."""
    write_results(tmp_path, "no_penalty", [0.2, 0.1])
    # 학습 기록: 마지막에는 2바퀴를 넘게 돌리지만 20%와 30%를 떨어뜨린다. 저장된 정책은 학습 초반의 것이다.
    for seed, drop_rate in ((1, 0.2), (2, 0.3)):
        log = [make_log_entry(2, 0.1 * seed, 0.0), make_log_entry(30, 2.0 + seed, drop_rate)]
        write_table(log, tmp_path / "policies" / f"no_penalty_seed_{seed}" / TRAINING_LOG_NAME)
    row = make_comparison_row("leap", "no_penalty", load_variant_results(tmp_path, "no_penalty"))
    assert (row.median_revolutions, row.passing_seed_count) == (pytest.approx(0.15), 0)
    assert row.final_median_revolutions == 3.5
    assert row.final_max_drop_rate == pytest.approx(0.3)


def test_steps_to_criteria_are_empty_when_most_seeds_fail(tmp_path: Path) -> None:
    write_results(tmp_path, "read_speed", [0.1, 0.2, 3.0])
    assert (
        make_comparison_row(
            "allex", "read_speed", load_variant_results(tmp_path, "read_speed")
        ).million_steps_to_criteria
        is None
    )


def test_table_and_figure_are_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_results(tmp_path / "before" / "leap", BASELINE_VARIANT, [3.0, 5.0])
    write_results(tmp_path / "changed" / "leap", "no_curriculum", [1.0, 2.5])
    options = ["--baseline", tmp_path / "before", "--ablations", tmp_path / "changed", "--output", tmp_path / "output"]
    monkeypatch.setattr(sys, "argv", ["compare", *map(str, options)])
    compare_cube_rotation_ablations.main()
    with (tmp_path / "output" / COMPARISON_TABLE_NAME).open(encoding="utf-8") as file:
        methods = [row["variant"] for row in csv.DictReader(file)]
    assert methods == [BASELINE_VARIANT, "no_curriculum"]
    assert (tmp_path / "output" / COMPARISON_FIGURE_NAME).stat().st_size > 0
