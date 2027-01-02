"""설정을 하나씩 바꾼 PPO의 학습 과정을 요약하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/analyze_ppo_variant_trainings.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import analyze_ppo_variant_trainings as analysis  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.


def make_log_row(
    change: float, clipped_fractions: float, deviation: float, steps: int = 2048, evaluation_error: str = "9.0"
) -> dict[str, str]:
    return {
        analysis.POLICY_CHANGE_COLUMN: str(change),
        analysis.CLIPPED_FRACTION_COLUMN: str(clipped_fractions),
        analysis.STANDARD_DEVIATION_COLUMN: str(deviation),
        analysis.STEPS_COLUMN: str(steps),
        analysis.EVALUATION_ERROR_COLUMN: evaluation_error,
    }


def make_evaluation_row(distance_cm: float, speed: float) -> dict[str, str]:
    return {
        analysis.FINAL_ERROR_COLUMN: str(distance_cm),
        analysis.LAST_SECOND_SPEED_COLUMN: str(speed),
    }


def test_policy_change_and_clipped_fraction_use_first_half_only() -> None:
    log_rows = [
        make_log_row(0.010, 0.20, 1.0),
        make_log_row(0.030, 0.40, 0.8),
        make_log_row(9.000, 0.99, 0.5),
        make_log_row(9.000, 0.99, 0.3),
    ]
    reading = analysis.analyze_training(log_rows, [make_evaluation_row(0.4, 0.0)])
    assert reading.policy_change == pytest.approx(0.020)
    assert reading.clipped_fraction == pytest.approx(0.30)
    assert reading.final_standard_deviation == pytest.approx(0.3)


def test_moving_targets_and_large_misses_are_counted() -> None:
    evaluation_rows = [
        make_evaluation_row(0.4, 0.0),
        make_evaluation_row(0.4, 1.5),
        make_evaluation_row(5.0, 0.0),
        make_evaluation_row(5.1, 2.0),
    ]
    reading = analysis.analyze_training([make_log_row(0.01, 0.2, 0.3)] * 2, evaluation_rows)
    assert reading.moving_target_count == 2
    assert reading.large_miss_count == 1


def test_early_stage_uses_last_evaluation_before_its_step_limit() -> None:
    early = analysis.EARLY_STAGE_STEPS
    log_rows = [
        make_log_row(0.01, 0.2, 0.9, steps=early - 4096, evaluation_error="5.0"),
        make_log_row(0.01, 0.2, 0.7, steps=early - 2048, evaluation_error=""),
        make_log_row(0.01, 0.2, 0.6, steps=early, evaluation_error="3.0"),
        make_log_row(0.01, 0.2, 0.2, steps=early + 2048, evaluation_error="1.0"),
    ]
    reading = analysis.analyze_training(log_rows, [make_evaluation_row(0.4, 0.0)])
    assert reading.early_standard_deviation == pytest.approx(0.6)
    assert reading.early_error_cm == pytest.approx(3.0)
    assert reading.final_standard_deviation == pytest.approx(0.2)


def test_summary_line_shows_median_and_range() -> None:
    readings = [
        analysis.TrainingAnalysis(0.01, 0.20, 0.30, 0.40, 0.8, 4, 0),
        analysis.TrainingAnalysis(0.02, 0.25, 0.28, 0.42, 0.9, 52, 1),
        analysis.TrainingAnalysis(0.03, 0.30, 0.29, 0.44, 1.0, 22, 0),
    ]
    line = analysis.format_analysis(readings)
    assert "정책이 바뀐 크기 0.0200(0.0100~0.0300)" in line
    assert "학습 초반의 표준편차 0.42(0.40~0.44)" in line
    assert "학습 초반의 오차 0.90(0.80~1.00) cm" in line
    assert "계속 움직인 목표 22(4~52)" in line
    assert "크게 빗나간 목표 0(0~1)" in line
