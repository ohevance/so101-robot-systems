"""설정을 하나씩 바꾼 SAC의 학습 과정을 요약하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/analyze_sac_variant_trainings.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import analyze_sac_variant_trainings as analysis  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from count_error_excursions import (  # noqa: E402
    ACTION_VALUE_COLUMN,
    EPISODE_RETURN_COLUMN,
    ERROR_COLUMN,
)

STEPS_PER_ROW = 2048


def make_log_rows(
    errors_cm: list[float], predictions: list[float], policy_entropy: float = -5.0
) -> list[dict[str, str]]:
    """오차와 행동 가치의 예측만 다르게 준 학습 기록 표."""
    rows = []
    for index, error_cm in enumerate(errors_cm):
        rows.append(
            {
                analysis.STEPS_COLUMN: str((index + 1) * STEPS_PER_ROW),
                ERROR_COLUMN: str(error_cm),
                EPISODE_RETURN_COLUMN: "100.0",
                ACTION_VALUE_COLUMN: str(predictions[index]),
                analysis.ENTROPY_COEFFICIENT_COLUMN: "0.005",
                analysis.POLICY_ENTROPY_COLUMN: str(policy_entropy),
            }
        )
    return rows


def make_evaluation_row(distance_cm: float) -> dict[str, str]:
    return {analysis.FINAL_ERROR_COLUMN: str(distance_cm)}


def test_max_discounted_return_follows_discount() -> None:
    assert analysis.compute_max_discounted_return(0.99) == pytest.approx(50.0)
    assert analysis.compute_max_discounted_return(0.9) == pytest.approx(5.0)
    assert analysis.compute_max_discounted_return(0.999) == pytest.approx(500.0)


def test_excursions_and_their_row_fraction_are_counted() -> None:
    # 5cm 아래로 내려온 뒤에 두 번 튄다. 첫 구간은 두 줄(12, 11)이고 다시 줄어든다.
    # 두 번째 구간은 한 줄(15)이고, 다시 줄어들기 전에 표가 끝난다.
    errors_cm = [20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 15.0]
    reading = analysis.analyze_training(
        make_log_rows(errors_cm, [10.0] * len(errors_cm)), [make_evaluation_row(1.0)], 0.99
    )
    assert reading.excursion_count == 2
    assert reading.unrecovered_excursion_count == 1
    assert reading.excursion_row_percentage == pytest.approx(30.0)
    assert reading.max_excursion_steps == 2 * STEPS_PER_ROW


def test_stable_training_has_no_excursion() -> None:
    errors_cm = [20.0, 9.0, 4.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    reading = analysis.analyze_training(
        make_log_rows(errors_cm, [10.0] * len(errors_cm)), [make_evaluation_row(1.0)], 0.99
    )
    assert reading.excursion_count == 0
    assert reading.excursion_row_percentage == pytest.approx(0.0)
    assert reading.max_excursion_steps == 0


def test_prediction_is_divided_by_max_discounted_return() -> None:
    errors_cm = [2.0] * 12
    predictions = [10.0, 150.0] + [25.0] * 10
    reading = analysis.analyze_training(make_log_rows(errors_cm, predictions), [make_evaluation_row(1.0)], 0.99)
    assert reading.max_prediction_ratio == pytest.approx(3.0)
    assert reading.final_prediction_ratio == pytest.approx(0.5)
    lower_discount = analysis.analyze_training(make_log_rows(errors_cm, predictions), [make_evaluation_row(1.0)], 0.9)
    assert lower_discount.final_prediction_ratio == pytest.approx(5.0)


def test_impossible_predictions_are_counted_inside_and_outside_excursions() -> None:
    # 최댓값은 50이다. 넘은 줄은 네 번째(60, 튄 구간 안)와 여덟 번째(55, 튄 구간 밖)다.
    errors_cm = [20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    predictions = [10.0, 20.0, 30.0, 60.0, 40.0, 30.0, 30.0, 55.0, 30.0, 30.0]
    reading = analysis.analyze_training(make_log_rows(errors_cm, predictions), [make_evaluation_row(1.0)], 0.99)
    assert reading.impossible_row_count == 2
    assert reading.impossible_row_count_in_excursions == 1
    assert reading.max_prediction_ratio == pytest.approx(1.2)


def test_large_prediction_is_allowed_while_entropy_is_positive() -> None:
    # 엔트로피가 0보다 크면 엔트로피 항만으로도 최댓값을 넘을 수 있어서, 나올 수 없는 예측으로 세지 않는다.
    reading = analysis.analyze_training(
        make_log_rows([2.0] * 12, [150.0] * 12, policy_entropy=3.0), [make_evaluation_row(1.0)], 0.99
    )
    assert reading.impossible_row_count == 0
    assert reading.max_prediction_ratio == pytest.approx(0.0)
    assert reading.final_prediction_ratio == pytest.approx(3.0)


def test_rows_before_first_update_are_not_predictions() -> None:
    errors_cm = [20.0] * 12
    predictions = [float("nan"), float("nan")] + [25.0] * 10
    reading = analysis.analyze_training(make_log_rows(errors_cm, predictions), [make_evaluation_row(1.0)], 0.99)
    assert reading.max_prediction_ratio == pytest.approx(0.5)


def test_large_misses_are_counted_above_five_centimeters() -> None:
    evaluation_rows = [make_evaluation_row(0.4), make_evaluation_row(5.0), make_evaluation_row(5.1)]
    reading = analysis.analyze_training(make_log_rows([2.0] * 12, [25.0] * 12), evaluation_rows, 0.99)
    assert reading.large_miss_count == 1


def test_discount_is_read_from_settings_or_default(tmp_path: Path) -> None:
    assert analysis.read_discount(tmp_path) == pytest.approx(0.99)
    settings = {"SAC": {"changed": {"discount": {"default": 0.99, "value": 0.9}}, "values": {"discount": 0.9}}}
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    assert analysis.read_discount(tmp_path) == pytest.approx(0.9)


def test_summary_line_adds_counts_and_shows_median_fractions() -> None:
    calm = analysis.analyze_training(make_log_rows([2.0] * 10, [25.0] * 10), [make_evaluation_row(1.0)], 0.99)
    jumpy = analysis.analyze_training(
        make_log_rows([20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 15.0], [25.0] * 10),
        [make_evaluation_row(9.0)],
        0.99,
    )
    line = analysis.format_analysis([calm, jumpy, calm])
    assert "튄 구간  2개(시드마다 0~2개)" in line
    assert "줄어들지 않은 구간 1개" in line
    assert "나올 수 없는 예측   0개(시드 0개, 튄 구간 안 0개)" in line
    assert "튄 구간의 비율 0.0(0.0~30.0)%" in line
    assert "크게 빗나간 목표 0(0~1)" in line
