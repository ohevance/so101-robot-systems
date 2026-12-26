"""하나씩 바꾼 SAC의 학습이 어떻게 배웠는지를 읽는 도구의 테스트.

보는 파일: reinforcement_learning/look_inside_the_sac_trainings_of_the_variants.py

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

import look_inside_the_sac_trainings_of_the_variants as inside  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from count_the_excursions_of_the_error import (  # noqa: E402
    COLUMN_OF_THE_ACTION_VALUE,
    COLUMN_OF_THE_ERROR,
    COLUMN_OF_THE_SUM_OF_REWARDS,
)

STEPS_OF_ONE_ROW = 2048


def rows_of_the_log(
    errors_cm: list[float], predictions: list[float], entropy_of_the_policy: float = -5.0
) -> list[dict[str, str]]:
    """오차와 행동 가치의 예측만 다르게 준 학습의 표."""
    rows = []
    for index, error_cm in enumerate(errors_cm):
        rows.append(
            {
                inside.COLUMN_OF_THE_STEPS: str((index + 1) * STEPS_OF_ONE_ROW),
                COLUMN_OF_THE_ERROR: str(error_cm),
                COLUMN_OF_THE_SUM_OF_REWARDS: "100.0",
                COLUMN_OF_THE_ACTION_VALUE: str(predictions[index]),
                inside.COLUMN_OF_THE_ENTROPY_COEFFICIENT: "0.005",
                inside.COLUMN_OF_THE_ENTROPY_OF_THE_POLICY: str(entropy_of_the_policy),
            }
        )
    return rows


def row_of_the_evaluation(distance_cm: float) -> dict[str, str]:
    return {inside.COLUMN_OF_THE_DISTANCE_AT_THE_END: str(distance_cm)}


def test_the_most_possible_sum_of_rewards_follows_the_discount() -> None:
    assert inside.most_possible_sum_of_rewards(0.99) == pytest.approx(50.0)
    assert inside.most_possible_sum_of_rewards(0.9) == pytest.approx(5.0)
    assert inside.most_possible_sum_of_rewards(0.999) == pytest.approx(500.0)


def test_the_excursions_and_the_share_of_the_rows_inside_them_are_counted() -> None:
    # 5cm 아래로 내려온 뒤에 두 번 튄다. 첫 구간은 두 줄(12, 11)이고 돌아온다.
    # 둘째 구간은 한 줄(15)이고, 돌아오기 전에 표가 끝난다.
    errors_cm = [20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 15.0]
    reading = inside.inside_of_the_training(
        rows_of_the_log(errors_cm, [10.0] * len(errors_cm)), [row_of_the_evaluation(1.0)], 0.99
    )
    assert reading.number_of_excursions == 2
    assert reading.number_of_excursions_that_did_not_come_back == 1
    assert reading.percent_of_rows_in_excursions == pytest.approx(30.0)
    assert reading.steps_of_the_longest_excursion == 2 * STEPS_OF_ONE_ROW


def test_a_training_that_never_jumps_has_no_excursion() -> None:
    errors_cm = [20.0, 9.0, 4.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    reading = inside.inside_of_the_training(
        rows_of_the_log(errors_cm, [10.0] * len(errors_cm)), [row_of_the_evaluation(1.0)], 0.99
    )
    assert reading.number_of_excursions == 0
    assert reading.percent_of_rows_in_excursions == pytest.approx(0.0)
    assert reading.steps_of_the_longest_excursion == 0


def test_the_prediction_is_divided_by_the_most_possible_value_of_that_discount() -> None:
    errors_cm = [2.0] * 12
    predictions = [10.0, 150.0] + [25.0] * 10
    reading = inside.inside_of_the_training(rows_of_the_log(errors_cm, predictions), [row_of_the_evaluation(1.0)], 0.99)
    assert reading.largest_prediction_over_the_most_possible == pytest.approx(3.0)
    assert reading.last_prediction_over_the_most_possible == pytest.approx(0.5)
    lower_discount = inside.inside_of_the_training(
        rows_of_the_log(errors_cm, predictions), [row_of_the_evaluation(1.0)], 0.9
    )
    assert lower_discount.last_prediction_over_the_most_possible == pytest.approx(5.0)


def test_an_impossible_prediction_is_counted_and_told_whether_it_is_inside_an_excursion() -> None:
    # 가장 큰 값은 50이다. 넘은 줄은 넷째(60, 튄 구간 안)와 여덟째(55, 튄 구간 밖)다.
    errors_cm = [20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    predictions = [10.0, 20.0, 30.0, 60.0, 40.0, 30.0, 30.0, 55.0, 30.0, 30.0]
    reading = inside.inside_of_the_training(rows_of_the_log(errors_cm, predictions), [row_of_the_evaluation(1.0)], 0.99)
    assert reading.number_of_rows_with_an_impossible_prediction == 2
    assert reading.number_of_those_rows_inside_excursions == 1
    assert reading.largest_prediction_over_the_most_possible == pytest.approx(1.2)


def test_a_large_prediction_is_not_called_impossible_while_the_entropy_is_above_zero() -> None:
    # 엔트로피가 0보다 크면 엔트로피의 덤만으로도 가장 큰 값을 넘을 수 있어, 받을 수 없는 예측으로 세지 않는다.
    reading = inside.inside_of_the_training(
        rows_of_the_log([2.0] * 12, [150.0] * 12, entropy_of_the_policy=3.0), [row_of_the_evaluation(1.0)], 0.99
    )
    assert reading.number_of_rows_with_an_impossible_prediction == 0
    assert reading.largest_prediction_over_the_most_possible == pytest.approx(0.0)
    assert reading.last_prediction_over_the_most_possible == pytest.approx(3.0)


def test_rows_before_the_first_update_do_not_count_as_predictions() -> None:
    errors_cm = [20.0] * 12
    predictions = [float("nan"), float("nan")] + [25.0] * 10
    reading = inside.inside_of_the_training(rows_of_the_log(errors_cm, predictions), [row_of_the_evaluation(1.0)], 0.99)
    assert reading.largest_prediction_over_the_most_possible == pytest.approx(0.5)


def test_the_large_misses_are_counted_above_five_centimeters() -> None:
    rows_of_the_evaluation = [row_of_the_evaluation(0.4), row_of_the_evaluation(5.0), row_of_the_evaluation(5.1)]
    reading = inside.inside_of_the_training(rows_of_the_log([2.0] * 12, [25.0] * 12), rows_of_the_evaluation, 0.99)
    assert reading.number_of_large_misses == 1


def test_the_discount_is_read_from_the_settings_and_is_the_default_without_them(tmp_path: Path) -> None:
    assert inside.discount_used_in(tmp_path) == pytest.approx(0.99)
    settings = {"SAC": {"changed": {"discount": {"default": 0.99, "value": 0.9}}, "values": {"discount": 0.9}}}
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    assert inside.discount_used_in(tmp_path) == pytest.approx(0.9)


def test_the_line_adds_the_counts_and_gives_the_middle_of_the_shares() -> None:
    calm = inside.inside_of_the_training(rows_of_the_log([2.0] * 10, [25.0] * 10), [row_of_the_evaluation(1.0)], 0.99)
    jumpy = inside.inside_of_the_training(
        rows_of_the_log([20.0, 4.0, 12.0, 11.0, 3.0, 2.0, 2.0, 2.0, 2.0, 15.0], [25.0] * 10),
        [row_of_the_evaluation(9.0)],
        0.99,
    )
    line = inside.line_of([calm, jumpy, calm])
    assert "튄 구간  2개(시드마다 0~2개)" in line
    assert "돌아오지 못한 구간 1개" in line
    assert "받을 수 없는 예측을 한 줄   0개(시드 0개, 튄 구간 안 0개)" in line
    assert "튄 구간에 든 학습 0.0(0.0~30.0)%" in line
    assert "크게 빗나간 목표 0(0~1)" in line
