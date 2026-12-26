"""하나씩 바꾼 학습이 어떻게 배웠는지를 읽는 도구의 테스트.

보는 파일: reinforcement_learning/look_inside_the_trainings_of_the_variants.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import look_inside_the_trainings_of_the_variants as inside  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.


def row_of_the_log(
    change: float, clipped: float, deviation: float, steps: int = 2048, error_of_the_evaluation: str = "9.0"
) -> dict[str, str]:
    return {
        inside.COLUMN_OF_THE_CHANGE_OF_THE_POLICY: str(change),
        inside.COLUMN_OF_THE_CLIPPED_RATIOS: str(clipped),
        inside.COLUMN_OF_THE_STANDARD_DEVIATION: str(deviation),
        inside.COLUMN_OF_THE_STEPS: str(steps),
        inside.COLUMN_OF_THE_ERROR_OF_THE_EVALUATION: error_of_the_evaluation,
    }


def row_of_the_evaluation(distance_cm: float, speed: float) -> dict[str, str]:
    return {
        inside.COLUMN_OF_THE_DISTANCE_AT_THE_END: str(distance_cm),
        inside.COLUMN_OF_THE_SPEED_IN_THE_LAST_SECOND: str(speed),
    }


def test_the_change_and_the_clipped_share_are_read_from_the_first_half_only() -> None:
    rows_of_the_log = [
        row_of_the_log(0.010, 0.20, 1.0),
        row_of_the_log(0.030, 0.40, 0.8),
        row_of_the_log(9.000, 0.99, 0.5),
        row_of_the_log(9.000, 0.99, 0.3),
    ]
    reading = inside.inside_of_the_training(rows_of_the_log, [row_of_the_evaluation(0.4, 0.0)])
    assert reading.change_of_the_policy == pytest.approx(0.020)
    assert reading.fraction_of_clipped_ratios == pytest.approx(0.30)
    assert reading.standard_deviation_at_the_end == pytest.approx(0.3)


def test_the_targets_that_kept_moving_and_the_large_misses_are_counted() -> None:
    rows_of_the_evaluation = [
        row_of_the_evaluation(0.4, 0.0),
        row_of_the_evaluation(0.4, 1.5),
        row_of_the_evaluation(5.0, 0.0),
        row_of_the_evaluation(5.1, 2.0),
    ]
    reading = inside.inside_of_the_training([row_of_the_log(0.01, 0.2, 0.3)] * 2, rows_of_the_evaluation)
    assert reading.number_still_moving == 2
    assert reading.number_of_large_misses == 1


def test_the_early_look_takes_the_last_evaluation_up_to_its_steps() -> None:
    early = inside.STEPS_OF_THE_EARLY_LOOK
    rows_of_the_log = [
        row_of_the_log(0.01, 0.2, 0.9, steps=early - 4096, error_of_the_evaluation="5.0"),
        row_of_the_log(0.01, 0.2, 0.7, steps=early - 2048, error_of_the_evaluation=""),
        row_of_the_log(0.01, 0.2, 0.6, steps=early, error_of_the_evaluation="3.0"),
        row_of_the_log(0.01, 0.2, 0.2, steps=early + 2048, error_of_the_evaluation="1.0"),
    ]
    reading = inside.inside_of_the_training(rows_of_the_log, [row_of_the_evaluation(0.4, 0.0)])
    assert reading.standard_deviation_at_the_early_look == pytest.approx(0.6)
    assert reading.error_at_the_early_look == pytest.approx(3.0)
    assert reading.standard_deviation_at_the_end == pytest.approx(0.2)


def test_the_line_gives_the_middle_seed_and_the_range() -> None:
    readings = [
        inside.InsideOfOneTraining(0.01, 0.20, 0.30, 0.40, 0.8, 4, 0),
        inside.InsideOfOneTraining(0.02, 0.25, 0.28, 0.42, 0.9, 52, 1),
        inside.InsideOfOneTraining(0.03, 0.30, 0.29, 0.44, 1.0, 22, 0),
    ]
    line = inside.line_of(readings)
    assert "바뀐 크기 0.0200(0.0100~0.0300)" in line
    assert "이른 때의 표준편차 0.42(0.40~0.44)" in line
    assert "이른 때의 오차 0.90(0.80~1.00) cm" in line
    assert "계속 움직인 목표 22(4~52)" in line
    assert "크게 빗나간 목표 0(0~1)" in line
