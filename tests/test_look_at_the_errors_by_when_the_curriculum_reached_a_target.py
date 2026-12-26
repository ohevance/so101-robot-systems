"""커리큘럼이 늦게 보여 준 목표의 오차를 따로 보는 도구의 테스트.

보는 파일: reinforcement_learning/look_at_the_errors_by_when_the_curriculum_reached_a_target.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import look_at_the_errors_by_when_the_curriculum_reached_a_target as reading  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import so101_reach_environment  # noqa: E402  위와 같은 이유다.

LOWEST = numpy.asarray(so101_reach_environment.LOWEST_POSITION_OF_A_TARGET)
HIGHEST = numpy.asarray(so101_reach_environment.HIGHEST_POSITION_OF_A_TARGET)
START_IN_THE_MIDDLE = (LOWEST + HIGHEST) / 2.0


def row_of_the_evaluation(target: numpy.ndarray, distance_cm: float) -> dict[str, str]:
    row = {reading.COLUMN_OF_THE_DISTANCE_AT_THE_END: str(distance_cm)}
    for column, value in zip(reading.COLUMNS_OF_THE_POSITION_OF_A_TARGET, target, strict=True):
        row[column] = str(float(value))
    return row


def test_the_start_itself_needs_no_range_and_a_corner_needs_all_of_it() -> None:
    assert reading.share_of_the_range_needed_for(START_IN_THE_MIDDLE, START_IN_THE_MIDDLE) == pytest.approx(0.0)
    assert reading.share_of_the_range_needed_for(HIGHEST, START_IN_THE_MIDDLE) == pytest.approx(1.0)
    assert reading.share_of_the_range_needed_for(LOWEST, START_IN_THE_MIDDLE) == pytest.approx(1.0)


def test_the_share_agrees_with_the_range_the_environment_makes() -> None:
    start = LOWEST + 0.3 * (HIGHEST - LOWEST)
    target = LOWEST + numpy.array([0.9, 0.5, 0.2]) * (HIGHEST - LOWEST)
    share = reading.share_of_the_range_needed_for(target, start)
    lowest, highest = so101_reach_environment.range_of_the_targets_around(start, share)
    assert numpy.all(target >= lowest - 1e-12)
    assert numpy.all(target <= highest + 1e-12)
    smaller_lowest, smaller_highest = so101_reach_environment.range_of_the_targets_around(start, share * 0.99)
    is_inside_the_smaller_range = numpy.all(target >= smaller_lowest) and numpy.all(target <= smaller_highest)
    assert not is_inside_the_smaller_range


def test_an_edge_belongs_to_the_group_above_it() -> None:
    assert reading.number_of_the_group_of(0.0) == 0
    assert reading.number_of_the_group_of(0.49) == 0
    assert reading.number_of_the_group_of(0.5) == 1
    assert reading.number_of_the_group_of(0.9) == 3
    assert reading.number_of_the_group_of(1.0) == 3


def test_the_errors_are_collected_by_group() -> None:
    near_target = START_IN_THE_MIDDLE + 0.1 * (HIGHEST - START_IN_THE_MIDDLE)
    rows = [row_of_the_evaluation(near_target, 0.3), row_of_the_evaluation(HIGHEST, 4.0)]
    errors = reading.errors_by_group(rows, START_IN_THE_MIDDLE)
    assert errors[0] == [0.3]
    assert errors[3] == [4.0]
    assert "기준 밖   1개" in reading.text_of_the_group(3, errors[3])
    assert "목표 없음" in reading.text_of_the_group(1, errors[1])
