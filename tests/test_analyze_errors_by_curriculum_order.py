"""커리큘럼에서 늦게 나온 목표의 오차를 따로 보는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/analyze_errors_by_curriculum_order.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import analyze_errors_by_curriculum_order as reading  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import so101_reach_environment  # noqa: E402  위와 같은 이유다.

MIN = numpy.asarray(so101_reach_environment.MIN_TARGET_POSITION)
MAX = numpy.asarray(so101_reach_environment.MAX_TARGET_POSITION)
CENTER_START = (MIN + MAX) / 2.0


def make_evaluation_row(target: numpy.ndarray, distance_cm: float) -> dict[str, str]:
    row = {reading.FINAL_ERROR_COLUMN: str(distance_cm)}
    for column, value in zip(reading.TARGET_POSITION_COLUMNS, target, strict=True):
        row[column] = str(float(value))
    return row


def test_start_needs_no_range_and_corner_needs_full_range() -> None:
    assert reading.compute_required_range_fraction(CENTER_START, CENTER_START) == pytest.approx(0.0)
    assert reading.compute_required_range_fraction(MAX, CENTER_START) == pytest.approx(1.0)
    assert reading.compute_required_range_fraction(MIN, CENTER_START) == pytest.approx(1.0)


def test_range_fraction_matches_environment_range() -> None:
    start = MIN + 0.3 * (MAX - MIN)
    target = MIN + numpy.array([0.9, 0.5, 0.2]) * (MAX - MIN)
    fraction = reading.compute_required_range_fraction(target, start)
    min_position, max_position = so101_reach_environment.compute_target_range(start, fraction)
    assert numpy.all(target >= min_position - 1e-12)
    assert numpy.all(target <= max_position + 1e-12)
    smaller_min, smaller_max = so101_reach_environment.compute_target_range(start, fraction * 0.99)
    is_inside_smaller_range = numpy.all(target >= smaller_min) and numpy.all(target <= smaller_max)
    assert not is_inside_smaller_range


def test_boundary_value_belongs_to_upper_group() -> None:
    assert reading.find_group_index(0.0) == 0
    assert reading.find_group_index(0.49) == 0
    assert reading.find_group_index(0.5) == 1
    assert reading.find_group_index(0.9) == 3
    assert reading.find_group_index(1.0) == 3


def test_errors_are_collected_by_group() -> None:
    near_target = CENTER_START + 0.1 * (MAX - CENTER_START)
    rows = [make_evaluation_row(near_target, 0.3), make_evaluation_row(MAX, 4.0)]
    errors_cm = reading.group_errors(rows, CENTER_START)
    assert errors_cm[0] == [0.3]
    assert errors_cm[3] == [4.0]
    assert "기준을 넘은 목표   1개" in reading.format_group(3, errors_cm[3])
    assert "목표 없음" in reading.format_group(1, errors_cm[1])
