"""설정을 하나씩 바꾼 학습을 기본값과 비교하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/compare_variants.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import math

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import compare_ppo_and_sac as readings  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import compare_variants as comparison  # noqa: E402  위와 같은 이유다.
import training_variants  # noqa: E402  위와 같은 이유다.

EVALUATION_STEPS = (100, 200, 300)


def make_result(mean_distance: float, first_arrival_step: int | None) -> readings.TrainingResult:
    """정한 스텝부터 평가가 기준을 통과하고, 학습을 마친 정책의 평균 오차가 정한 값인 결과."""
    evaluations = []
    for steps in EVALUATION_STEPS:
        distance = 9.0
        if first_arrival_step is not None and steps >= first_arrival_step:
            distance = 1.0
        evaluations.append(readings.TrainingEvaluation(steps, steps / 100.0, distance))
    return readings.TrainingResult(
        algorithm_name="PPO",
        device_name="cpu",
        seed=1,
        training_steps=EVALUATION_STEPS[-1],
        training_time_s=10.0,
        evaluations=evaluations,
        final_errors_cm=numpy.array([mean_distance]),
        success_count=1,
        stayed_count=1,
        moving_target_count=0,
    )


def make_setting_result(
    text: str, results: list[readings.TrainingResult], *, is_default: bool, failed_seed_count: int = 0
) -> comparison.ValueResults:
    return comparison.ValueResults(text, float(text), is_default, results, failed_seed_count, 0)


def make_task_result(name: str, *, is_default: bool) -> comparison.ValueResults:
    return comparison.ValueResults(name, 0.0, is_default, [make_result(0.4, 100)], 0, 0)


def test_only_separate_ranges_are_called_smaller_or_larger() -> None:
    default = [0.34, 0.37, 0.44]
    assert comparison.compare_with_default([0.20, 0.33], default) == "모두 작음"
    assert comparison.compare_with_default([0.45, 0.90], default) == "모두 큼"
    assert comparison.compare_with_default([0.20, 0.35], default) == "겹침"


def test_seed_that_never_passed_counts_as_latest() -> None:
    results = [make_result(1.0, 200), make_result(5.0, None)]
    value = make_setting_result("0.9", results, is_default=False)
    assert value.find_first_passing_steps() == [200.0, math.inf]
    assert "2개 가운데 1개만 통과" in comparison.format_first_steps(value.find_first_passing_steps())


def test_failed_seed_is_counted_but_not_averaged() -> None:
    default = make_setting_result("0.99", [make_result(0.4, 100)] * 3, is_default=True)
    value = make_setting_result("0.9", [make_result(1.0, 200)] * 2, is_default=False, failed_seed_count=1)
    line = comparison.format_table_row(value, default)
    assert "통과 2/3" in line
    assert "학습을 끝내지 못한 시드 1개" in line
    assert "오차 모두 큼" in line


def test_default_is_black_and_nearest_values_take_first_colors() -> None:
    results = [make_result(0.4, 100)]
    values = [
        make_setting_result("1", results, is_default=False),
        make_setting_result("2", results, is_default=True),
        make_setting_result("3", results, is_default=False),
        make_setting_result("4", results, is_default=False),
    ]
    assert comparison.choose_value_colors(values) == [
        comparison.SMALLER_VALUE_COLORS[0],
        comparison.DEFAULT_COLOR,
        comparison.LARGER_VALUE_COLORS[0],
        comparison.LARGER_VALUE_COLORS[1],
    ]


def test_seed_spread_uses_second_half_of_training() -> None:
    results = [make_result(1.0, None), make_result(1.0, 200)]
    value = make_setting_result("0.9", results, is_default=False)
    # 100스텝에서는 둘이 같고(9cm), 200과 300스텝에서는 9cm와 1cm다.
    assert value.compute_seed_spread() == pytest.approx(9.0)


def test_task_groups_start_with_default_and_have_enough_colors() -> None:
    for group in {variant.group for variant in training_variants.TASK_VARIANTS}:
        values = [make_task_result(comparison.DEFAULT_TASK_NAME, is_default=True)]
        for variant in training_variants.TASK_VARIANTS:
            if variant.group == group:
                values.append(make_task_result(variant.name, is_default=False))
        colors = comparison.choose_task_colors(values)
        assert colors[0] == comparison.DEFAULT_COLOR
        assert len(colors) == len(values)
        assert len(set(colors)) == len(colors)


def test_learned_entropy_coefficient_is_sorted_between_fixed_values() -> None:
    adjusted_sort_number = comparison.get_sort_number(None)
    assert comparison.get_sort_number("0.001") < adjusted_sort_number < comparison.get_sort_number("0.2")
    assert comparison.format_default_value(None) == "learned"
