"""하나씩 바꾼 학습을 기본값과 견주는 도구의 테스트.

보는 파일: reinforcement_learning/compare_the_variants.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import math

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import compare_the_reach_learning_of_ppo_and_sac as readings  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import compare_the_variants as comparison  # noqa: E402  위와 같은 이유다.
import variants_of_the_trainings  # noqa: E402  위와 같은 이유다.

STEPS_OF_THE_EVALUATIONS = (100, 200, 300)


def result_that_ends_with(mean_distance: float, first_step_inside: int | None) -> readings.ResultOfOneTraining:
    """정한 스텝부터 평가가 기준 안에 있고, 학습을 마친 정책의 평균 오차가 정한 값인 결과."""
    evaluations = []
    for steps in STEPS_OF_THE_EVALUATIONS:
        distance = 9.0
        if first_step_inside is not None and steps >= first_step_inside:
            distance = 1.0
        evaluations.append(readings.EvaluationDuringTraining(steps, steps / 100.0, distance))
    return readings.ResultOfOneTraining(
        name_of_the_algorithm="PPO",
        name_of_the_device="cpu",
        seed=1,
        steps_of_the_training=STEPS_OF_THE_EVALUATIONS[-1],
        seconds_of_the_training=10.0,
        evaluations=evaluations,
        distances_at_the_end_in_centimeters=numpy.array([mean_distance]),
        number_inside_the_criterion=1,
        number_that_stayed_inside=1,
        number_still_moving=0,
    )


def value_of_a_setting(
    text: str, results: list[readings.ResultOfOneTraining], *, is_the_default: bool, failed_seeds: int = 0
) -> comparison.ResultsOfOneValue:
    return comparison.ResultsOfOneValue(text, float(text), is_the_default, results, failed_seeds, 0)


def value_of_the_task(name: str, *, is_the_default: bool) -> comparison.ResultsOfOneValue:
    return comparison.ResultsOfOneValue(name, 0.0, is_the_default, [result_that_ends_with(0.4, 100)], 0, 0)


def test_the_ranges_must_not_overlap_to_be_called_smaller_or_larger() -> None:
    default = [0.34, 0.37, 0.44]
    assert comparison.relation_to_the_default([0.20, 0.33], default) == "모두 작음"
    assert comparison.relation_to_the_default([0.45, 0.90], default) == "모두 큼"
    assert comparison.relation_to_the_default([0.20, 0.35], default) == "겹침"


def test_a_seed_that_never_reached_the_criterion_counts_as_the_latest() -> None:
    results = [result_that_ends_with(1.0, 200), result_that_ends_with(5.0, None)]
    value = value_of_a_setting("0.9", results, is_the_default=False)
    assert value.first_steps() == [200.0, math.inf]
    assert "2개 가운데 1개만 이름" in comparison.text_of_the_first_steps(value.first_steps())


def test_a_seed_whose_training_failed_is_counted_but_not_averaged() -> None:
    default = value_of_a_setting("0.99", [result_that_ends_with(0.4, 100)] * 3, is_the_default=True)
    value = value_of_a_setting("0.9", [result_that_ends_with(1.0, 200)] * 2, is_the_default=False, failed_seeds=1)
    line = comparison.line_of_the_table(value, default)
    assert "통과 2/3" in line
    assert "끝까지 가지 못한 시드 1개" in line
    assert "오차 모두 큼" in line


def test_the_default_is_black_and_the_nearest_values_take_the_first_colors() -> None:
    results = [result_that_ends_with(0.4, 100)]
    values = [
        value_of_a_setting("1", results, is_the_default=False),
        value_of_a_setting("2", results, is_the_default=True),
        value_of_a_setting("3", results, is_the_default=False),
        value_of_a_setting("4", results, is_the_default=False),
    ]
    assert comparison.colors_of_the_values(values) == [
        comparison.COLORS_BELOW_THE_DEFAULT[0],
        comparison.COLOR_OF_THE_DEFAULT,
        comparison.COLORS_ABOVE_THE_DEFAULT[0],
        comparison.COLORS_ABOVE_THE_DEFAULT[1],
    ]


def test_the_spread_is_measured_in_the_second_half_of_the_training() -> None:
    results = [result_that_ends_with(1.0, None), result_that_ends_with(1.0, 200)]
    value = value_of_a_setting("0.9", results, is_the_default=False)
    # 100스텝에서는 둘이 같고(9cm), 200과 300스텝에서는 9cm와 1cm다.
    assert value.spread_of_the_seeds() == pytest.approx(9.0)


def test_the_groups_of_the_task_start_with_the_default_and_have_enough_colors() -> None:
    for group in {variant.group for variant in variants_of_the_trainings.VARIANTS_OF_THE_TASK}:
        values = [value_of_the_task(comparison.NAME_OF_THE_DEFAULT_TASK, is_the_default=True)]
        for variant in variants_of_the_trainings.VARIANTS_OF_THE_TASK:
            if variant.group == group:
                values.append(value_of_the_task(variant.name, is_the_default=False))
        colors = comparison.colors_of_the_task(values)
        assert colors[0] == comparison.COLOR_OF_THE_DEFAULT
        assert len(colors) == len(values)
        assert len(set(colors)) == len(colors)


def test_the_learned_entropy_coefficient_stands_between_the_small_and_the_large_fixed_ones() -> None:
    learned = comparison.number_for_the_order_of(None)
    assert comparison.number_for_the_order_of("0.001") < learned < comparison.number_for_the_order_of("0.2")
    assert comparison.text_of_the_default(None) == "learned"
