"""PPO와 SAC의 학습 결과를 나란히 놓는 도구의 테스트.

보는 파일: reinforcement_learning/compare_the_reach_learning_of_ppo_and_sac.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import compare_the_reach_learning_of_ppo_and_sac as comparison  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.


def result_with_these_evaluations(distances_at_the_steps: dict[int, float]) -> comparison.ResultOfOneTraining:
    """평가의 스텝과 오차만 뜻이 있는 결과를 만든다."""
    evaluations = []
    for steps, distance in distances_at_the_steps.items():
        evaluations.append(
            comparison.EvaluationDuringTraining(
                steps=steps, seconds=steps / 100.0, mean_distance_in_centimeters=distance
            )
        )
    return comparison.ResultOfOneTraining(
        name_of_the_algorithm="SAC",
        name_of_the_device="cpu",
        seed=1,
        steps_of_the_training=max(distances_at_the_steps),
        seconds_of_the_training=1.0,
        evaluations=evaluations,
        distances_at_the_end_in_centimeters=numpy.array([1.0]),
        number_inside_the_criterion=1,
        number_that_stayed_inside=1,
        number_still_moving=0,
    )


def test_the_first_evaluation_at_or_below_the_criterion_is_taken() -> None:
    result = result_with_these_evaluations({100: 7.0, 200: 1.5, 300: 2.0, 400: 0.9})
    first = comparison.first_evaluation_inside_the_criterion(result)
    assert first is not None
    assert first.steps == 200


def test_a_training_that_never_reaches_the_criterion_has_no_first_evaluation() -> None:
    result = result_with_these_evaluations({100: 7.0, 200: 1.51})
    assert comparison.first_evaluation_inside_the_criterion(result) is None


def test_trainings_of_different_lengths_are_compared_at_the_last_steps_that_all_have() -> None:
    short_training = result_with_these_evaluations({100: 7.0, 200: 3.0})
    long_training = result_with_these_evaluations({100: 5.0, 200: 2.0, 300: 1.0})
    common_steps = comparison.last_steps_that_all_have([long_training, short_training])
    assert common_steps == 200
    assert comparison.evaluation_at(long_training, common_steps).mean_distance_in_centimeters == 2.0
