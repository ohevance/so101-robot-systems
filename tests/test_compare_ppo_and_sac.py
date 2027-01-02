"""PPO와 SAC의 학습 결과를 비교하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/compare_ppo_and_sac.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import compare_ppo_and_sac as comparison  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.


def make_result_with_evaluations(errors_by_step: dict[int, float]) -> comparison.TrainingResult:
    """평가의 스텝과 오차만 의미가 있는 결과를 만든다."""
    evaluations = []
    for steps, distance in errors_by_step.items():
        evaluations.append(
            comparison.TrainingEvaluation(environment_steps=steps, elapsed_s=steps / 100.0, mean_error_cm=distance)
        )
    return comparison.TrainingResult(
        algorithm_name="SAC",
        device_name="cpu",
        seed=1,
        training_steps=max(errors_by_step),
        training_time_s=1.0,
        evaluations=evaluations,
        final_errors_cm=numpy.array([1.0]),
        success_count=1,
        stayed_count=1,
        moving_target_count=0,
    )


def test_first_evaluation_at_or_below_threshold_is_found() -> None:
    result = make_result_with_evaluations({100: 7.0, 200: 1.5, 300: 2.0, 400: 0.9})
    first = comparison.find_first_passing_evaluation(result)
    assert first is not None
    assert first.environment_steps == 200


def test_training_that_never_passes_has_no_first_passing_evaluation() -> None:
    result = make_result_with_evaluations({100: 7.0, 200: 1.51})
    assert comparison.find_first_passing_evaluation(result) is None


def test_trainings_of_different_lengths_are_compared_at_last_common_step() -> None:
    short_training = make_result_with_evaluations({100: 7.0, 200: 3.0})
    long_training = make_result_with_evaluations({100: 5.0, 200: 2.0, 300: 1.0})
    common_step = comparison.find_last_common_step([long_training, short_training])
    assert common_step == 200
    assert comparison.get_evaluation_at(long_training, common_step).mean_error_cm == 2.0
