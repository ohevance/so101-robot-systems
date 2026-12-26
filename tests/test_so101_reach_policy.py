"""팔 뻗기 정책의 저장, 읽기, 평가, 학습의 테스트.

보는 파일: reinforcement_learning/so101_reach_policy.py, train_so101_reach_with_ppo.py

PyTorch, MuJoCo, Gymnasium 가운데 하나라도 없거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
"""

import csv
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import ppo  # noqa: E402  torch나 mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
import so101_reach_environment as reach  # noqa: E402  위와 같은 이유다.
import so101_reach_policy as reach_policy  # noqa: E402  위와 같은 이유다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
import train_so101_reach_with_ppo as training  # noqa: E402  위와 같은 이유다.

SEED_OF_THE_TEST = 5
EPISODES_OF_THE_TEST = 2
SMALL_DIFFERENCE = 1e-6
UPDATES_OF_THE_TEST = 10

pytestmark = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def test_a_saved_policy_gives_the_same_action_after_it_is_read_back(tmp_path: Path) -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    policy = reach_policy.new_reach_policy()
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    policy.average_of_the_observations.add(random_numbers.normal(size=(100, reach.NUMBER_OF_OBSERVED_VALUES)))
    observation = random_numbers.normal(size=reach.NUMBER_OF_OBSERVED_VALUES).astype(numpy.float32)
    file_of_the_policy = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    reach_policy.save_the_policy(policy, file_of_the_policy, {"steps_done": 0, "seed": SEED_OF_THE_TEST})

    policy_read_back, facts = reach_policy.load_the_policy(file_of_the_policy)
    assert facts == {"steps_done": 0, "seed": SEED_OF_THE_TEST}
    difference = policy_read_back.action_without_noise(observation) - policy.action_without_noise(observation)
    assert float(numpy.max(numpy.abs(difference))) < SMALL_DIFFERENCE


def test_the_targets_of_the_evaluation_are_always_the_same_and_inside_the_range() -> None:
    first_targets = reach_policy.targets_of_the_evaluation(EPISODES_OF_THE_TEST)
    second_targets = reach_policy.targets_of_the_evaluation(EPISODES_OF_THE_TEST)
    assert first_targets.shape == (EPISODES_OF_THE_TEST, reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE, 3)
    assert numpy.array_equal(first_targets, second_targets)
    assert numpy.all(first_targets >= numpy.array(reach.LOWEST_POSITION_OF_A_TARGET))
    assert numpy.all(first_targets <= numpy.array(reach.HIGHEST_POSITION_OF_A_TARGET))


def test_an_evaluation_gives_one_result_for_every_target() -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    environment = reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment())
    results = reach_policy.evaluate_without_noise(reach_policy.new_reach_policy(), environment, EPISODES_OF_THE_TEST)
    environment.close()
    numbers = [(result.number_of_the_episode, result.number_of_the_target) for result in results]
    assert numbers == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for result in results:
        assert result.distance_at_the_end_in_meters >= 0.0
        assert result.is_success == (result.distance_at_the_end_in_meters <= reach.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS)
        assert result.largest_distance_in_the_last_second_in_meters >= result.distance_at_the_end_in_meters
        stayed_inside = (
            result.largest_distance_in_the_last_second_in_meters <= reach.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
        )
        assert result.stayed_inside_for_the_last_second == stayed_inside
        assert 0.0 <= result.mean_size_of_the_action_in_the_last_second <= 1.0


def test_the_summary_of_results_made_by_hand() -> None:
    results = []
    for index, distance in enumerate([0.01, 0.02, 0.03, 0.10]):
        results.append(
            reach_policy.ResultOfOneTarget(
                number_of_the_episode=0,
                number_of_the_target=index,
                position_of_the_target=(0.2, 0.0, 0.1),
                distance_at_the_end_in_meters=distance,
                is_success=distance <= reach.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
                stayed_inside_for_the_last_second=index == 0,
                largest_distance_in_the_last_second_in_meters=distance,
                largest_speed_of_a_joint_in_the_last_second=float(index),
                mean_size_of_the_action_in_the_last_second=0.5,
            )
        )
    summary = reach_policy.summary_of(results)
    assert summary.number_of_targets == len(results)
    assert summary.mean_distance == pytest.approx(0.04)
    assert summary.median_distance == pytest.approx(0.025)
    assert summary.largest_distance == pytest.approx(0.10)
    number_of_successes = sum(1 for result in results if result.is_success)
    assert summary.fraction_of_successes == pytest.approx(number_of_successes / len(results))
    assert summary.fraction_that_stayed_inside_for_the_last_second == pytest.approx(1 / len(results))
    assert summary.median_of_the_largest_speed_of_a_joint_in_the_last_second == pytest.approx(1.5)
    assert summary.median_size_of_the_action_in_the_last_second == pytest.approx(0.5)


def test_the_learning_rate_goes_down_only_when_the_settings_say_so() -> None:
    settings = ppo.SettingsOfPpo()
    first_rate = training.learning_rate_at(settings, 1, UPDATES_OF_THE_TEST)
    last_rate = training.learning_rate_at(settings, UPDATES_OF_THE_TEST, UPDATES_OF_THE_TEST)
    assert first_rate == pytest.approx(settings.learning_rate)
    assert last_rate == pytest.approx(settings.learning_rate / UPDATES_OF_THE_TEST)
    constant_settings = ppo.SettingsOfPpo(learning_rate_goes_down_to_zero=False)
    last_constant_rate = training.learning_rate_at(constant_settings, UPDATES_OF_THE_TEST, UPDATES_OF_THE_TEST)
    assert last_constant_rate == pytest.approx(settings.learning_rate)


def test_one_update_of_the_training_leaves_a_table_and_a_policy_that_can_be_read(tmp_path: Path) -> None:
    training.train(training.STEPS_OF_ONE_UPDATE, SEED_OF_THE_TEST, tmp_path, ppo.SettingsOfPpo())
    with (tmp_path / training.NAME_OF_THE_LOG).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == training.COLUMNS_OF_THE_LOG
    assert int(rows[0]["steps_done"]) == training.STEPS_OF_ONE_UPDATE
    assert rows[0]["mean_distance_of_the_evaluation_cm"] != ""
    _, facts = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    assert facts["steps_done"] == training.STEPS_OF_ONE_UPDATE
    assert facts["seed"] == SEED_OF_THE_TEST
