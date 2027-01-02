"""팔 뻗기 정책의 저장, 읽기, 평가, 학습의 테스트.

테스트하는 파일: reinforcement_learning/so101_reach_policy.py, train_reach_policy_with_ppo.py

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
import train_reach_policy_with_ppo as training  # noqa: E402  위와 같은 이유다.

TEST_SEED = 5
TEST_EPISODES = 2
SMALL_DIFFERENCE = 1e-6
TEST_UPDATES = 10

pytestmark = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def test_loaded_policy_gives_same_action(tmp_path: Path) -> None:
    torch.manual_seed(TEST_SEED)
    policy = reach_policy.make_reach_policy()
    random_generator = numpy.random.default_rng(TEST_SEED)
    policy.observation_statistics.update(random_generator.normal(size=(100, reach.OBSERVATION_SIZE)))
    observation = random_generator.normal(size=reach.OBSERVATION_SIZE).astype(numpy.float32)
    policy_file = tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE
    reach_policy.save_policy(policy, policy_file, {"environment_steps": 0, "seed": TEST_SEED})

    policy_read_back, metadata = reach_policy.load_the_policy(policy_file)
    assert metadata == {"environment_steps": 0, "seed": TEST_SEED}
    difference = policy_read_back.action_without_noise(observation) - policy.action_without_noise(observation)
    assert float(numpy.max(numpy.abs(difference))) < SMALL_DIFFERENCE


def test_evaluation_targets_are_fixed_and_within_range() -> None:
    first_targets = reach_policy.targets_of_the_evaluation(TEST_EPISODES)
    second_targets = reach_policy.targets_of_the_evaluation(TEST_EPISODES)
    assert first_targets.shape == (TEST_EPISODES, reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE, 3)
    assert numpy.array_equal(first_targets, second_targets)
    assert numpy.all(first_targets >= numpy.array(reach.MIN_TARGET_POSITION))
    assert numpy.all(first_targets <= numpy.array(reach.MAX_TARGET_POSITION))


def test_evaluation_gives_one_result_per_target() -> None:
    torch.manual_seed(TEST_SEED)
    environment = reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment())
    results = reach_policy.evaluate_without_noise(reach_policy.make_reach_policy(), environment, TEST_EPISODES)
    environment.close()
    numbers = [(result.number_of_the_episode, result.number_of_the_target) for result in results]
    assert numbers == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for result in results:
        assert result.distance_at_the_end_in_meters >= 0.0
        assert result.is_success == (result.distance_at_the_end_in_meters <= reach.SUCCESS_THRESHOLD_M)
        assert result.largest_distance_in_the_last_second_in_meters >= result.distance_at_the_end_in_meters
        stayed_inside = result.largest_distance_in_the_last_second_in_meters <= reach.SUCCESS_THRESHOLD_M
        assert result.stayed_inside_for_the_last_second == stayed_inside
        assert 0.0 <= result.mean_size_of_the_action_in_the_last_second <= 1.0


def test_evaluation_summary_matches_hand_calculation() -> None:
    results = []
    for index, distance in enumerate([0.01, 0.02, 0.03, 0.10]):
        results.append(
            reach_policy.ResultOfOneTarget(
                number_of_the_episode=0,
                number_of_the_target=index,
                position_of_the_target=(0.2, 0.0, 0.1),
                distance_at_the_end_in_meters=distance,
                is_success=distance <= reach.SUCCESS_THRESHOLD_M,
                stayed_inside_for_the_last_second=index == 0,
                largest_distance_in_the_last_second_in_meters=distance,
                largest_speed_of_a_joint_in_the_last_second=float(index),
                mean_size_of_the_action_in_the_last_second=0.5,
            )
        )
    summary = reach_policy.summarize_results(results)
    assert summary.target_count == len(results)
    assert summary.mean_distance_m == pytest.approx(0.04)
    assert summary.median_distance_m == pytest.approx(0.025)
    assert summary.max_distance_m == pytest.approx(0.10)
    success_count = sum(1 for result in results if result.is_success)
    assert summary.success_rate == pytest.approx(success_count / len(results))
    assert summary.stayed_fraction == pytest.approx(1 / len(results))
    assert summary.median_max_last_second_joint_speed_radps == pytest.approx(1.5)
    assert summary.median_last_second_action_size == pytest.approx(0.5)


def test_learning_rate_is_annealed_only_when_enabled() -> None:
    settings = ppo.PpoSettings()
    first_rate = training.compute_learning_rate(settings, 1, TEST_UPDATES)
    last_rate = training.compute_learning_rate(settings, TEST_UPDATES, TEST_UPDATES)
    assert first_rate == pytest.approx(settings.learning_rate)
    assert last_rate == pytest.approx(settings.learning_rate / TEST_UPDATES)
    constant_settings = ppo.PpoSettings(is_learning_rate_annealed=False)
    last_constant_rate = training.compute_learning_rate(constant_settings, TEST_UPDATES, TEST_UPDATES)
    assert last_constant_rate == pytest.approx(settings.learning_rate)


def test_short_ppo_training_saves_readable_log_and_policy(tmp_path: Path) -> None:
    training.train(training.STEPS_PER_UPDATE, TEST_SEED, tmp_path, ppo.PpoSettings())
    with (tmp_path / training.LOG_FILE_NAME).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == training.LOG_COLUMNS
    assert int(rows[0]["environment_steps"]) == training.STEPS_PER_UPDATE
    assert rows[0]["evaluation_mean_error_cm"] != ""
    _, metadata = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    assert metadata["environment_steps"] == training.STEPS_PER_UPDATE
    assert metadata["seed"] == TEST_SEED
