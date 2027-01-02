"""과제의 설정값(보상, 명령, 관측, 목표의 범위를 넓혀 가기)의 테스트.

테스트하는 파일: reinforcement_learning/so101_reach_environment.py, so101_reach_policy.py,
train_reach_policy_with_ppo.py

PyTorch, MuJoCo, Gymnasium 가운데 하나라도 없거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
"""

import dataclasses
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import ppo  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import so101_reach_environment as reach  # noqa: E402  위와 같은 이유다.
import so101_reach_policy as reach_policy  # noqa: E402  위와 같은 이유다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
import train_reach_policy_with_ppo as training  # noqa: E402  위와 같은 이유다.

TEST_SEED = 11
ZERO_ACTION = numpy.zeros(reach.REACHING_JOINT_COUNT)
DISTANCE_INSIDE_CRITERION = 0.01
DISTANCE_OUTSIDE_CRITERION = 0.02
TEST_WEIGHT = 0.7
ONE_MILLIMETER = 0.001
CONTROL_STEPS_PER_SECOND = 30
CHECKED_RESET_COUNT = 30

pytestmark = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def make_environment(**setting_changes: object) -> reach.So101ReachEnvironment:
    settings = dataclasses.replace(reach.DEFAULT_TASK, **setting_changes)
    return reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment(), settings=settings)


def test_success_adds_reward_and_desk_contact_subtracts() -> None:
    settings = dataclasses.replace(reach.DEFAULT_TASK, success_weight=TEST_WEIGHT, desk_contact_weight=TEST_WEIGHT)
    plain_reward = reach.compute_step_reward(DISTANCE_INSIDE_CRITERION, ZERO_ACTION, ZERO_ACTION)
    inside_reward = reach.compute_step_reward(DISTANCE_INSIDE_CRITERION, ZERO_ACTION, ZERO_ACTION, settings)
    assert inside_reward - plain_reward == pytest.approx(TEST_WEIGHT)
    plain_reward = reach.compute_step_reward(DISTANCE_OUTSIDE_CRITERION, ZERO_ACTION, ZERO_ACTION)
    outside_reward = reach.compute_step_reward(DISTANCE_OUTSIDE_CRITERION, ZERO_ACTION, ZERO_ACTION, settings)
    assert outside_reward == pytest.approx(plain_reward)
    desk_contact_reward = reach.compute_step_reward(
        DISTANCE_OUTSIDE_CRITERION, ZERO_ACTION, ZERO_ACTION, settings, is_touching_desk=True
    )
    assert desk_contact_reward - plain_reward == pytest.approx(-TEST_WEIGHT)


def test_absolute_action_sets_joint_targets_directly() -> None:
    environment = make_environment(is_action_relative=False)
    environment.reset(seed=TEST_SEED)
    environment.step(numpy.ones(reach.REACHING_JOINT_COUNT))
    assert numpy.allclose(environment.joint_targets, environment.highest_targets)
    environment.step(-numpy.ones(reach.REACHING_JOINT_COUNT))
    assert numpy.allclose(environment.joint_targets, environment.lowest_targets)


def test_hold_action_works_for_both_action_types() -> None:
    for action_moves_joint_targets in (True, False):
        environment = make_environment(is_action_relative=action_moves_joint_targets)
        _, information = environment.reset(seed=TEST_SEED)
        initial_position = numpy.array(information["gripper_position"])
        for _ in range(CONTROL_STEPS_PER_SECOND):
            _, _, _, _, information = environment.step(environment.make_hold_action)
        movement = numpy.linalg.norm(numpy.array(information["gripper_position"]) - initial_position)
        assert movement < ONE_MILLIMETER


@pytest.mark.parametrize(
    "setting_changes",
    [
        {},
        {"has_joint_speed_observation": False},
        {"has_target_vector_observation": False},
        {"has_remaining_time_observation": True},
    ],
)
def test_observation_size_matches_settings(setting_changes: dict[str, bool]) -> None:
    environment = make_environment(**setting_changes)
    observation, _ = environment.reset(seed=TEST_SEED)
    assert observation.shape == (reach.observation_size(environment.settings),)
    assert observation.shape == environment.observation_space.shape


def test_remaining_time_restarts_with_next_target() -> None:
    environment = make_environment(has_remaining_time_observation=True)
    observation, _ = environment.reset(seed=TEST_SEED)
    assert observation[-1] == pytest.approx(1.0)
    for step in range(1, reach.CONTROL_STEPS_PER_TARGET + 1):
        observation, _, _, _, _ = environment.step(environment.make_hold_action)
        target_step_count = step % reach.CONTROL_STEPS_PER_TARGET
        assert observation[-1] == pytest.approx(1.0 - target_step_count / reach.CONTROL_STEPS_PER_TARGET)


def test_small_range_fraction_keeps_targets_near_start() -> None:
    environment = make_environment()
    fraction = reach.INITIAL_TARGET_RANGE_FRACTION
    environment.target_range_fraction = fraction
    full_range_sides = numpy.subtract(reach.MAX_TARGET_POSITION, reach.MIN_TARGET_POSITION)
    targets = []
    for reset_index in range(CHECKED_RESET_COUNT):
        environment.reset(seed=TEST_SEED + reset_index)
        targets.extend(environment.target_positions)
    targets = numpy.array(targets)
    assert numpy.all(targets >= numpy.array(reach.MIN_TARGET_POSITION))
    assert numpy.all(targets <= numpy.array(reach.MAX_TARGET_POSITION))
    assert numpy.all(targets.max(axis=0) - targets.min(axis=0) <= fraction * full_range_sides)


def test_target_range_grows_until_given_training_fraction() -> None:
    task = dataclasses.replace(reach.DEFAULT_TASK, target_widening_fraction=0.5)
    initial_fraction = reach.INITIAL_TARGET_RANGE_FRACTION
    assert training.compute_target_range_fraction(task, 0.0) == pytest.approx(initial_fraction)
    assert training.compute_target_range_fraction(task, 0.25) == pytest.approx((initial_fraction + 1.0) / 2.0)
    assert training.compute_target_range_fraction(task, 0.5) == pytest.approx(1.0)
    assert training.compute_target_range_fraction(reach.DEFAULT_TASK, 0.0) == pytest.approx(1.0)


def test_policy_is_evaluated_in_its_training_task(tmp_path: Path) -> None:
    task = dataclasses.replace(reach.DEFAULT_TASK, has_joint_speed_observation=False, is_action_relative=False)
    training.train(training.STEPS_PER_UPDATE, TEST_SEED, tmp_path, ppo.PpoSettings(), task)
    policy, metadata = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    environment = reach_policy.environment_for_the_policy_of(metadata)
    assert environment.settings == task
    results = reach_policy.evaluate_without_noise(policy, environment, 1)
    assert len(results) == reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE


def test_policy_without_task_settings_uses_default_task() -> None:
    environment = reach_policy.environment_for_the_policy_of({"environment_steps": 0})
    assert environment.settings == reach.DEFAULT_TASK
