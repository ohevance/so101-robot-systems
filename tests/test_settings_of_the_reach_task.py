"""과제의 설정값(보상, 행동, 관측, 목표의 범위를 넓혀 가기)의 테스트.

보는 파일: reinforcement_learning/so101_reach_environment.py, so101_reach_policy.py, train_so101_reach_with_ppo.py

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
import train_so101_reach_with_ppo as training  # noqa: E402  위와 같은 이유다.

SEED_OF_THE_TEST = 11
NOTHING = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS)
DISTANCE_INSIDE_THE_CRITERION = 0.01
DISTANCE_OUTSIDE_THE_CRITERION = 0.02
WEIGHT_OF_THE_TEST = 0.7
ONE_MILLIMETER = 0.001
CONTROL_STEPS_OF_ONE_SECOND = 30
NUMBER_OF_RESETS_TO_LOOK_AT = 30

pytestmark = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def environment_with(**changes: object) -> reach.So101ReachEnvironment:
    settings = dataclasses.replace(reach.DEFAULT_TASK, **changes)
    return reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment(), settings=settings)


def test_a_success_adds_and_a_touch_of_the_desk_takes_away() -> None:
    settings = dataclasses.replace(
        reach.DEFAULT_TASK, weight_of_a_success=WEIGHT_OF_THE_TEST, weight_of_touching_the_desk=WEIGHT_OF_THE_TEST
    )
    plain = reach.reward_of_a_step(DISTANCE_INSIDE_THE_CRITERION, NOTHING, NOTHING)
    inside = reach.reward_of_a_step(DISTANCE_INSIDE_THE_CRITERION, NOTHING, NOTHING, settings)
    assert inside - plain == pytest.approx(WEIGHT_OF_THE_TEST)
    plain = reach.reward_of_a_step(DISTANCE_OUTSIDE_THE_CRITERION, NOTHING, NOTHING)
    outside = reach.reward_of_a_step(DISTANCE_OUTSIDE_THE_CRITERION, NOTHING, NOTHING, settings)
    assert outside == pytest.approx(plain)
    on_the_desk = reach.reward_of_a_step(
        DISTANCE_OUTSIDE_THE_CRITERION, NOTHING, NOTHING, settings, touches_the_desk=True
    )
    assert on_the_desk - plain == pytest.approx(-WEIGHT_OF_THE_TEST)


def test_an_action_that_is_a_place_sets_the_joint_targets_at_once() -> None:
    environment = environment_with(action_moves_the_joint_targets=False)
    environment.reset(seed=SEED_OF_THE_TEST)
    environment.step(numpy.ones(reach.NUMBER_OF_REACHING_JOINTS))
    assert numpy.allclose(environment.targets_of_the_joints, environment.highest_targets)
    environment.step(-numpy.ones(reach.NUMBER_OF_REACHING_JOINTS))
    assert numpy.allclose(environment.targets_of_the_joints, environment.lowest_targets)


def test_the_action_that_keeps_the_arm_still_works_for_both_kinds_of_action() -> None:
    for action_moves_the_joint_targets in (True, False):
        environment = environment_with(action_moves_the_joint_targets=action_moves_the_joint_targets)
        _, information = environment.reset(seed=SEED_OF_THE_TEST)
        position_at_the_start = numpy.array(information["position_of_the_gripper"])
        for _ in range(CONTROL_STEPS_OF_ONE_SECOND):
            _, _, _, _, information = environment.step(environment.action_that_keeps_the_targets)
        moved = numpy.linalg.norm(numpy.array(information["position_of_the_gripper"]) - position_at_the_start)
        assert moved < ONE_MILLIMETER


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"observation_has_the_joint_speeds": False},
        {"observation_has_the_vector_to_the_target": False},
        {"observation_has_the_time_left": True},
    ],
)
def test_the_observation_has_as_many_values_as_the_settings_say(changes: dict[str, bool]) -> None:
    environment = environment_with(**changes)
    observation, _ = environment.reset(seed=SEED_OF_THE_TEST)
    assert observation.shape == (reach.number_of_observed_values(environment.settings),)
    assert observation.shape == environment.observation_space.shape


def test_the_time_left_goes_from_one_to_zero_and_starts_again_with_the_next_target() -> None:
    environment = environment_with(observation_has_the_time_left=True)
    observation, _ = environment.reset(seed=SEED_OF_THE_TEST)
    assert observation[-1] == pytest.approx(1.0)
    for step in range(1, reach.CONTROL_STEPS_FOR_ONE_TARGET + 1):
        observation, _, _, _, _ = environment.step(environment.action_that_keeps_the_targets)
        steps_with_this_target = step % reach.CONTROL_STEPS_FOR_ONE_TARGET
        assert observation[-1] == pytest.approx(1.0 - steps_with_this_target / reach.CONTROL_STEPS_FOR_ONE_TARGET)


def test_a_small_share_of_the_range_keeps_the_targets_near_the_start() -> None:
    environment = environment_with()
    share = reach.FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS
    environment.share_of_the_range_of_the_targets = share
    sides_of_the_whole_range = numpy.subtract(reach.HIGHEST_POSITION_OF_A_TARGET, reach.LOWEST_POSITION_OF_A_TARGET)
    targets = []
    for number_of_the_reset in range(NUMBER_OF_RESETS_TO_LOOK_AT):
        environment.reset(seed=SEED_OF_THE_TEST + number_of_the_reset)
        targets.extend(environment.positions_of_the_targets)
    targets = numpy.array(targets)
    assert numpy.all(targets >= numpy.array(reach.LOWEST_POSITION_OF_A_TARGET))
    assert numpy.all(targets <= numpy.array(reach.HIGHEST_POSITION_OF_A_TARGET))
    assert numpy.all(targets.max(axis=0) - targets.min(axis=0) <= share * sides_of_the_whole_range)


def test_the_range_grows_until_the_given_fraction_of_the_training() -> None:
    task = dataclasses.replace(reach.DEFAULT_TASK, fraction_of_the_training_that_widens_the_targets=0.5)
    first_share = reach.FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS
    assert training.share_of_the_range_at(task, 0.0) == pytest.approx(first_share)
    assert training.share_of_the_range_at(task, 0.25) == pytest.approx((first_share + 1.0) / 2.0)
    assert training.share_of_the_range_at(task, 0.5) == pytest.approx(1.0)
    assert training.share_of_the_range_at(reach.DEFAULT_TASK, 0.0) == pytest.approx(1.0)


def test_a_policy_is_evaluated_in_the_task_it_was_trained_in(tmp_path: Path) -> None:
    task = dataclasses.replace(
        reach.DEFAULT_TASK, observation_has_the_joint_speeds=False, action_moves_the_joint_targets=False
    )
    training.train(training.STEPS_OF_ONE_UPDATE, SEED_OF_THE_TEST, tmp_path, ppo.SettingsOfPpo(), task)
    policy, facts = reach_policy.load_the_policy(tmp_path / reach_policy.NAME_OF_THE_POLICY_FILE)
    environment = reach_policy.environment_for_the_policy_of(facts)
    assert environment.settings == task
    results = reach_policy.evaluate_without_noise(policy, environment, 1)
    assert len(results) == reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE


def test_a_policy_saved_before_the_settings_existed_is_evaluated_in_the_default_task() -> None:
    environment = reach_policy.environment_for_the_policy_of({"steps_done": 0})
    assert environment.settings == reach.DEFAULT_TASK
