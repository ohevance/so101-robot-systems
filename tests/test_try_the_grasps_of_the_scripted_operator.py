"""턱의 방향과 잡는 높이를 바꿔 보는 조사 도구의 테스트."""

import math

import mujoco
import pytest
from scripted_operator_of_the_table_task import (
    DIRECTION_OF_THE_JAWS_FOR_THE_TASK,
    HEIGHT_TO_GRASP_THE_BLOCK,
    ScriptedOperator,
    what_the_operator_sees,
)
from so101_hand_follower import INDEX_OF_THE_WRIST_ROLL, SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from teleoperation_of_the_table_task import AttemptOfTheTableTask
from try_the_grasps_of_the_scripted_operator import OperatorThatTriesAGrasp, word_for_one_try

PLACE_NEXT_TO_THE_BOX = 1
PLACE_AWAY_FROM_THE_BOX = 3
DIRECTION_OF_THE_TASK_IN_DEGREES = -90.0
DIRECTION_THE_WRIST_CANNOT_REACH_IN_DEGREES = 180.0
HEIGHT_OF_THE_TEST = 0.022
WORD_OF_A_FAILURE = "실패"
STEPS_TO_COMPARE = 60


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def new_attempt(model: mujoco.MjModel, number_of_the_place: int) -> AttemptOfTheTableTask:
    attempt = AttemptOfTheTableTask(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        number_of_the_attempt=1,
        number_of_the_place=number_of_the_place,
        name_of_the_operator="test",
    )
    attempt.begin()
    return attempt


def test_with_the_values_of_the_task_it_presses_the_keys_of_the_scripted_operator(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, PLACE_AWAY_FROM_THE_BOX)
    scripted_operator = ScriptedOperator(PLACE_AWAY_FROM_THE_BOX, attempt.follower.settings)
    operator_that_tries = OperatorThatTriesAGrasp(
        PLACE_AWAY_FROM_THE_BOX,
        attempt.follower.settings,
        DIRECTION_OF_THE_JAWS_FOR_THE_TASK,
        HEIGHT_TO_GRASP_THE_BLOCK,
    )

    for number_of_the_step in range(STEPS_TO_COMPARE):
        seen = what_the_operator_sees(attempt)
        keys = scripted_operator.keys_for(seen)
        assert operator_that_tries.keys_for(seen) == keys, number_of_the_step
        attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=0.0)


def test_the_height_to_grasp_replaces_only_the_height_of_the_grasp(model: mujoco.MjModel) -> None:
    settings = SettingsOfTheHandFollower()
    scripted_operator = ScriptedOperator(PLACE_AWAY_FROM_THE_BOX, settings)

    operator_that_tries = OperatorThatTriesAGrasp(
        PLACE_AWAY_FROM_THE_BOX, settings, DIRECTION_OF_THE_JAWS_FOR_THE_TASK, HEIGHT_OF_THE_TEST
    )

    for changed, original in zip(operator_that_tries.stages, scripted_operator.stages, strict=True):
        height_of_the_original = original.place_of_the_hand[2]
        if height_of_the_original == HEIGHT_TO_GRASP_THE_BLOCK:
            assert changed.place_of_the_hand[2] == HEIGHT_OF_THE_TEST, original.name
        else:
            assert changed.place_of_the_hand[2] == height_of_the_original, original.name
        assert changed.place_of_the_hand[:2] == original.place_of_the_hand[:2], original.name


def test_the_direction_of_the_task_puts_the_block_into_the_box_next_to_the_box(model: mujoco.MjModel) -> None:
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())

    word = word_for_one_try(
        environment, follower, PLACE_NEXT_TO_THE_BOX, DIRECTION_OF_THE_TASK_IN_DEGREES, HEIGHT_TO_GRASP_THE_BLOCK
    )

    assert word.endswith("초"), word


def test_a_direction_the_wrist_cannot_reach_fails(model: mujoco.MjModel) -> None:
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    highest_angle_of_the_wrist_roll = math.degrees(follower.highest_angles[INDEX_OF_THE_WRIST_ROLL])
    assert highest_angle_of_the_wrist_roll < DIRECTION_THE_WRIST_CANNOT_REACH_IN_DEGREES

    word = word_for_one_try(
        environment,
        follower,
        PLACE_AWAY_FROM_THE_BOX,
        DIRECTION_THE_WRIST_CANNOT_REACH_IN_DEGREES,
        HEIGHT_TO_GRASP_THE_BLOCK,
    )

    assert word == WORD_OF_A_FAILURE
