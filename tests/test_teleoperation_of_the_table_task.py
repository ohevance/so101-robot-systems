"""시도 하나를 돌리는 길(키 → 명령 → 관절 목표 → 환경 → 기록)과 정해 둔 동작의 조종자의 테스트."""

import mujoco
import numpy
import pytest
from hand_command_from_keys import GRIPPER_OPENS, GRIPPER_STAYS, KEY_ARROW_UP, KEY_W
from recorded_attempts import OUTCOME_GIVEN_UP, OUTCOME_STOPPED, OUTCOME_SUCCESS, OUTCOME_TIME_OVER
from scripted_operator_of_the_table_task import (
    ScriptedOperator,
    WhatTheOperatorSees,
    key_toward,
    stages_for_the_place,
)
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from teleoperation_of_the_table_task import AttemptOfTheTableTask

NO_KEYS = frozenset()


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def new_attempt(model: mujoco.MjModel, number_of_the_place: int) -> AttemptOfTheTableTask:
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    attempt = AttemptOfTheTableTask(
        environment,
        follower,
        number_of_the_attempt=1,
        number_of_the_place=number_of_the_place,
        name_of_the_operator="test",
    )
    attempt.begin()
    return attempt


def run_with_the_scripted_operator(attempt: AttemptOfTheTableTask) -> None:
    operator = ScriptedOperator(attempt.number_of_the_place, attempt.follower.settings)
    while not attempt.is_over():
        seen = WhatTheOperatorSees(
            target_of_the_hand=attempt.follower.target_of_the_hand.copy(),
            direction_of_the_jaws=attempt.follower.wanted_direction_of_the_jaws,
            direction_of_the_gripper=attempt.gripper_switch.direction,
        )
        keys = operator.keys_for(seen)
        attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=0.0)


def test_time_does_not_pass_before_the_first_key(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, 2)
    for _ in range(10):
        attempt.step_with(NO_KEYS, space_was_pressed=False, seconds_on_the_clock=0.0)
    assert not attempt.has_started
    assert attempt.record.number_of_steps() == 0
    assert attempt.environment.data.time == 0.0

    attempt.step_with(frozenset({KEY_W}), space_was_pressed=False, seconds_on_the_clock=1.0)
    assert attempt.has_started
    assert attempt.record.number_of_steps() == 1
    assert attempt.record.seconds_of_the_simulation[0] == pytest.approx(1.0 / 30.0)
    assert attempt.record.commands[0] == (0, 0, 1, 0, 0)


def test_a_step_is_recorded_with_everything_of_that_step(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, 3)
    for index in range(5):
        attempt.step_with(frozenset({KEY_ARROW_UP}), space_was_pressed=index == 0, seconds_on_the_clock=0.1 * index)
    record = attempt.record
    assert record.number_of_steps() == 5
    assert record.commands[0] == (1, 0, 0, 0, GRIPPER_OPENS)
    arrays = record.arrays()
    assert arrays["actions"].shape == (5, 6)
    assert arrays["targets_of_the_joints"].shape == (5, 6)
    assert arrays["positions"].shape == (5, model.nq)
    assert arrays["velocities"].shape == (5, model.nv)
    assert arrays["observations"].shape == (5, 22)
    assert numpy.array_equal(arrays["positions"][-1], attempt.environment.data.qpos)
    assert record.facts["number_of_the_place"] == 3
    assert record.facts["operator"] == "test"


@pytest.mark.parametrize("number_of_the_place", [1, 2, 3, 4, 5])
def test_the_scripted_operator_puts_the_block_in_the_box_from_every_place(
    model: mujoco.MjModel, number_of_the_place: int
) -> None:
    attempt = new_attempt(model, number_of_the_place)
    run_with_the_scripted_operator(attempt)
    assert attempt.outcome == OUTCOME_SUCCESS
    assert attempt.record.facts["outcome"] == OUTCOME_SUCCESS
    # 40초의 절반도 쓰지 않는다. 사람이 키보드로 할 시간이 남는다는 뜻이다.
    assert attempt.record.number_of_steps() < CONTROL_STEPS_OF_ONE_TRIAL // 2
    in_the_box = attempt.record.arrays()["is_between_the_walls"][-30:]
    assert numpy.all(in_the_box)


def test_an_attempt_without_a_grasp_ends_when_the_time_is_over(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, 2)
    attempt.step_with(NO_KEYS, space_was_pressed=True, seconds_on_the_clock=0.0)
    while not attempt.is_over():
        attempt.step_with(NO_KEYS, space_was_pressed=False, seconds_on_the_clock=0.0)
    assert attempt.outcome == OUTCOME_TIME_OVER
    assert attempt.record.number_of_steps() == CONTROL_STEPS_OF_ONE_TRIAL


def test_giving_up_and_stopping_end_the_attempt_with_their_outcomes(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, 2)
    attempt.step_with(frozenset({KEY_W}), space_was_pressed=False, seconds_on_the_clock=0.0)
    attempt.give_up()
    assert attempt.outcome == OUTCOME_GIVEN_UP
    steps_when_given_up = attempt.record.number_of_steps()
    attempt.step_with(frozenset({KEY_W}), space_was_pressed=False, seconds_on_the_clock=0.0)
    assert attempt.record.number_of_steps() == steps_when_given_up
    attempt.stop()
    assert attempt.outcome == OUTCOME_GIVEN_UP

    another_attempt = new_attempt(model, 2)
    another_attempt.step_with(frozenset({KEY_W}), space_was_pressed=False, seconds_on_the_clock=0.0)
    another_attempt.stop()
    assert another_attempt.outcome == OUTCOME_STOPPED


def test_beginning_again_forgets_the_gripper_switch_and_the_record(model: mujoco.MjModel) -> None:
    attempt = new_attempt(model, 2)
    attempt.step_with(NO_KEYS, space_was_pressed=True, seconds_on_the_clock=0.0)
    assert attempt.gripper_switch.direction == GRIPPER_OPENS
    attempt.begin()
    assert attempt.gripper_switch.direction == GRIPPER_STAYS
    assert attempt.record.number_of_steps() == 0
    assert not attempt.has_started


def test_key_toward_presses_a_key_only_beyond_the_tolerance() -> None:
    assert key_toward(0.01, 0.002, "positive", "negative") == "positive"
    assert key_toward(-0.01, 0.002, "positive", "negative") == "negative"
    assert key_toward(0.001, 0.002, "positive", "negative") == ""


def test_the_stages_go_to_the_block_and_then_to_the_box() -> None:
    stages = stages_for_the_place(4)
    names = [stage.name for stage in stages]
    assert names == [
        "go above the block",
        "go down to the block",
        "close the gripper",
        "lift the block",
        "go above the box",
        "open the gripper",
        "leave the box",
    ]
    assert stages[0].place_of_the_hand[:2] == (0.25, -0.09)
    assert stages[4].place_of_the_hand[:2] == (0.25, 0.20)


def test_the_scripted_operator_presses_space_once_to_open_the_gripper() -> None:
    operator = ScriptedOperator(2, SettingsOfTheHandFollower())
    seen_before = WhatTheOperatorSees(numpy.array([0.19, 0.01, 0.03]), 0.0, GRIPPER_STAYS)
    keys = operator.keys_for(seen_before)
    assert keys.space_was_pressed
    assert keys.keys_held == frozenset()
    seen_after = WhatTheOperatorSees(numpy.array([0.19, 0.01, 0.03]), 0.0, GRIPPER_OPENS)
    keys = operator.keys_for(seen_after)
    assert not keys.space_was_pressed
    assert len(keys.keys_held) > 0
