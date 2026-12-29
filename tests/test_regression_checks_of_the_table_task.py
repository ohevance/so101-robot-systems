"""과제 환경의 회귀 시험(다시 돌리기, 새로 조종하기)의 테스트.

'지금의 코드가 기준과 같은 결과를 낸다'는 테스트가 회귀 시험 그 자체다. 코드를 고쳐 결과가 달라지면 이 테스트가
실패한다. 그 아래는 회귀 시험이 제 일을 하는지 본다: 일부러 한 곳을 바꾸면 그 묶음이 달라졌다고 해야 하고,
상관없는 묶음은 그대로 통과해야 한다.
"""

import dataclasses
import math

import hand_command_from_keys
import mujoco
import numpy
import pytest
import so101_table_environment
from recorded_attempts import OUTCOME_SUCCESS, AttemptReadFromAFile
from regression_checks_of_the_table_task import (
    GROUP_OF_THE_NEW_ATTEMPTS,
    GROUP_OF_THE_REPLAYS,
    NAME_OF_THE_SCRIPTED_OPERATOR,
    TolerancesOfTheTableTask,
    attempts_of_the_baseline,
    checks_of_the_table_task,
    largest_difference_between,
)
from result_of_a_regression_check import (
    ResultOfARegressionCheck,
    groups_that_failed_in,
    lines_of_the_table_of,
    number_of_failures_in,
)
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from so101_table_scene import places_of_the_block

ATTEMPTS_FOR_A_CHANGE = 2
A_THOUSANDTH_WEAKER = 0.999
INDEX_OF_THE_GAIN = 0
INDEX_OF_THE_GAIN_IN_THE_BIAS = 1
ONE_PHYSICS_STEP_FEWER = so101_table_environment.PHYSICS_STEPS_PER_CONTROL_STEP - 1
HALF_THE_STAY_IN_THE_BOX = so101_table_environment.CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX // 2
SPEED_OF_A_FASTER_HAND = 0.10


@pytest.fixture(scope="module")
def attempts() -> list[AttemptReadFromAFile]:
    return attempts_of_the_baseline()


def results_of_the_checks(
    model: mujoco.MjModel, attempts: list[AttemptReadFromAFile], settings: SettingsOfTheHandFollower
) -> list[ResultOfARegressionCheck]:
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, settings)
    return checks_of_the_table_task(attempts, environment, follower, TolerancesOfTheTableTask())


def test_the_baseline_has_one_success_of_the_scripted_operator_for_every_place(
    attempts: list[AttemptReadFromAFile],
) -> None:
    places = [int(attempt.facts["number_of_the_place"]) for attempt in attempts]
    assert places == sorted(places_of_the_block())
    for attempt in attempts:
        assert attempt.facts["outcome"] == OUTCOME_SUCCESS
        assert attempt.facts["operator"] == NAME_OF_THE_SCRIPTED_OPERATOR


def test_the_code_of_today_gives_what_the_baseline_recorded(attempts: list[AttemptReadFromAFile]) -> None:
    results = results_of_the_checks(build_the_model_of_the_environment(), attempts, SettingsOfTheHandFollower())
    assert len(results) == 2 * len(attempts)
    assert lines_of_the_table_of([result for result in results if not result.has_passed]) == []


def test_a_motor_a_thousandth_weaker_is_noticed_by_the_replays(attempts: list[AttemptReadFromAFile]) -> None:
    model = build_the_model_of_the_environment()
    model.actuator_gainprm[:, INDEX_OF_THE_GAIN] *= A_THOUSANDTH_WEAKER
    model.actuator_biasprm[:, INDEX_OF_THE_GAIN_IN_THE_BIAS] *= A_THOUSANDTH_WEAKER
    results = results_of_the_checks(model, attempts[:ATTEMPTS_FOR_A_CHANGE], SettingsOfTheHandFollower())
    assert GROUP_OF_THE_REPLAYS in groups_that_failed_in(results)


def test_one_physics_step_fewer_is_noticed_by_the_replays(
    attempts: list[AttemptReadFromAFile], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(so101_table_environment, "PHYSICS_STEPS_PER_CONTROL_STEP", ONE_PHYSICS_STEP_FEWER)
    results = results_of_the_checks(
        build_the_model_of_the_environment(), attempts[:ATTEMPTS_FOR_A_CHANGE], SettingsOfTheHandFollower()
    )
    assert GROUP_OF_THE_REPLAYS in groups_that_failed_in(results)


def test_a_shorter_stay_in_the_box_is_noticed_by_the_replays(
    attempts: list[AttemptReadFromAFile], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        so101_table_environment, "CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX", HALF_THE_STAY_IN_THE_BOX
    )
    results = results_of_the_checks(
        build_the_model_of_the_environment(), attempts[:ATTEMPTS_FOR_A_CHANGE], SettingsOfTheHandFollower()
    )
    assert GROUP_OF_THE_REPLAYS in groups_that_failed_in(results)


def test_a_faster_hand_is_noticed_only_by_the_new_attempts(attempts: list[AttemptReadFromAFile]) -> None:
    settings = dataclasses.replace(SettingsOfTheHandFollower(), speed_of_the_hand=SPEED_OF_A_FASTER_HAND)
    results = results_of_the_checks(build_the_model_of_the_environment(), attempts[:ATTEMPTS_FOR_A_CHANGE], settings)
    assert groups_that_failed_in(results) == [GROUP_OF_THE_NEW_ATTEMPTS]


def test_swapped_keys_for_up_and_down_are_noticed_only_by_the_new_attempts(
    attempts: list[AttemptReadFromAFile], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys_that_moved_up = hand_command_from_keys.KEYS_THAT_MOVE_THE_HAND_UP
    keys_that_moved_down = hand_command_from_keys.KEYS_THAT_MOVE_THE_HAND_DOWN
    monkeypatch.setattr(hand_command_from_keys, "KEYS_THAT_MOVE_THE_HAND_UP", keys_that_moved_down)
    monkeypatch.setattr(hand_command_from_keys, "KEYS_THAT_MOVE_THE_HAND_DOWN", keys_that_moved_up)
    results = results_of_the_checks(
        build_the_model_of_the_environment(), attempts[:ATTEMPTS_FOR_A_CHANGE], SettingsOfTheHandFollower()
    )
    assert groups_that_failed_in(results) == [GROUP_OF_THE_NEW_ATTEMPTS]


def test_arrays_of_different_shapes_are_infinitely_far_apart() -> None:
    assert largest_difference_between(numpy.zeros((3, 6)), numpy.zeros((4, 6))) == math.inf


def test_the_largest_difference_is_the_largest_absolute_one() -> None:
    first = numpy.array([[0.0, 1.0], [2.0, 3.0]], dtype=numpy.float32)
    second = numpy.array([[0.5, 1.0], [2.0, 1.0]], dtype=numpy.float32)
    assert largest_difference_between(first, second) == pytest.approx(2.0)
    assert largest_difference_between(numpy.zeros((0, 6)), numpy.zeros((0, 6))) == 0.0


def test_failures_are_counted_and_their_groups_are_named_once() -> None:
    passed = ResultOfARegressionCheck(group="first", subject="one", baseline="1", now="1", has_passed=True)
    failed = ResultOfARegressionCheck(group="second", subject="two", baseline="1", now="2", has_passed=False)
    failed_again = dataclasses.replace(failed, subject="three")
    results = [passed, failed, failed_again]
    assert number_of_failures_in(results) == 2
    assert groups_that_failed_in(results) == ["second"]
    lines = lines_of_the_table_of(results)
    assert lines[0].startswith("[통과] first | one")
    assert lines[1].startswith("[달라짐] second | two")
