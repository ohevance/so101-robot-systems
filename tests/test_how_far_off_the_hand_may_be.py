"""블록을 집는 자리를 일부러 옮겨 보는 조사 도구의 테스트."""

import pytest
from how_far_off_the_hand_may_be import (
    NAMES_OF_THE_STAGES_AT_THE_BLOCK,
    NAMES_OF_THE_STAGES_AT_THE_HEIGHT_OF_THE_GRASP,
    ChangeOfTheGrasp,
    TrialsOfTheGrasp,
    operator_with_the_grasp_changed,
)
from scripted_operator_of_the_table_task import HEIGHT_TO_GRASP_THE_BLOCK, stages_for_the_place
from so101_hand_follower import SettingsOfTheHandFollower

PLACE_OF_THE_TEST = 3
FIVE_MILLIMETERS = 0.005
THREE_MILLIMETERS = 0.003
HEIGHT_THAT_IS_TOO_HIGH = 0.030


@pytest.fixture(scope="module")
def trials() -> TrialsOfTheGrasp:
    return TrialsOfTheGrasp()


def test_no_change_leaves_the_stages_of_the_scripted_operator() -> None:
    no_change = ChangeOfTheGrasp(forward=0.0, left=0.0, height=HEIGHT_TO_GRASP_THE_BLOCK)

    operator = operator_with_the_grasp_changed(PLACE_OF_THE_TEST, SettingsOfTheHandFollower(), no_change)

    assert operator.stages == stages_for_the_place(PLACE_OF_THE_TEST)


def test_only_the_stages_at_the_block_are_moved_over_the_desk() -> None:
    change = ChangeOfTheGrasp(forward=FIVE_MILLIMETERS, left=-THREE_MILLIMETERS, height=HEIGHT_TO_GRASP_THE_BLOCK)

    operator = operator_with_the_grasp_changed(PLACE_OF_THE_TEST, SettingsOfTheHandFollower(), change)

    for changed, original in zip(operator.stages, stages_for_the_place(PLACE_OF_THE_TEST), strict=True):
        forward_moved = changed.place_of_the_hand[0] - original.place_of_the_hand[0]
        left_moved = changed.place_of_the_hand[1] - original.place_of_the_hand[1]
        if original.name in NAMES_OF_THE_STAGES_AT_THE_BLOCK:
            assert forward_moved == pytest.approx(FIVE_MILLIMETERS), original.name
            assert left_moved == pytest.approx(-THREE_MILLIMETERS), original.name
        else:
            assert forward_moved == 0.0, original.name
            assert left_moved == 0.0, original.name


def test_only_the_two_stages_of_the_grasp_take_the_new_height() -> None:
    change = ChangeOfTheGrasp(forward=0.0, left=0.0, height=HEIGHT_THAT_IS_TOO_HIGH)

    operator = operator_with_the_grasp_changed(PLACE_OF_THE_TEST, SettingsOfTheHandFollower(), change)

    for changed, original in zip(operator.stages, stages_for_the_place(PLACE_OF_THE_TEST), strict=True):
        if original.name in NAMES_OF_THE_STAGES_AT_THE_HEIGHT_OF_THE_GRASP:
            assert changed.place_of_the_hand[2] == HEIGHT_THAT_IS_TOO_HIGH, original.name
        else:
            assert changed.place_of_the_hand[2] == original.place_of_the_hand[2], original.name


def test_the_block_goes_into_the_box_when_the_hand_is_three_millimeters_off(trials: TrialsOfTheGrasp) -> None:
    three_millimeters_back_and_right = ChangeOfTheGrasp(
        forward=-THREE_MILLIMETERS, left=-THREE_MILLIMETERS, height=HEIGHT_TO_GRASP_THE_BLOCK
    )

    assert trials.the_block_goes_into_the_box(PLACE_OF_THE_TEST, three_millimeters_back_and_right)


def test_the_block_stays_on_the_desk_when_the_hand_closes_too_high(trials: TrialsOfTheGrasp) -> None:
    too_high = ChangeOfTheGrasp(forward=0.0, left=0.0, height=HEIGHT_THAT_IS_TOO_HIGH)

    assert not trials.the_block_goes_into_the_box(PLACE_OF_THE_TEST, too_high)
