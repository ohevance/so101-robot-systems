"""길잡이를 따르는 사람의 모형의 테스트."""

import dataclasses

from guide_of_the_operator import DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES, AdviceOfTheGuide
from hand_command_from_keys import KEY_ARROW_DOWN, KEY_ARROW_LEFT, KEY_ARROW_UP, KEY_S, KEY_SPACE
from person_who_follows_the_guide import (
    DISTANCE_AT_WHICH_THE_PERSON_LETS_GO,
    PersonWhoFollowsTheGuide,
    keys_the_person_holds_for,
)

A_LITTLE = 0.0005
FAR = 0.05

ADVICE_WITH_NOTHING_TO_DO = AdviceOfTheGuide(
    number_of_the_stage=1,
    number_of_stages=7,
    name_of_the_stage="go above the block",
    place_to_go=(0.2, 0.0, 0.1),
    distance_still_to_go=(0.0, 0.0, 0.0),
    turn_still_to_make=0.0,
    keys_toward_the_place=frozenset(),
    keys_from_the_guide=frozenset(),
    space_is_to_be_pressed=False,
    is_above_the_place=True,
    has_finished=False,
)


def advice_with_the_distance(forward: float, left: float, upward: float) -> AdviceOfTheGuide:
    return dataclasses.replace(ADVICE_WITH_NOTHING_TO_DO, distance_still_to_go=(forward, left, upward))


def test_the_person_lets_go_before_the_guide_would_stop_finishing() -> None:
    assert DISTANCE_AT_WHICH_THE_PERSON_LETS_GO < DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES


def test_the_person_holds_the_key_of_each_direction_that_is_still_far() -> None:
    advice = advice_with_the_distance(FAR, FAR, -FAR)

    assert keys_the_person_holds_for(advice) == frozenset({KEY_ARROW_UP, KEY_ARROW_LEFT, KEY_S})


def test_the_person_holds_a_key_just_outside_the_distance_to_let_go() -> None:
    advice = advice_with_the_distance(-(DISTANCE_AT_WHICH_THE_PERSON_LETS_GO + A_LITTLE), 0.0, 0.0)

    assert keys_the_person_holds_for(advice) == frozenset({KEY_ARROW_DOWN})


def test_the_person_lets_go_just_inside_the_distance_to_let_go() -> None:
    advice = advice_with_the_distance(-(DISTANCE_AT_WHICH_THE_PERSON_LETS_GO - A_LITTLE), 0.0, 0.0)

    assert keys_the_person_holds_for(advice) == frozenset()


def test_the_person_presses_space_once_and_then_waits_one_step() -> None:
    person = PersonWhoFollowsTheGuide()
    advice = dataclasses.replace(ADVICE_WITH_NOTHING_TO_DO, space_is_to_be_pressed=True)

    assert person.presses_for(advice) == [KEY_SPACE]
    assert person.presses_for(advice) == []
    assert person.presses_for(advice) == [KEY_SPACE]


def test_the_person_does_not_press_space_unless_the_guide_asks() -> None:
    person = PersonWhoFollowsTheGuide()

    assert person.presses_for(ADVICE_WITH_NOTHING_TO_DO) == []
