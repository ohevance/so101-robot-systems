"""조종하는 사람을 돕는 길잡이의 테스트."""

import dataclasses

import mujoco
import numpy
import pytest
from guide_of_the_operator import (
    DISTANCE_THAT_COUNTS_AS_ABOVE_THE_PLACE,
    DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES,
    KEYS_THAT_TURN_THE_GRIPPER,
    AdviceOfTheGuide,
    GuideOfTheOperator,
    text_of_the_advice,
)
from hand_command_from_keys import (
    GRIPPER_OPENS,
    GRIPPER_STAYS,
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_S,
    KEY_SPACE,
    KEY_W,
)
from recorded_attempts import OUTCOME_SUCCESS
from scripted_operator_of_the_table_task import (
    DIRECTION_OF_THE_JAWS_FOR_THE_TASK,
    WhatTheOperatorSees,
    stages_for_the_place,
    what_the_operator_sees,
)
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from so101_table_scene import places_of_the_block
from teleoperation_of_the_table_task import AttemptOfTheTableTask

NO_KEYS: frozenset[str] = frozenset()
PLACE_OF_THE_TEST = 3
ONE_CENTIMETER = 0.01
FIVE_CENTIMETERS = 0.05
QUARTER_TURN = numpy.pi / 2


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def new_guide() -> GuideOfTheOperator:
    return GuideOfTheOperator(PLACE_OF_THE_TEST, SettingsOfTheHandFollower())


def seen_with_the_hand_away_from_the_first_place(
    forward: float, left: float, upward: float, *, turn: float = 0.0, direction_of_the_gripper: int = GRIPPER_OPENS
) -> WhatTheOperatorSees:
    """첫 단계(블록 위로 가기)의 자리에서 주어진 만큼 못 미친 곳에 손의 목표가 있을 때 보이는 것."""
    place_of_the_first_stage = numpy.asarray(stages_for_the_place(PLACE_OF_THE_TEST)[0].place_of_the_hand)
    return WhatTheOperatorSees(
        target_of_the_hand=place_of_the_first_stage - numpy.array([forward, left, upward]),
        direction_of_the_jaws=DIRECTION_OF_THE_JAWS_FOR_THE_TASK - turn,
        direction_of_the_gripper=direction_of_the_gripper,
    )


def test_the_advice_tells_the_stage_the_keys_and_the_distance() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(FIVE_CENTIMETERS, FIVE_CENTIMETERS, 0.0)

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=True)

    assert advice.number_of_the_stage == 1
    assert advice.number_of_stages == len(stages_for_the_place(PLACE_OF_THE_TEST))
    assert advice.name_of_the_stage == "go above the block"
    assert advice.keys_toward_the_place == frozenset({KEY_ARROW_UP, KEY_ARROW_LEFT})
    assert advice.distance_still_to_go == pytest.approx((FIVE_CENTIMETERS, FIVE_CENTIMETERS, 0.0))
    assert not advice.is_above_the_place
    assert not advice.has_finished


def test_the_person_is_told_to_press_space_when_the_gripper_is_not_as_the_stage_wants() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(
        FIVE_CENTIMETERS, 0.0, 0.0, direction_of_the_gripper=GRIPPER_STAYS
    )

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=True)

    assert advice.space_is_to_be_pressed
    assert advice.keys_for_the_person() == frozenset({KEY_ARROW_UP, KEY_SPACE})


def test_the_guide_presses_nothing_before_the_person_has_started_the_attempt() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(ONE_CENTIMETER, ONE_CENTIMETER, 0.0, turn=QUARTER_TURN)

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=False)

    assert advice.keys_from_the_guide == frozenset()
    assert len(advice.keys_toward_the_place) > 0


def test_the_guide_finishes_a_direction_that_is_near_and_leaves_one_that_is_far() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(ONE_CENTIMETER, FIVE_CENTIMETERS, 0.0)

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=True)

    assert advice.keys_from_the_guide == frozenset({KEY_ARROW_UP})
    assert advice.keys_for_the_person() == frozenset({KEY_ARROW_LEFT})


def test_the_guide_leaves_a_near_direction_while_the_person_presses_it() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(ONE_CENTIMETER, ONE_CENTIMETER, 0.0)

    advice = new_guide().advice_for(seen, frozenset({KEY_ARROW_UP}), attempt_has_started=True)

    assert advice.keys_from_the_guide == frozenset({KEY_ARROW_LEFT})


def test_the_height_is_finished_like_the_other_directions() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(0.0, 0.0, -ONE_CENTIMETER)

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=True)

    assert advice.keys_from_the_guide == frozenset({KEY_S})
    assert advice.is_above_the_place


def test_the_guide_turns_the_jaws_unless_the_person_turns_them() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(FIVE_CENTIMETERS, 0.0, 0.0, turn=QUARTER_TURN)

    advice_alone = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=True)
    advice_with_the_person = new_guide().advice_for(seen, frozenset({KEY_D}), attempt_has_started=True)

    assert advice_alone.keys_from_the_guide == frozenset({KEY_A})
    assert advice_with_the_person.keys_from_the_guide == frozenset()


def test_the_person_is_never_told_to_turn_the_jaws() -> None:
    seen = seen_with_the_hand_away_from_the_first_place(FIVE_CENTIMETERS, 0.0, 0.0, turn=QUARTER_TURN)

    advice = new_guide().advice_for(seen, NO_KEYS, attempt_has_started=False)

    assert KEY_A in advice.keys_toward_the_place
    assert advice.keys_for_the_person() == frozenset({KEY_ARROW_UP})


def test_the_text_shows_the_stage_the_keys_and_the_distances() -> None:
    guide = new_guide()
    seen = seen_with_the_hand_away_from_the_first_place(
        FIVE_CENTIMETERS, -ONE_CENTIMETER, 0.0, direction_of_the_gripper=GRIPPER_STAYS
    )

    advice = guide.advice_for(seen, NO_KEYS, attempt_has_started=True)
    text = text_of_the_advice(advice, guide.operator.tolerance_of_the_place)

    assert text.splitlines() == [
        "GUIDE  step 1 of 7: go above the block",
        "press: SPACE + UP",
        "to go (cm): UP 5.0 | RIGHT 1.0 | ok",
    ]


def test_the_text_says_hands_off_while_only_the_guide_moves_the_hand() -> None:
    guide = new_guide()
    seen = seen_with_the_hand_away_from_the_first_place(ONE_CENTIMETER, 0.0, 0.0)

    advice = guide.advice_for(seen, NO_KEYS, attempt_has_started=True)
    text = text_of_the_advice(advice, guide.operator.tolerance_of_the_place)

    assert text.splitlines()[1] == "press: hands off: the guide is finishing"


def test_the_text_says_wait_when_nobody_has_a_key_to_press() -> None:
    guide = new_guide()
    seen = seen_with_the_hand_away_from_the_first_place(FIVE_CENTIMETERS, 0.0, 0.0)
    advice = guide.advice_for(seen, NO_KEYS, attempt_has_started=True)
    advice_with_nothing_to_press = dataclasses.replace(
        advice, keys_toward_the_place=frozenset(), keys_from_the_guide=frozenset(), space_is_to_be_pressed=False
    )

    text = text_of_the_advice(advice_with_nothing_to_press, guide.operator.tolerance_of_the_place)

    assert advice_with_nothing_to_press.is_waiting()
    assert text.splitlines()[1] == "press: wait"


def test_the_place_counts_as_reached_above_within_the_distance_of_a_grasp() -> None:
    just_inside = 0.9 * DISTANCE_THAT_COUNTS_AS_ABOVE_THE_PLACE
    just_outside = 1.1 * DISTANCE_THAT_COUNTS_AS_ABOVE_THE_PLACE

    inside = new_guide().advice_for(
        seen_with_the_hand_away_from_the_first_place(just_inside, 0.0, 0.0), NO_KEYS, attempt_has_started=True
    )
    outside = new_guide().advice_for(
        seen_with_the_hand_away_from_the_first_place(just_outside, 0.0, 0.0), NO_KEYS, attempt_has_started=True
    )

    assert inside.is_above_the_place
    assert not outside.is_above_the_place


def test_the_guide_goes_to_the_next_stage_when_the_place_is_reached() -> None:
    guide = new_guide()
    seen = seen_with_the_hand_away_from_the_first_place(0.0, 0.0, 0.0)

    guide.advice_for(seen, NO_KEYS, attempt_has_started=True)
    advice = guide.advice_for(seen, NO_KEYS, attempt_has_started=True)

    assert advice.number_of_the_stage == len(["go above the block", "go down to the block"])
    assert advice.name_of_the_stage == "go down to the block"
    assert advice.keys_toward_the_place == frozenset({KEY_S})


@dataclasses.dataclass
class PersonWhoLetsGoEarly:
    """시험에 쓰는 사람의 모형. 길잡이가 알려 준 방향의 키를 누르다가, 남은 거리가 정해 둔 값 안에 들면 놓는다.

    턱을 돌리는 키는 누르지 않는다. Space는 길잡이가 누르라고 할 때 한 번 누른다.
    """

    distance_at_which_the_person_lets_go: float
    steps_with_keys_of_the_guide: int = 0
    keys_the_person_has_pressed: set[str] = dataclasses.field(default_factory=set)

    def keys_for(self, advice: AdviceOfTheGuide) -> frozenset[str]:
        keys = set()
        directions = zip(
            ((KEY_ARROW_UP, KEY_ARROW_DOWN), (KEY_ARROW_LEFT, KEY_ARROW_RIGHT), (KEY_W, KEY_S)),
            advice.distance_still_to_go,
            strict=True,
        )
        for (key_of_the_positive_side, key_of_the_negative_side), distance in directions:
            if distance > self.distance_at_which_the_person_lets_go:
                keys.add(key_of_the_positive_side)
            elif distance < -self.distance_at_which_the_person_lets_go:
                keys.add(key_of_the_negative_side)
        self.keys_the_person_has_pressed.update(keys)
        return frozenset(keys)


def outcome_of_an_attempt_by(person: PersonWhoLetsGoEarly, model: mujoco.MjModel, number_of_the_place: int) -> str:
    """사람의 모형이 길잡이를 켜고 시도 하나를 끝까지 한다."""
    attempt = AttemptOfTheTableTask(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        number_of_the_attempt=1,
        number_of_the_place=number_of_the_place,
        name_of_the_operator="test",
    )
    attempt.begin()
    guide = GuideOfTheOperator(number_of_the_place, attempt.follower.settings)
    keys_of_the_person: frozenset[str] = frozenset()
    while not attempt.is_over():
        advice = guide.advice_for(
            what_the_operator_sees(attempt), keys_of_the_person, attempt_has_started=attempt.has_started
        )
        keys_of_the_person = person.keys_for(advice)
        if len(advice.keys_from_the_guide) > 0:
            person.steps_with_keys_of_the_guide += 1
        attempt.step_with(
            keys_of_the_person | advice.keys_from_the_guide,
            space_was_pressed=advice.space_is_to_be_pressed,
            seconds_on_the_clock=0.0,
        )
    return attempt.outcome


@pytest.mark.parametrize("number_of_the_place", sorted(places_of_the_block()))
def test_a_person_who_lets_go_a_centimeter_early_puts_the_block_into_the_box(
    model: mujoco.MjModel, number_of_the_place: int
) -> None:
    person = PersonWhoLetsGoEarly(distance_at_which_the_person_lets_go=ONE_CENTIMETER)

    outcome = outcome_of_an_attempt_by(person, model, number_of_the_place)

    assert outcome == OUTCOME_SUCCESS
    assert person.steps_with_keys_of_the_guide > 0
    assert len(person.keys_the_person_has_pressed & KEYS_THAT_TURN_THE_GRIPPER) == 0


def test_the_guide_does_not_finish_for_a_person_who_lets_go_too_far_away(model: mujoco.MjModel) -> None:
    too_far = 2.0 * DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES
    person = PersonWhoLetsGoEarly(distance_at_which_the_person_lets_go=too_far)

    outcome = outcome_of_an_attempt_by(person, model, PLACE_OF_THE_TEST)

    assert outcome != OUTCOME_SUCCESS
