"""조종하는 사람을 돕는 길잡이. 다음에 누를 키와 남은 거리를 알려 주고, 가까이 왔을 때 마저 맞춰 준다.

키보드로 손을 블록 위에 맞추는 일은 화면을 눈으로 보고 하기에 어렵다. 손이 블록 가운데에서 5mm까지 어긋났을 때는
여섯 방향 모두 다섯 자리에서 블록이 집혔고, 8mm 어긋나면 집히지 않는 방향이 나왔다(how_far_off_the_hand_may_be.py).
그런데 키를 누르고 있으면 손의 목표가 한 스텝에 2.67mm씩 간다(0.08m/s를 1초 30스텝으로 나눈 값).

길잡이가 하는 일은 셋이다.
  1. 알려 주기: 일곱 단계 가운데 지금 몇 번째인지, 누를 키, 손이 갈 자리까지 남은 거리.
  2. 마저 맞추기: 어느 방향으로 남은 거리가 정해 둔 거리(1.5cm) 안이고 사람이 그 방향의 키를 누르고 있지 않으면,
     길잡이가 그쪽 키를 대신 누른다. 앞뒤, 좌우, 높이를 따로 본다. 한 방향씩 가까이 가서 키를 놓으면 된다.
  3. 턱의 방향: 사람이 A, D를 누르고 있지 않으면 길잡이가 과제에 맞는 방향으로 돌린다.
그리퍼를 여닫는 Space는 언제나 사람이 누른다. 사람이 아직 아무것도 움직이지 않은 시도에서는 길잡이도 키를 누르지
않는다(시도의 시간은 사람이 처음 움직일 때부터 간다).

단계와 "다 왔다"의 기준은 정해 둔 동작의 조종자(scripted_operator_of_the_table_task.py)의 것을 그대로 쓴다. 사람이
길잡이를 따르면 그 조종자와 같은 길을 가게 된다.

이 파일은 창이나 MuJoCo를 쓰지 않는다.
"""

from dataclasses import dataclass

import numpy
from hand_command_from_keys import (
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_S,
    KEY_SPACE,
    KEY_W,
    KEYS_THAT_MOVE_THE_HAND_BACK,
    KEYS_THAT_MOVE_THE_HAND_DOWN,
    KEYS_THAT_MOVE_THE_HAND_FORWARD,
    KEYS_THAT_MOVE_THE_HAND_LEFT,
    KEYS_THAT_MOVE_THE_HAND_RIGHT,
    KEYS_THAT_MOVE_THE_HAND_UP,
    KEYS_THAT_TURN_THE_GRIPPER_CLOCKWISE,
    KEYS_THAT_TURN_THE_GRIPPER_COUNTERCLOCKWISE,
)
from scripted_operator_of_the_table_task import (
    DIRECTION_OF_THE_JAWS_FOR_THE_TASK,
    INDEX_OF_FORWARD,
    INDEX_OF_LEFT,
    INDEX_OF_UP,
    ScriptedOperator,
    WhatTheOperatorSees,
)
from so101_hand_follower import SettingsOfTheHandFollower, angle_between_minus_pi_and_pi

KEYS_THAT_MOVE_THE_HAND_FORWARD_OR_BACK = KEYS_THAT_MOVE_THE_HAND_FORWARD | KEYS_THAT_MOVE_THE_HAND_BACK
KEYS_THAT_MOVE_THE_HAND_LEFT_OR_RIGHT = KEYS_THAT_MOVE_THE_HAND_LEFT | KEYS_THAT_MOVE_THE_HAND_RIGHT
KEYS_THAT_CHANGE_THE_HEIGHT = KEYS_THAT_MOVE_THE_HAND_UP | KEYS_THAT_MOVE_THE_HAND_DOWN
KEYS_THAT_TURN_THE_GRIPPER = KEYS_THAT_TURN_THE_GRIPPER_COUNTERCLOCKWISE | KEYS_THAT_TURN_THE_GRIPPER_CLOCKWISE

# 손이 갈 자리가 이 거리 안에 있고 사람이 그 방향의 키를 놓고 있으면, 길잡이가 마저 맞춘다.
DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES = 0.015
# 손의 목표가 갈 자리에서 수평으로 이 거리 안에 있으면 "그 자리의 위에 있다"고 본다.
# 이만큼 어긋난 손은 어느 방향에서도 블록을 집었다(how_far_off_the_hand_may_be.py).
DISTANCE_THAT_COUNTS_AS_ABOVE_THE_PLACE = 0.005


# 창에 찍는 키의 이름. 창의 글꼴에는 영문만 있다. 찍는 순서도 이 순서다.
NAMES_OF_THE_KEYS_ON_THE_WINDOW = {
    KEY_SPACE: "SPACE",
    KEY_ARROW_UP: "UP",
    KEY_ARROW_DOWN: "DOWN",
    KEY_ARROW_LEFT: "LEFT",
    KEY_ARROW_RIGHT: "RIGHT",
    KEY_W: "W",
    KEY_S: "S",
    KEY_A: "A",
    KEY_D: "D",
}
# 남은 거리를 찍을 때의 방향마다, 가야 할 쪽이 양수일 때와 음수일 때 누르는 키.
KEYS_OF_THE_THREE_DIRECTIONS = ((KEY_ARROW_UP, KEY_ARROW_DOWN), (KEY_ARROW_LEFT, KEY_ARROW_RIGHT), (KEY_W, KEY_S))
CENTIMETERS_PER_METER = 100.0
WORDS_WHEN_A_DIRECTION_IS_DONE = "ok"
WORDS_WHEN_THE_GUIDE_FINISHES_ALONE = "hands off: the guide is finishing"
WORDS_WHEN_THERE_IS_NOTHING_TO_PRESS = "wait"
WORDS_WHEN_ALL_STAGES_ARE_DONE = "done"


@dataclass(frozen=True)
class AdviceOfTheGuide:
    """길잡이가 한 스텝에 알려 주는 것."""

    # 몇 번째 단계인지(1부터)와 단계의 수, 단계의 이름.
    number_of_the_stage: int
    number_of_stages: int
    name_of_the_stage: str
    # 손이 갈 자리와, 거기까지 남은 거리(앞, 왼쪽, 위. m)와 남은 각도(라디안).
    place_to_go: tuple[float, float, float]
    distance_still_to_go: tuple[float, float, float]
    turn_still_to_make: float
    # 그 자리와 방향으로 가려면 눌러야 하는 키들(Space는 뺀 것).
    keys_toward_the_place: frozenset[str]
    # 그 가운데 이번 스텝에 길잡이가 대신 누르는 키들.
    keys_from_the_guide: frozenset[str]
    # 그리퍼가 가려는 쪽이 이 단계와 달라 Space를 눌러야 하는가.
    space_is_to_be_pressed: bool
    # 손의 목표가 갈 자리의 위(수평으로 정해 둔 거리 안)에 있는가.
    is_above_the_place: bool
    # 모든 단계를 마쳤는가.
    has_finished: bool

    def keys_for_the_person(self) -> frozenset[str]:
        """사람이 지금 누를 키들: 그 자리로 가는 키 가운데 길잡이가 맡지 않은 것과, 필요하면 Space.

        턱을 돌리는 키는 넣지 않는다. 사람이 누르지 않으면 길잡이가 돌린다.
        """
        keys = set(self.keys_toward_the_place - self.keys_from_the_guide - KEYS_THAT_TURN_THE_GRIPPER)
        if self.space_is_to_be_pressed:
            keys.add(KEY_SPACE)
        return frozenset(keys)

    def is_waiting(self) -> bool:
        """누를 키가 아무에게도 없는가(그리퍼가 다 움직이기를 기다리는 중이거나 다 마친 뒤다)."""
        return len(self.keys_toward_the_place) == 0 and not self.space_is_to_be_pressed


class GuideOfTheOperator:
    """시도 하나를 따라가며 스텝마다 조언을 만든다."""

    def __init__(
        self,
        number_of_the_place: int,
        settings: SettingsOfTheHandFollower,
        *,
        distance_within_which_the_guide_finishes: float = DISTANCE_WITHIN_WHICH_THE_GUIDE_FINISHES,
    ) -> None:
        self.operator = ScriptedOperator(number_of_the_place, settings)
        self.distance_within_which_the_guide_finishes = distance_within_which_the_guide_finishes

    def advice_when_all_stages_are_done(self, seen: WhatTheOperatorSees) -> AdviceOfTheGuide:
        place_of_the_hand = tuple(float(value) for value in seen.target_of_the_hand)
        return AdviceOfTheGuide(
            number_of_the_stage=len(self.operator.stages),
            number_of_stages=len(self.operator.stages),
            name_of_the_stage=self.operator.name_of_the_stage(),
            place_to_go=place_of_the_hand,
            distance_still_to_go=(0.0, 0.0, 0.0),
            turn_still_to_make=0.0,
            keys_toward_the_place=frozenset(),
            keys_from_the_guide=frozenset(),
            space_is_to_be_pressed=False,
            is_above_the_place=True,
            has_finished=True,
        )

    def keys_the_guide_presses(
        self,
        keys_toward_the_place: frozenset[str],
        difference: numpy.ndarray,
        keys_of_the_person: frozenset[str],
    ) -> frozenset[str]:
        """갈 자리로 가는 키 가운데 길잡이가 대신 누르는 것.

        앞뒤, 좌우, 높이를 따로 본다. 그 방향으로 남은 거리가 정해 둔 거리 안이고 사람이 그 방향의 키를 누르고 있지
        않으면 길잡이가 맡는다. 턱을 돌리는 키는 사람이 누르고 있지 않으면 거리와 상관없이 맡는다.
        """
        keys: set[str] = set()
        directions = (
            (KEYS_THAT_MOVE_THE_HAND_FORWARD_OR_BACK, abs(float(difference[INDEX_OF_FORWARD]))),
            (KEYS_THAT_MOVE_THE_HAND_LEFT_OR_RIGHT, abs(float(difference[INDEX_OF_LEFT]))),
            (KEYS_THAT_CHANGE_THE_HEIGHT, abs(float(difference[INDEX_OF_UP]))),
        )
        for keys_of_the_direction, distance_still_to_go in directions:
            person_presses_this_direction = len(keys_of_the_person & keys_of_the_direction) > 0
            is_near_enough = distance_still_to_go <= self.distance_within_which_the_guide_finishes
            if is_near_enough and not person_presses_this_direction:
                keys.update(keys_toward_the_place & keys_of_the_direction)
        person_turns_the_gripper = len(keys_of_the_person & KEYS_THAT_TURN_THE_GRIPPER) > 0
        if not person_turns_the_gripper:
            keys.update(keys_toward_the_place & KEYS_THAT_TURN_THE_GRIPPER)
        return frozenset(keys)

    def advice_for(
        self, seen: WhatTheOperatorSees, keys_of_the_person: frozenset[str], *, attempt_has_started: bool
    ) -> AdviceOfTheGuide:
        """지금 보이는 것과 사람이 누르고 있는 키로 이번 스텝의 조언을 만든다. 단계가 다 되면 다음 단계로 넘어간다."""
        # 조종자에게 한 스텝을 물으면, 단계가 다 됐을 때 기다린 뒤 다음 단계로 넘어간다. 누를 키는 아래에서 다시 구한다.
        self.operator.keys_for(seen)
        if self.operator.has_finished():
            return self.advice_when_all_stages_are_done(seen)

        stage = self.operator.stages[self.operator.index_of_the_stage]
        difference = numpy.asarray(stage.place_of_the_hand) - seen.target_of_the_hand
        turn_still_to_make = angle_between_minus_pi_and_pi(
            DIRECTION_OF_THE_JAWS_FOR_THE_TASK - seen.direction_of_the_jaws
        )
        keys_toward_the_place = frozenset(self.operator.keys_that_move_toward(stage, seen))
        keys_from_the_guide: frozenset[str] = frozenset()
        if attempt_has_started:
            keys_from_the_guide = self.keys_the_guide_presses(keys_toward_the_place, difference, keys_of_the_person)
        distance_over_the_desk = float(numpy.hypot(difference[INDEX_OF_FORWARD], difference[INDEX_OF_LEFT]))
        return AdviceOfTheGuide(
            number_of_the_stage=self.operator.index_of_the_stage + 1,
            number_of_stages=len(self.operator.stages),
            name_of_the_stage=stage.name,
            place_to_go=stage.place_of_the_hand,
            distance_still_to_go=(
                float(difference[INDEX_OF_FORWARD]),
                float(difference[INDEX_OF_LEFT]),
                float(difference[INDEX_OF_UP]),
            ),
            turn_still_to_make=float(turn_still_to_make),
            keys_toward_the_place=keys_toward_the_place,
            keys_from_the_guide=keys_from_the_guide,
            space_is_to_be_pressed=seen.direction_of_the_gripper != stage.direction_of_the_gripper,
            is_above_the_place=distance_over_the_desk <= DISTANCE_THAT_COUNTS_AS_ABOVE_THE_PLACE,
            has_finished=False,
        )


def names_of_the_keys_in_order(keys: frozenset[str]) -> str:
    """키들을 창에 찍는 이름으로, 정해 둔 순서대로 ' + '로 이은 글."""
    names = []
    for key, name in NAMES_OF_THE_KEYS_ON_THE_WINDOW.items():
        if key in keys:
            names.append(name)
    return " + ".join(names)


def words_about_the_distance_still_to_go(advice: AdviceOfTheGuide, tolerance_of_the_place: float) -> str:
    """방향마다 '누를 키와 남은 거리'를 cm로 적은 글. 허용 오차 안이면 그 방향은 ok로 적는다."""
    words = []
    for (key_of_the_positive_side, key_of_the_negative_side), distance in zip(
        KEYS_OF_THE_THREE_DIRECTIONS, advice.distance_still_to_go, strict=True
    ):
        if abs(distance) <= tolerance_of_the_place:
            words.append(WORDS_WHEN_A_DIRECTION_IS_DONE)
            continue
        key = key_of_the_negative_side
        if distance > 0.0:
            key = key_of_the_positive_side
        centimeters = abs(distance) * CENTIMETERS_PER_METER
        words.append(f"{NAMES_OF_THE_KEYS_ON_THE_WINDOW[key]} {centimeters:.1f}")
    return " | ".join(words)


def text_of_the_advice(advice: AdviceOfTheGuide, tolerance_of_the_place: float) -> str:
    """창에 찍는 길잡이의 글 세 줄: 단계, 사람이 누를 키, 방향마다 남은 거리."""
    if advice.has_finished:
        return f"GUIDE  {WORDS_WHEN_ALL_STAGES_ARE_DONE}"
    keys_for_the_person = advice.keys_for_the_person()
    if len(keys_for_the_person) > 0:
        words_about_the_keys = names_of_the_keys_in_order(keys_for_the_person)
    elif len(advice.keys_from_the_guide) > 0:
        words_about_the_keys = WORDS_WHEN_THE_GUIDE_FINISHES_ALONE
    else:
        words_about_the_keys = WORDS_WHEN_THERE_IS_NOTHING_TO_PRESS
    return (
        f"GUIDE  step {advice.number_of_the_stage} of {advice.number_of_stages}: {advice.name_of_the_stage}\n"
        f"press: {words_about_the_keys}\n"
        f"to go (cm): {words_about_the_distance_still_to_go(advice, tolerance_of_the_place)}"
    )
