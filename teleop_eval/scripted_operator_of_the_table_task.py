"""정해 둔 동작대로 키를 누르는 조종자. 사람 대신 키보드 조종의 길 전체를 지나가 본다.

하는 순서는 사람과 같다: 그리퍼를 열고 턱을 돌리며 블록 위로 간다, 내려간다, 닫는다, 들어 올린다, 상자 위로 간다, 연다.
스텝마다 "지금 어느 키를 누르고 있을지"만 정한다. 손을 얼마나 옮길지는 사람이 조종할 때와 똑같이
so101_hand_follower.py가 정한다.

쓰는 곳
  - 테스트: 창 없이 다섯 자리에서 집어 넣기가 되는지(시뮬레이션에서 이 과제를 풀 수 있는지) 본다.
  - 사람이 조종하기 전에: 같은 PC에서 길 전체(명령, 환경, 기록, 검사, 다시 돌리기)가 도는지 먼저 본다.
"""

import math
from dataclasses import dataclass

import numpy
from hand_command_from_keys import (
    GRIPPER_CLOSES,
    GRIPPER_OPENS,
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_S,
    KEY_W,
)
from so101_hand_follower import SettingsOfTheHandFollower, angle_between_minus_pi_and_pi
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import CENTER_OF_THE_BOX, places_of_the_block
from teleoperation_of_the_table_task import AttemptOfTheTableTask

# 손의 높이(gripperframe의 높이, 책상이 0). 블록은 한 변 3cm라 가운데가 1.5cm에 있다.
HEIGHT_TO_TRAVEL_ABOVE_THE_BLOCK = 0.10
HEIGHT_TO_GRASP_THE_BLOCK = 0.018
# 상자의 벽 윗면이 7cm다. 그리퍼 아래에 매달린 블록이 벽을 넘도록 14cm로 옮긴다.
HEIGHT_TO_CARRY_THE_BLOCK = 0.14
HEIGHT_TO_LEAVE_THE_BOX = 0.16
# 턱이 맞물리는 방향. -90도면 손목 카메라의 받침이 상자의 반대쪽을 향해, 상자 가까운 1번 자리에서도 벽에 닿지 않는다.
DIRECTION_OF_THE_JAWS_FOR_THE_TASK = -math.pi / 2
SECONDS_TO_WAIT_AFTER_CLOSING = 1.0
SECONDS_TO_WAIT_AFTER_OPENING = 0.7
NO_WAIT = 0.0

INDEX_OF_FORWARD = 0
INDEX_OF_LEFT = 1
INDEX_OF_UP = 2
HALF = 0.5


@dataclass(frozen=True)
class WhatTheOperatorSees:
    """조종자가 키를 정할 때 보는 것: 손의 목표 자리, 턱의 방향, 그리퍼가 가려는 쪽."""

    target_of_the_hand: numpy.ndarray
    direction_of_the_jaws: float
    direction_of_the_gripper: int


def what_the_operator_sees(attempt: AttemptOfTheTableTask) -> WhatTheOperatorSees:
    """조종자가 키를 정할 때 보는 것을 지금의 시도에서 읽는다."""
    return WhatTheOperatorSees(
        target_of_the_hand=attempt.follower.target_of_the_hand.copy(),
        direction_of_the_jaws=attempt.follower.wanted_direction_of_the_jaws,
        direction_of_the_gripper=attempt.gripper_switch.direction,
    )


@dataclass(frozen=True)
class KeysOfOneStep:
    """한 스텝에 누르고 있는 키들과, 이번 스텝에 Space를 눌렀는지."""

    keys_held: frozenset[str]
    space_was_pressed: bool


@dataclass(frozen=True)
class StageOfTheScript:
    """동작 한 단계: 손이 갈 자리와 그리퍼가 가려는 쪽, 다 된 뒤에 기다리는 시간."""

    name: str
    place_of_the_hand: tuple[float, float, float]
    direction_of_the_gripper: int
    seconds_to_wait: float


def stages_for_the_place(number_of_the_place: int) -> tuple[StageOfTheScript, ...]:
    """블록이 그 자리에 있을 때의 동작 단계들."""
    forward_of_the_block, left_of_the_block = places_of_the_block()[number_of_the_place]
    forward_of_the_box, left_of_the_box = CENTER_OF_THE_BOX
    above_the_block = (forward_of_the_block, left_of_the_block, HEIGHT_TO_TRAVEL_ABOVE_THE_BLOCK)
    at_the_block = (forward_of_the_block, left_of_the_block, HEIGHT_TO_GRASP_THE_BLOCK)
    lifted = (forward_of_the_block, left_of_the_block, HEIGHT_TO_CARRY_THE_BLOCK)
    above_the_box = (forward_of_the_box, left_of_the_box, HEIGHT_TO_CARRY_THE_BLOCK)
    leaving_the_box = (forward_of_the_box, left_of_the_box, HEIGHT_TO_LEAVE_THE_BOX)
    return (
        StageOfTheScript("go above the block", above_the_block, GRIPPER_OPENS, NO_WAIT),
        StageOfTheScript("go down to the block", at_the_block, GRIPPER_OPENS, NO_WAIT),
        StageOfTheScript("close the gripper", at_the_block, GRIPPER_CLOSES, SECONDS_TO_WAIT_AFTER_CLOSING),
        StageOfTheScript("lift the block", lifted, GRIPPER_CLOSES, NO_WAIT),
        StageOfTheScript("go above the box", above_the_box, GRIPPER_CLOSES, NO_WAIT),
        StageOfTheScript("open the gripper", above_the_box, GRIPPER_OPENS, SECONDS_TO_WAIT_AFTER_OPENING),
        StageOfTheScript("leave the box", leaving_the_box, GRIPPER_OPENS, NO_WAIT),
    )


def key_toward(
    difference: float, tolerance: float, key_of_the_positive_side: str, key_of_the_negative_side: str
) -> str:
    """갈 거리가 허용 오차보다 크면 그쪽의 키, 아니면 빈 문자열."""
    if difference > tolerance:
        return key_of_the_positive_side
    if difference < -tolerance:
        return key_of_the_negative_side
    return ""


class ScriptedOperator:
    """단계들을 차례로 해 나가며 스텝마다 누를 키를 정한다."""

    def __init__(self, number_of_the_place: int, settings: SettingsOfTheHandFollower) -> None:
        self.stages = stages_for_the_place(number_of_the_place)
        self.index_of_the_stage = 0
        self.steps_waited = 0
        # 키를 한 스텝 누르면 가는 거리와 각도의 절반까지를 "다 왔다"로 본다.
        self.tolerance_of_the_place = HALF * settings.speed_of_the_hand / CONTROL_STEPS_PER_SECOND
        self.tolerance_of_the_direction = HALF * settings.speed_of_the_turn / CONTROL_STEPS_PER_SECOND

    def has_finished(self) -> bool:
        return self.index_of_the_stage >= len(self.stages)

    def name_of_the_stage(self) -> str:
        if self.has_finished():
            return "finished"
        return self.stages[self.index_of_the_stage].name

    def keys_that_move_toward(self, stage: StageOfTheScript, seen: WhatTheOperatorSees) -> set[str]:
        """이 단계의 자리와 턱의 방향으로 가려면 눌러야 하는 키들. 다 왔으면 빈 집합이다."""
        difference = numpy.asarray(stage.place_of_the_hand) - seen.target_of_the_hand
        turn_still_to_make = angle_between_minus_pi_and_pi(
            DIRECTION_OF_THE_JAWS_FOR_THE_TASK - seen.direction_of_the_jaws
        )
        keys = {
            key_toward(difference[INDEX_OF_FORWARD], self.tolerance_of_the_place, KEY_ARROW_UP, KEY_ARROW_DOWN),
            key_toward(difference[INDEX_OF_LEFT], self.tolerance_of_the_place, KEY_ARROW_LEFT, KEY_ARROW_RIGHT),
            key_toward(difference[INDEX_OF_UP], self.tolerance_of_the_place, KEY_W, KEY_S),
            key_toward(turn_still_to_make, self.tolerance_of_the_direction, KEY_A, KEY_D),
        }
        keys.discard("")
        return keys

    def keys_for(self, seen: WhatTheOperatorSees) -> KeysOfOneStep:
        """지금 보이는 것으로 이번 스텝에 누를 키를 정한다. 단계가 다 되면 다음 단계로 넘어간다."""
        if self.has_finished():
            return KeysOfOneStep(keys_held=frozenset(), space_was_pressed=False)
        stage = self.stages[self.index_of_the_stage]

        if seen.direction_of_the_gripper != stage.direction_of_the_gripper:
            # Space는 누를 때마다 여는 쪽과 닫는 쪽이 바뀐다. 한 번 누르면 바라는 쪽이 된다.
            return KeysOfOneStep(keys_held=frozenset(), space_was_pressed=True)

        keys = self.keys_that_move_toward(stage, seen)
        if len(keys) > 0:
            self.steps_waited = 0
            return KeysOfOneStep(keys_held=frozenset(keys), space_was_pressed=False)

        steps_to_wait = round(stage.seconds_to_wait * CONTROL_STEPS_PER_SECOND)
        if self.steps_waited < steps_to_wait:
            self.steps_waited += 1
        else:
            self.index_of_the_stage += 1
            self.steps_waited = 0
        return KeysOfOneStep(keys_held=frozenset(), space_was_pressed=False)
