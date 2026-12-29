"""정해 둔 동작의 조종자가 쓰는 두 값(턱이 맞물리는 방향, 블록을 잡는 높이)을 바꿔 가며 집어 넣기가 되는지 돌려 본다.

시뮬레이션의 팔이 이 과제를 풀 수 있는지, 풀려면 그리퍼를 어느 쪽으로 돌려 어느 높이에서 잡아야 하는지를 찾는다.
조종의 길(키 → 명령 → 관절 목표 → 환경)은 사람이 조종할 때와 같은 코드다. 바꾸는 것은 조종자가 가려는 방향과 높이뿐이다.

표 1: 잡는 높이를 1.8cm로 두고, 턱의 방향 네 가지(0, 90, 180, -90도)를 다섯 자리에서 돌린다.
표 2: 턱의 방향을 -90도로 두고, 잡는 높이 다섯 가지를 다섯 자리에서 돌린다.
칸에는 성공이면 걸린 시간(초), 아니면 "실패"를 적는다.
손목 카메라의 받침이 상자에 닿은 스텝이 있으면 그 수를 괄호 안에 적는다.

실행: python try_the_grasps_of_the_scripted_operator.py
"""

import dataclasses
import math

import mujoco
from hand_command_from_keys import (
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_S,
    KEY_W,
)
from recorded_attempts import OUTCOME_SUCCESS
from scripted_operator_of_the_table_task import (
    HEIGHT_TO_GRASP_THE_BLOCK,
    INDEX_OF_FORWARD,
    INDEX_OF_LEFT,
    INDEX_OF_UP,
    ScriptedOperator,
    StageOfTheScript,
    WhatTheOperatorSees,
    key_toward,
    what_the_operator_sees,
)
from so101_hand_follower import (
    INDEX_OF_THE_WRIST_ROLL,
    SettingsOfTheHandFollower,
    So101HandFollower,
    angle_between_minus_pi_and_pi,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND, So101TableEnvironment, build_the_model_of_the_environment
from so101_table_scene import NAME_OF_THE_BOX, places_of_the_block
from teleoperation_of_the_table_task import AttemptOfTheTableTask

NAME_OF_THE_BODY_OF_THE_CAMERA_MOUNT = "camera_mount"
DIRECTIONS_OF_THE_JAWS_IN_DEGREES = (0.0, 90.0, 180.0, -90.0)
DIRECTION_FOR_THE_SECOND_TABLE_IN_DEGREES = -90.0
HEIGHTS_TO_GRASP = (0.012, 0.018, 0.022, 0.026, 0.030)
CENTIMETERS_PER_METER = 100.0
# 표 1에서 한 자리도 되지 않은 방향을 한 번 더 돌려, 턱이 어디까지 도는지 본다.
DIRECTION_THAT_NEVER_WORKED_IN_DEGREES = 180.0
PLACE_TO_LOOK_AT_THE_TURN = 2


class OperatorThatTriesAGrasp(ScriptedOperator):
    """정해 둔 동작의 조종자와 같되, 턱의 방향과 블록을 잡는 높이를 받아서 쓴다."""

    def __init__(
        self,
        number_of_the_place: int,
        settings: SettingsOfTheHandFollower,
        direction_of_the_jaws: float,
        height_to_grasp: float,
    ) -> None:
        super().__init__(number_of_the_place, settings)
        self.direction_of_the_jaws = direction_of_the_jaws
        stages = []
        for stage in self.stages:
            forward, left, height = stage.place_of_the_hand
            if height == HEIGHT_TO_GRASP_THE_BLOCK:
                stage = dataclasses.replace(stage, place_of_the_hand=(forward, left, height_to_grasp))
            stages.append(stage)
        self.stages = tuple(stages)

    def keys_that_move_toward(self, stage: StageOfTheScript, seen: WhatTheOperatorSees) -> set[str]:
        difference = [goal - now for goal, now in zip(stage.place_of_the_hand, seen.target_of_the_hand, strict=True)]
        turn_still_to_make = angle_between_minus_pi_and_pi(self.direction_of_the_jaws - seen.direction_of_the_jaws)
        keys = {
            key_toward(difference[INDEX_OF_FORWARD], self.tolerance_of_the_place, KEY_ARROW_UP, KEY_ARROW_DOWN),
            key_toward(difference[INDEX_OF_LEFT], self.tolerance_of_the_place, KEY_ARROW_LEFT, KEY_ARROW_RIGHT),
            key_toward(difference[INDEX_OF_UP], self.tolerance_of_the_place, KEY_W, KEY_S),
            key_toward(turn_still_to_make, self.tolerance_of_the_direction, KEY_A, KEY_D),
        }
        keys.discard("")
        return keys


def camera_mount_touches_the_box(environment: So101TableEnvironment) -> bool:
    """지금 손목 카메라의 받침과 상자 사이에 접촉이 있는가."""
    model = environment.model
    id_of_the_mount = int(model.body(NAME_OF_THE_BODY_OF_THE_CAMERA_MOUNT).id)
    id_of_the_box = int(model.body(NAME_OF_THE_BOX).id)
    for index_of_the_contact in range(environment.data.ncon):
        first_geom, second_geom = environment.data.contact[index_of_the_contact].geom
        bodies = {int(model.geom_bodyid[first_geom]), int(model.geom_bodyid[second_geom])}
        if bodies == {id_of_the_mount, id_of_the_box}:
            return True
    return False


def word_for_one_try(
    environment: So101TableEnvironment,
    follower: So101HandFollower,
    number_of_the_place: int,
    direction_in_degrees: float,
    height_to_grasp: float,
) -> str:
    """한 가지 조합으로 시도 하나를 끝까지 돌리고 표의 칸에 적을 말을 돌려준다."""
    attempt = AttemptOfTheTableTask(
        environment,
        follower,
        number_of_the_attempt=1,
        number_of_the_place=number_of_the_place,
        name_of_the_operator="script",
    )
    attempt.begin()
    operator = OperatorThatTriesAGrasp(
        number_of_the_place, follower.settings, math.radians(direction_in_degrees), height_to_grasp
    )
    steps_with_the_mount_on_the_box = 0
    while not attempt.is_over():
        keys = operator.keys_for(what_the_operator_sees(attempt))
        attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=0.0)
        if camera_mount_touches_the_box(environment):
            steps_with_the_mount_on_the_box += 1
    word = "실패"
    if attempt.outcome == OUTCOME_SUCCESS:
        word = f"{attempt.record.number_of_steps() / CONTROL_STEPS_PER_SECOND:.1f}초"
    if steps_with_the_mount_on_the_box > 0:
        word = f"{word}({steps_with_the_mount_on_the_box})"
    return word


def print_how_far_the_jaws_turn_toward(
    environment: So101TableEnvironment, follower: So101HandFollower, direction_in_degrees: float
) -> None:
    """한 방향으로 시도 하나를 돌린 뒤, 턱이 실제로 어디까지 돌았는지와 wrist_roll의 목표, 그 한계를 찍는다."""
    attempt = AttemptOfTheTableTask(
        environment,
        follower,
        number_of_the_attempt=1,
        number_of_the_place=PLACE_TO_LOOK_AT_THE_TURN,
        name_of_the_operator="script",
    )
    attempt.begin()
    operator = OperatorThatTriesAGrasp(
        PLACE_TO_LOOK_AT_THE_TURN, follower.settings, math.radians(direction_in_degrees), HEIGHT_TO_GRASP_THE_BLOCK
    )
    while not attempt.is_over():
        keys = operator.keys_for(what_the_operator_sees(attempt))
        attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=0.0)
    print(
        f"[확인] 방향 {direction_in_degrees:.0f}도, 자리 {PLACE_TO_LOOK_AT_THE_TURN}: 결과 {attempt.outcome}, "
        f"끝났을 때의 단계 '{operator.name_of_the_stage()}'"
    )
    print(
        f"  턱이 돈 데까지: {math.degrees(follower.wanted_direction_of_the_jaws):.1f}도, "
        f"wrist_roll의 목표 {math.degrees(follower.targets_of_the_joints[INDEX_OF_THE_WRIST_ROLL]):.1f}도 "
        f"(한계 {math.degrees(follower.lowest_angles[INDEX_OF_THE_WRIST_ROLL]):.1f}도 ~ "
        f"{math.degrees(follower.highest_angles[INDEX_OF_THE_WRIST_ROLL]):.1f}도)"
    )


def print_one_line(label: str, words: list[str]) -> None:
    print(f"  {label:10s}" + "".join(f"{word:>12s}" for word in words))


def main() -> None:
    model: mujoco.MjModel = build_the_model_of_the_environment()
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    numbers_of_the_places = sorted(places_of_the_block())
    names_of_the_places = [f"자리 {number}" for number in numbers_of_the_places]

    print(f"[표 1] 잡는 높이 {CENTIMETERS_PER_METER * HEIGHT_TO_GRASP_THE_BLOCK:.1f}cm, 턱이 맞물리는 방향을 바꿈")
    print_one_line("방향", names_of_the_places)
    for direction in DIRECTIONS_OF_THE_JAWS_IN_DEGREES:
        words = []
        for number in numbers_of_the_places:
            words.append(word_for_one_try(environment, follower, number, direction, HEIGHT_TO_GRASP_THE_BLOCK))
        print_one_line(f"{direction:.0f}도", words)

    print(f"[표 2] 턱이 맞물리는 방향 {DIRECTION_FOR_THE_SECOND_TABLE_IN_DEGREES:.0f}도, 잡는 높이를 바꿈")
    print_one_line("높이", names_of_the_places)
    for height in HEIGHTS_TO_GRASP:
        words = []
        for number in numbers_of_the_places:
            words.append(
                word_for_one_try(environment, follower, number, DIRECTION_FOR_THE_SECOND_TABLE_IN_DEGREES, height)
            )
        print_one_line(f"{CENTIMETERS_PER_METER * height:.1f}cm", words)
    print("칸의 값: 성공이면 걸린 시간, 아니면 '실패'. 괄호 안은 손목 카메라의 받침이 상자에 닿아 있던 스텝의 수.")
    print_how_far_the_jaws_turn_toward(environment, follower, DIRECTION_THAT_NEVER_WORKED_IN_DEGREES)


if __name__ == "__main__":
    main()
