"""블록을 집을 때 손이 블록 가운데에서 얼마나 어긋나도 되는지, 얼마나 높거나 낮아도 되는지를 잰다.

정해 둔 동작의 조종자(scripted_operator_of_the_table_task.py)가 가는 자리 가운데 블록을 집는 네 단계(블록 위로 가기,
블록으로 내려가기, 그리퍼 닫기, 들어 올리기)의 자리를 앞뒤, 좌우로 옮기거나, 집는 높이를 바꾼 뒤에 다섯 자리에서 한 번씩
돌려, 블록이 상자에 들어간 횟수를 센다. 사람이 키보드로 손을 맞출 때 얼마나 정확해야 하는지를 알려고 잰다.

실행: python how_far_off_the_hand_may_be.py
"""

import dataclasses

from recorded_attempts import OUTCOME_SUCCESS
from scripted_operator_of_the_table_task import ScriptedOperator, what_the_operator_sees
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from so101_table_scene import places_of_the_block
from teleoperation_of_the_table_task import AttemptOfTheTableTask

METERS_PER_MILLIMETER = 0.001
NAMES_OF_THE_STAGES_AT_THE_BLOCK = (
    "go above the block",
    "go down to the block",
    "close the gripper",
    "lift the block",
)
NAMES_OF_THE_STAGES_AT_THE_HEIGHT_OF_THE_GRASP = ("go down to the block", "close the gripper")
OFFSETS_IN_MILLIMETERS = (0, 3, 5, 8, 10, 12, 15)
# (앞뒤, 좌우)의 방향. +1은 앞 또는 왼쪽, -1은 뒤 또는 오른쪽이다.
DIRECTIONS_OF_THE_OFFSET = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
HEIGHT_OF_THE_GRASP_OF_THE_SCRIPT_IN_MILLIMETERS = 18
HEIGHTS_OF_THE_GRASP_IN_MILLIMETERS = (10, 14, 18, 22, 26, 30)


@dataclasses.dataclass(frozen=True)
class ChangeOfTheGrasp:
    """집는 자리를 얼마나 바꾸는지: 앞으로, 왼쪽으로 옮기는 거리(m)와 집는 높이(m)."""

    forward: float
    left: float
    height: float


def operator_with_the_grasp_changed(
    number_of_the_place: int, settings: SettingsOfTheHandFollower, change: ChangeOfTheGrasp
) -> ScriptedOperator:
    """집는 단계의 자리를 바꾼, 정해 둔 동작의 조종자."""
    operator = ScriptedOperator(number_of_the_place, settings)
    stages = []
    for stage in operator.stages:
        forward, left, height = stage.place_of_the_hand
        if stage.name in NAMES_OF_THE_STAGES_AT_THE_BLOCK:
            forward += change.forward
            left += change.left
        if stage.name in NAMES_OF_THE_STAGES_AT_THE_HEIGHT_OF_THE_GRASP:
            height = change.height
        stages.append(dataclasses.replace(stage, place_of_the_hand=(forward, left, height)))
    operator.stages = tuple(stages)
    return operator


class TrialsOfTheGrasp:
    """과제 환경과 손을 따라가게 하는 계산을 갖고, 집는 자리를 바꾼 시도를 돌린다."""

    def __init__(self) -> None:
        model = build_the_model_of_the_environment()
        self.environment = So101TableEnvironment(model)
        self.follower = So101HandFollower(model, SettingsOfTheHandFollower())

    def the_block_goes_into_the_box(self, number_of_the_place: int, change: ChangeOfTheGrasp) -> bool:
        attempt = AttemptOfTheTableTask(
            self.environment,
            self.follower,
            number_of_the_attempt=0,
            number_of_the_place=number_of_the_place,
            name_of_the_operator="script",
        )
        attempt.begin()
        operator = operator_with_the_grasp_changed(number_of_the_place, self.follower.settings, change)
        while not attempt.is_over():
            keys = operator.keys_for(what_the_operator_sees(attempt))
            attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=0.0)
        return attempt.record.facts["outcome"] == OUTCOME_SUCCESS

    def number_of_successes(self, change: ChangeOfTheGrasp) -> int:
        """다섯 자리에서 한 번씩 돌려, 블록이 상자에 들어간 횟수."""
        successes = 0
        for number_of_the_place in sorted(places_of_the_block()):
            if self.the_block_goes_into_the_box(number_of_the_place, change):
                successes += 1
        return successes


def main() -> None:
    trials = TrialsOfTheGrasp()
    number_of_places = len(places_of_the_block())
    height_of_the_script = HEIGHT_OF_THE_GRASP_OF_THE_SCRIPT_IN_MILLIMETERS * METERS_PER_MILLIMETER
    print(
        f"[앞뒤, 좌우로 어긋난 거리] 집는 높이 {HEIGHT_OF_THE_GRASP_OF_THE_SCRIPT_IN_MILLIMETERS}mm. "
        f"(앞뒤, 좌우)의 방향마다 다섯 자리 가운데 성공한 수"
    )
    for offset in OFFSETS_IN_MILLIMETERS:
        words = []
        for direction_forward, direction_left in DIRECTIONS_OF_THE_OFFSET:
            change = ChangeOfTheGrasp(
                forward=direction_forward * offset * METERS_PER_MILLIMETER,
                left=direction_left * offset * METERS_PER_MILLIMETER,
                height=height_of_the_script,
            )
            successes = trials.number_of_successes(change)
            words.append(f"({direction_forward:+d},{direction_left:+d}) {successes}/{number_of_places}")
        print(f"  {offset:2d}mm: " + "  ".join(words), flush=True)
    print("[집는 높이] 어긋난 거리 0mm. 다섯 자리 가운데 성공한 수")
    for height in HEIGHTS_OF_THE_GRASP_IN_MILLIMETERS:
        change = ChangeOfTheGrasp(forward=0.0, left=0.0, height=height * METERS_PER_MILLIMETER)
        print(f"  {height:2d}mm: {trials.number_of_successes(change)}/{number_of_places}", flush=True)


if __name__ == "__main__":
    main()
