"""시도가 어떻게 끝났든 팔을 시작 자세로 되돌리는 길.

관절을 지금 각도에서 시작 자세로 곧장 옮기면, 상자 안이나 벽 뒤에 있던 손이 벽에 걸려 멈춘다(2026-12-29에 실패한 시도
뒤에 그렇게 멈췄다). 그래서 먼저 손을 그 자리에서 곧장 위로 들고, 그다음에 시작 자세로 간다.

물고 있는 것이 있으면 놓지 않고 옮겨, 정책이 아는 자리에 내려놓고 온다. 고장이 난 자리에서 놓으면 블록이 상자 옆이나 먼
곳에 떨어지고, 학습할 때 본 적이 없는 자리의 블록은 정책이 집지 못한다(2026-12-30에 고장 12번 가운데 3번이 그랬다).

빈손이면 들기 전에 집게를 벌린다. 다문 집게 사이에 상자의 벽 같은 것이 끼어 있을 수 있다.
"""

import mujoco
import numpy
from numpy.typing import NDArray
from so101_hand_follower import (
    NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND,
    SettingsOfTheHandFollower,
    So101HandFollower,
    pitch_of,
)
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS
from so101_table_scene import places_of_the_block
from starting_states_of_the_pick_task import targets_over

# 상자의 벽과 블록보다 넉넉히 높은 손끝의 높이(m)와, 한 번에 드는 높이(m).
HEIGHT_ABOVE_EVERYTHING = 0.15
HEIGHT_OF_ONE_LIFT = 0.01
INDEX_OF_THE_HEIGHT = 2
INDEX_OF_THE_GRIPPER = 5
# 한 변이 3cm인 블록을 놓을 만큼 벌린 각도(rad).
GRIPPER_THAT_HOLDS_NOTHING = 0.8
# 물고 있던 것을 놓을 때의 손끝의 높이(m). 블록을 집을 때의 높이와 같다.
HEIGHT_TO_LET_GO = 0.02
NOT_TURNED = 0.0
# 모든 관절이 시작 자세에서 이만큼(rad) 안에 있으면 와 있는 것이다.
NEAR_ENOUGH = 0.05


def way_to_the_start_pose(model: mujoco.MjModel, angles_now: NDArray[numpy.float64]) -> list[NDArray[numpy.float64]]:
    """빈손으로 돌아가는 길. 차례로 지나갈 관절 각도들이고, 마지막이 시작 자세다."""
    start_pose = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
    if is_at_the_start_pose(angles_now):
        return [start_pose]
    opened = numpy.array(angles_now, dtype=numpy.float64)
    opened[INDEX_OF_THE_GRIPPER] = max(opened[INDEX_OF_THE_GRIPPER], GRIPPER_THAT_HOLDS_NOTHING)
    return [opened, *way_straight_up(model, opened), start_pose]


def is_at_the_start_pose(angles: NDArray[numpy.float64]) -> bool:
    return bool(numpy.max(numpy.abs(angles - START_POSE_OF_THE_ARM_IN_RADIANS)) <= NEAR_ENOUGH)


def way_that_puts_down_what_is_held(
    model: mujoco.MjModel, angles_now: NDArray[numpy.float64], grip: float
) -> list[NDArray[numpy.float64]]:
    """물고 있는 것을 정책이 아는 자리에 내려놓고 시작 자세로 가는 길. grip은 물고 있는 집게에 주던 목표(rad)다."""
    holding = numpy.array(angles_now, dtype=numpy.float64)
    holding[INDEX_OF_THE_GRIPPER] = grip
    way = [holding, *way_straight_up(model, holding), *way_down_to_the_known_place(model, grip)]
    return [*way, *way_to_the_start_pose(model, way[-1])]


def way_down_to_the_known_place(model: mujoco.MjModel, grip: float) -> list[NDArray[numpy.float64]]:
    """내려놓을 자리의 위에서 곧장 내려가는 길."""
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    forward, left = middle_of_the_places_the_policy_knows()
    # 지금 자세가 아니라 시작 자세에서부터 푼다. 팔꿈치가 반대로 꺾인 자세에서 시작하면 답을 찾지 못한다.
    angles = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
    angles[INDEX_OF_THE_GRIPPER] = grip
    way = []
    for height in numpy.arange(HEIGHT_ABOVE_EVERYTHING, HEIGHT_TO_LET_GO, -HEIGHT_OF_ONE_LIFT):
        angles = targets_over(follower, (forward, left, height), NOT_TURNED, angles)
        way.append(angles)
    way.append(targets_over(follower, (forward, left, HEIGHT_TO_LET_GO), NOT_TURNED, angles))
    return way


def middle_of_the_places_the_policy_knows() -> tuple[float, float]:
    """평가의 다섯 자리를 둘러싼 네모의 한가운데(m). 정책은 이 네모의 안에 놓인 블록으로 학습했다.

    정책은 손을 기울여 집으므로, 손을 세워 내려놓으면 블록이 팔 쪽으로 2cm까지 구른다. 그래도 네모의 안쪽이다.
    """
    places = numpy.array(list(places_of_the_block().values()))
    forward, left = (places.min(axis=0) + places.max(axis=0)) / 2
    return float(forward), float(left)


def way_straight_up(model: mujoco.MjModel, angles_now: NDArray[numpy.float64]) -> list[NDArray[numpy.float64]]:
    """손을 그 자리에서 곧장 위로 드는 길. 이미 높이 있으면 비어 있다."""
    # 손의 기울기를 지금 그대로 둔다. 들면서 손목까지 돌리면 벽 사이에서 부딪친다.
    pitch_now = pitch_of(angles_now[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND])
    follower = So101HandFollower(model, SettingsOfTheHandFollower(wanted_pitch=pitch_now))
    place_of_the_hand = follower.place_of_the_hand_at(angles_now)
    angles = angles_now
    way = []
    while place_of_the_hand[INDEX_OF_THE_HEIGHT] < HEIGHT_ABOVE_EVERYTHING:
        place_of_the_hand[INDEX_OF_THE_HEIGHT] += HEIGHT_OF_ONE_LIFT
        answer = follower.angles_that_put_the_hand_on(place_of_the_hand, angles)
        angles = angles.copy()
        angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND] = answer.angles_of_the_four_joints
        way.append(angles)
    return way
