"""사람의 동작에서 로봇이 디딜 자리를 정한다.

사람의 발자국을 다리 길이의 비로 줄인다. 줄이기만 하면 디딘 발은 그대로 멈춰 있다(멈춘 점에 비를 곱해도 멈춘 점이다).
다만 로봇은 골반이 넓어, 줄인 발자국으로는 두 발이 서로 닿는다. 그래서 발마다 바깥쪽으로 조금 옮긴다.
옮기는 방향은 몸이 보는 쪽을 따라 돌지만, 발을 디디고 있는 동안에는 돌리지 않는다. 돌리면 디딘 발이 미끄러진다.
"""

from dataclasses import dataclass

import numpy
from motion_capture_file import MotionOfAPerson

# 1초에 50번. Playground의 과제가 쓰는 간격이다.
FRAMES_IN_A_SECOND = 50.0
SECONDS_TO_SMOOTH = 0.02
SPEED_OF_A_STANDING_FOOT = 0.15
ROOM_ABOVE_THE_GROUND = 0.03
ROOM_OF_A_FLAT_FOOT = 0.01
SHORTEST_STAND = 0.10
# 디딘 프레임의 발목 높이 가운데 낮은 쪽. 발끝으로 선 프레임이 섞여도 발바닥이 다 닿은 높이가 나온다.
PERCENTILE_OF_THE_STANDING_HEIGHT = 25
NAMES_OF_THE_ANKLES = ("LeftFoot", "RightFoot")
NAMES_OF_THE_TOES = ("LeftToeBase", "RightToeBase")
NAMES_OF_THE_HIPS = ("LeftUpLeg", "RightUpLeg")
NAMES_OF_THE_KNEES = ("LeftLeg", "RightLeg")
SIGNS_OF_THE_SIDES = (1.0, -1.0)


@dataclass(frozen=True)
class BodyOfTheRobot:
    """로봇의 크기(m). 로봇 파일에서 잰다."""

    length_of_the_leg: float
    half_width_of_the_hips: float
    height_of_the_ankle: float
    height_of_the_pelvis_above_the_hips: float


@dataclass(frozen=True)
class Footsteps:
    """로봇의 크기로 줄인 자리. feet[프레임, 왼쪽/오른쪽], stands[프레임, 왼쪽/오른쪽]은 디디고 있는가."""

    pelvis: numpy.ndarray
    feet: numpy.ndarray
    stands: numpy.ndarray


def smoothed(values: numpy.ndarray, frames: float) -> numpy.ndarray:
    """앞뒤 프레임과 섞어 떨림을 줄인다(가우스 무게). frames는 무게의 폭이다."""
    reach = int(numpy.ceil(3 * frames))
    if reach < 1:
        return values.copy()
    distances = numpy.arange(-reach, reach + 1)
    weights = numpy.exp(-0.5 * (distances / frames) ** 2)
    weights /= weights.sum()
    longer = numpy.concatenate([values[:1].repeat(reach, axis=0), values, values[-1:].repeat(reach, axis=0)])
    total = numpy.zeros_like(values)
    for number, weight in enumerate(weights):
        total += weight * longer[number : number + len(values)]
    return total


def nearest_rotations(matrices: numpy.ndarray) -> numpy.ndarray:
    """섞어서 어긋난 행렬에 가장 가까운 회전 행렬."""
    left, _, right = numpy.linalg.svd(matrices)
    signs = numpy.ones((*matrices.shape[:-2], 3))
    signs[..., 2] = numpy.linalg.det(left @ right)
    return left * signs[..., None, :] @ right


def at_even_times(motion: MotionOfAPerson, frames_in_a_second: float = FRAMES_IN_A_SECOND) -> MotionOfAPerson:
    """첫 프레임(T자로 선 자세)을 빼고, 떨림을 줄인 뒤, 정해진 간격의 프레임으로 바꾼다."""
    frames_to_smooth = SECONDS_TO_SMOOTH / motion.seconds_of_a_frame
    places = smoothed(motion.places[1:], frames_to_smooth)
    turns = smoothed(motion.turns[1:], frames_to_smooth)
    last_time = (len(places) - 1) * motion.seconds_of_a_frame
    times = numpy.arange(0.0, last_time, 1.0 / frames_in_a_second)
    positions = times / motion.seconds_of_a_frame
    before = numpy.floor(positions).astype(int)
    after = numpy.minimum(before + 1, len(places) - 1)
    share = positions - before
    share_of_places = share[:, None, None]
    share_of_turns = share[:, None, None, None]
    return MotionOfAPerson(
        names=motion.names,
        places=(1.0 - share_of_places) * places[before] + share_of_places * places[after],
        turns=nearest_rotations((1.0 - share_of_turns) * turns[before] + share_of_turns * turns[after]),
        seconds_of_a_frame=1.0 / frames_in_a_second,
    )


def speeds_of(places: numpy.ndarray, seconds_of_a_frame: float) -> numpy.ndarray:
    """점이 움직이는 빠르기(m/s)."""
    return numpy.linalg.norm(numpy.gradient(places, seconds_of_a_frame, axis=0), axis=1)


def without_short_stands(stands: numpy.ndarray, shortest: int) -> numpy.ndarray:
    """너무 짧게 디딘 것은 디딘 것으로 보지 않는다."""
    result = stands.copy()
    for first, last in stretches_of(stands):
        if last - first < shortest:
            result[first:last] = False
    return result


def stretches_of(flags: numpy.ndarray) -> list[tuple[int, int]]:
    """참이 이어지는 구간들의 (처음, 끝의 다음)."""
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate([[False], flags, [False]]).astype(int)))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True))


def standing_height(places: numpy.ndarray, speeds: numpy.ndarray) -> float:
    """디디고 있을 때의 높이."""
    return float(numpy.percentile(places[speeds < SPEED_OF_A_STANDING_FOOT, 2], PERCENTILE_OF_THE_STANDING_HEIGHT))


def frames_where_the_foot_stands(motion: MotionOfAPerson, side: int) -> numpy.ndarray:
    """발목이나 발끝이 바닥 가까이에서 멈춰 있는 프레임."""
    stands = numpy.zeros(len(motion.places), dtype=bool)
    for name in (NAMES_OF_THE_ANKLES[side], NAMES_OF_THE_TOES[side]):
        places = motion.place_of(name)
        speeds = speeds_of(places, motion.seconds_of_a_frame)
        is_low = places[:, 2] < standing_height(places, speeds) + ROOM_ABOVE_THE_GROUND
        stands |= is_low & (speeds < SPEED_OF_A_STANDING_FOOT)
    return without_short_stands(stands, round(SHORTEST_STAND / motion.seconds_of_a_frame))


def held_while_standing(angles: numpy.ndarray, stands: numpy.ndarray) -> numpy.ndarray:
    """디디고 있는 동안에는 그 구간의 평균으로 붙잡고, 그 사이는 곧게 잇는다."""
    frames = []
    values = []
    for first, last in stretches_of(stands):
        average = float(numpy.mean(angles[first:last]))
        frames.extend([first, last - 1])
        values.extend([average, average])
    if not frames:
        return angles.copy()
    return numpy.interp(numpy.arange(len(angles)), frames, values)


def turns_of_the_foot(motion: MotionOfAPerson, side: int, stands: numpy.ndarray) -> numpy.ndarray:
    """발의 방향. 발바닥을 다 붙이고 섰을 때가 평평하도록 바로잡는다.

    T자로 선 자세의 발은 실제로 선 발과 몇 도 다르다. 발목이 가장 낮은 때(발바닥이 다 닿은 때)의 위쪽을 찾아,
    그것이 위가 되게 돌린다.
    """
    name = NAMES_OF_THE_ANKLES[side]
    turns = motion.turn_of(name)
    ankle = motion.place_of(name)
    height = standing_height(ankle, speeds_of(ankle, motion.seconds_of_a_frame))
    is_flat = stands & (ankle[:, 2] < height + ROOM_OF_A_FLAT_FOOT)
    up_seen_from_the_foot = numpy.mean(turns[is_flat, 2, :], axis=0)
    up_seen_from_the_foot /= numpy.linalg.norm(up_seen_from_the_foot)
    return turns @ turn_that_brings_up(up_seen_from_the_foot)


def turn_that_brings_up(direction: numpy.ndarray) -> numpy.ndarray:
    """위쪽(0, 0, 1)을 이 방향으로 가져가는 가장 작은 회전."""
    axis = numpy.cross([0.0, 0.0, 1.0], direction)
    cross = numpy.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return numpy.eye(3) + cross + cross @ cross / (1.0 + direction[2])


def length_of_the_legs(motion: MotionOfAPerson) -> float:
    """사람의 허벅지와 정강이의 길이의 합(두 다리의 평균)."""
    lengths = []
    for hip, knee, ankle in zip(NAMES_OF_THE_HIPS, NAMES_OF_THE_KNEES, NAMES_OF_THE_ANKLES, strict=True):
        thigh = numpy.linalg.norm(motion.place_of(knee)[0] - motion.place_of(hip)[0])
        shin = numpy.linalg.norm(motion.place_of(ankle)[0] - motion.place_of(knee)[0])
        lengths.append(thigh + shin)
    return float(numpy.mean(lengths))


def footsteps_for(motion: MotionOfAPerson, robot: BodyOfTheRobot) -> Footsteps:
    """줄인 골반의 자리와 두 발의 자리."""
    scale = robot.length_of_the_leg / length_of_the_legs(motion)
    hips = [motion.place_of(name) for name in NAMES_OF_THE_HIPS]
    half_width = float(numpy.mean(numpy.linalg.norm(hips[0] - hips[1], axis=1))) / 2.0
    outward = robot.half_width_of_the_hips - scale * half_width
    across = hips[0] - hips[1]
    heading = numpy.unwrap(numpy.arctan2(-across[:, 0], across[:, 1]))
    feet = []
    stands = []
    heights = []
    for side, sign in enumerate(SIGNS_OF_THE_SIDES):
        stand = frames_where_the_foot_stands(motion, side)
        ankle = motion.place_of(NAMES_OF_THE_ANKLES[side])
        height = standing_height(ankle, speeds_of(ankle, motion.seconds_of_a_frame))
        angle = held_while_standing(heading, stand)
        place = scale * ankle
        place[:, 0] += -sign * outward * numpy.sin(angle)
        place[:, 1] += sign * outward * numpy.cos(angle)
        place[:, 2] += robot.height_of_the_ankle - scale * height
        feet.append(place)
        stands.append(stand)
        heights.append(height)
    middle_of_the_hips = (hips[0] + hips[1]) / 2.0
    pelvis = scale * middle_of_the_hips
    pelvis[:, 2] += (
        robot.height_of_the_ankle - scale * float(numpy.mean(heights)) + robot.height_of_the_pelvis_above_the_hips
    )
    return Footsteps(pelvis=pelvis, feet=numpy.stack(feet, axis=1), stands=numpy.stack(stands, axis=1))
