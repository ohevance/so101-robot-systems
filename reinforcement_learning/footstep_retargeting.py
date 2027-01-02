"""사람의 동작을 보고 로봇이 발을 디딜 위치를 정한다.

사람의 발 위치를 다리 길이의 비율로 줄인다. 줄이기만 하면 바닥을 딛고 있는 발은 그대로 멈춰 있다(멈춘 점에 비율을
곱해도 멈춘 점이다). 다만 로봇은 골반이 넓어서, 줄인 위치를 그대로 쓰면 두 발이 서로 닿는다. 그래서 발마다 바깥쪽으로
조금 옮긴다. 옮기는 방향은 몸이 향하는 방향을 따라 바꾸지만, 발이 바닥을 딛고 있는 동안에는 바꾸지 않는다. 바꾸면 그
발이 미끄러진다.
"""

from dataclasses import dataclass

import numpy
from motion_capture_file import HumanMotion

# 1초에 50프레임. MuJoCo Playground의 과제가 쓰는 간격이다.
FRAME_RATE_HZ = 50.0
SMOOTHING_WIDTH_S = 0.02
MAX_STANCE_FOOT_SPEED_MPS = 0.15
STANCE_HEIGHT_MARGIN_M = 0.03
FLAT_FOOT_HEIGHT_MARGIN_M = 0.01
MIN_STANCE_DURATION_S = 0.10
# 바닥을 딛고 있는 프레임들의 발목 높이에서 낮은 쪽의 값을 쓴다. 발끝으로 선 프레임이 섞여 있어도, 발바닥이 다 닿았을
# 때의 높이가 나온다.
STANCE_HEIGHT_PERCENTILE = 25
ANKLE_NAMES = ("LeftFoot", "RightFoot")
TOE_NAMES = ("LeftToeBase", "RightToeBase")
HIP_NAMES = ("LeftUpLeg", "RightUpLeg")
KNEE_NAMES = ("LeftLeg", "RightLeg")
SIDE_SIGNS = (1.0, -1.0)


@dataclass(frozen=True)
class RobotDimensions:
    """로봇의 크기. 로봇 모델에서 측정한다."""

    leg_length_m: float
    hip_half_width_m: float
    ankle_height_m: float
    pelvis_height_above_hips_m: float


@dataclass(frozen=True)
class Footsteps:
    """로봇의 크기에 맞춘 골반과 발의 위치. foot_positions_m과 is_stance는 [프레임, 왼쪽/오른쪽]의 순서다. is_stance는
    발이 바닥을 딛고 있으면 참이다."""

    pelvis_positions_m: numpy.ndarray
    foot_positions_m: numpy.ndarray
    is_stance: numpy.ndarray


def smooth_over_frames(values: numpy.ndarray, width_frames: float) -> numpy.ndarray:
    """앞뒤 프레임과 가중 평균을 내서 떨림을 줄인다. 가중치는 가우스 함수이고, width_frames는 그 폭이다."""
    half_window = int(numpy.ceil(3 * width_frames))
    if half_window < 1:
        return values.copy()
    distances = numpy.arange(-half_window, half_window + 1)
    weights = numpy.exp(-0.5 * (distances / width_frames) ** 2)
    weights /= weights.sum()
    padded_values = numpy.concatenate(
        [values[:1].repeat(half_window, axis=0), values, values[-1:].repeat(half_window, axis=0)]
    )
    total = numpy.zeros_like(values)
    for offset_index, weight in enumerate(weights):
        total += weight * padded_values[offset_index : offset_index + len(values)]
    return total


def find_nearest_rotations(matrices: numpy.ndarray) -> numpy.ndarray:
    """평균을 내면서 회전이 아니게 된 행렬마다, 가장 가까운 회전 행렬을 찾는다."""
    left, _, right = numpy.linalg.svd(matrices)
    signs = numpy.ones((*matrices.shape[:-2], 3))
    signs[..., 2] = numpy.linalg.det(left @ right)
    return left * signs[..., None, :] @ right


def resample_motion(motion: HumanMotion, frame_rate_hz: float = FRAME_RATE_HZ) -> HumanMotion:
    """첫 프레임(T자로 선 자세)을 빼고, 떨림을 줄인 다음, 정해 둔 간격의 프레임으로 바꾼다."""
    smoothing_width_frames = SMOOTHING_WIDTH_S / motion.frame_period_s
    positions_m = smooth_over_frames(motion.positions_m[1:], smoothing_width_frames)
    rotations = smooth_over_frames(motion.rotations[1:], smoothing_width_frames)
    last_time_s = (len(positions_m) - 1) * motion.frame_period_s
    times_s = numpy.arange(0.0, last_time_s, 1.0 / frame_rate_hz)
    source_frames = times_s / motion.frame_period_s
    previous_frames = numpy.floor(source_frames).astype(int)
    next_frames = numpy.minimum(previous_frames + 1, len(positions_m) - 1)
    interpolation_weights = source_frames - previous_frames
    position_weights = interpolation_weights[:, None, None]
    rotation_weights = interpolation_weights[:, None, None, None]
    return HumanMotion(
        joint_names=motion.joint_names,
        positions_m=(1.0 - position_weights) * positions_m[previous_frames]
        + position_weights * positions_m[next_frames],
        rotations=find_nearest_rotations(
            (1.0 - rotation_weights) * rotations[previous_frames] + rotation_weights * rotations[next_frames]
        ),
        frame_period_s=1.0 / frame_rate_hz,
    )


def compute_speeds_mps(positions_m: numpy.ndarray, frame_period_s: float) -> numpy.ndarray:
    """점이 움직이는 속력(m/s)을 계산한다."""
    return numpy.linalg.norm(numpy.gradient(positions_m, frame_period_s, axis=0), axis=1)


def remove_short_stances(is_stance: numpy.ndarray, min_frame_count: int) -> numpy.ndarray:
    """너무 짧게 디딘 구간은 디딘 것으로 보지 않는다."""
    result = is_stance.copy()
    for first, last in find_true_intervals(is_stance):
        if last - first < min_frame_count:
            result[first:last] = False
    return result


def find_true_intervals(flags: numpy.ndarray) -> list[tuple[int, int]]:
    """참이 이어지는 구간들을 찾는다. 구간마다 (첫 번호, 마지막 번호의 다음 번호)를 돌려준다."""
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate([[False], flags, [False]]).astype(int)))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True))


def compute_stance_height_m(positions_m: numpy.ndarray, speeds_mps: numpy.ndarray) -> float:
    """바닥을 딛고 있을 때의 높이를 계산한다."""
    return float(numpy.percentile(positions_m[speeds_mps < MAX_STANCE_FOOT_SPEED_MPS, 2], STANCE_HEIGHT_PERCENTILE))


def detect_stance_frames(motion: HumanMotion, side: int) -> numpy.ndarray:
    """발목이나 발끝이 바닥 가까이에서 멈춰 있는 프레임을 찾는다."""
    is_stance = numpy.zeros(len(motion.positions_m), dtype=bool)
    for name in (ANKLE_NAMES[side], TOE_NAMES[side]):
        positions_m = motion.get_position_m(name)
        speeds_mps = compute_speeds_mps(positions_m, motion.frame_period_s)
        is_low = positions_m[:, 2] < compute_stance_height_m(positions_m, speeds_mps) + STANCE_HEIGHT_MARGIN_M
        is_stance |= is_low & (speeds_mps < MAX_STANCE_FOOT_SPEED_MPS)
    return remove_short_stances(is_stance, round(MIN_STANCE_DURATION_S / motion.frame_period_s))


def hold_angles_during_stance(angles: numpy.ndarray, is_stance: numpy.ndarray) -> numpy.ndarray:
    """발이 바닥을 딛고 있는 동안에는 그 구간의 평균 각도로 고정하고, 그 사이는 일정하게 바꾼다."""
    key_frames = []
    key_angles = []
    for first, last in find_true_intervals(is_stance):
        mean_angle = float(numpy.mean(angles[first:last]))
        key_frames.extend([first, last - 1])
        key_angles.extend([mean_angle, mean_angle])
    if not key_frames:
        return angles.copy()
    return numpy.interp(numpy.arange(len(angles)), key_frames, key_angles)


def compute_foot_rotations(motion: HumanMotion, side: int, is_stance: numpy.ndarray) -> numpy.ndarray:
    """발의 방향을 계산한다. 발바닥을 바닥에 다 붙이고 섰을 때 평평하게 나오도록 바로잡는다.

    T자로 선 자세의 발은 실제로 바닥을 딛고 선 발과 방향이 몇 도 다르다. 발목이 가장 낮을 때(발바닥이 다 닿았을 때)
    발에서 본 위쪽 방향을 찾아서, 그 방향이 실제로 위를 향하게 돌린다.
    """
    name = ANKLE_NAMES[side]
    rotations = motion.get_rotation(name)
    ankle_positions_m = motion.get_position_m(name)
    stance_height_m = compute_stance_height_m(
        ankle_positions_m, compute_speeds_mps(ankle_positions_m, motion.frame_period_s)
    )
    is_flat = is_stance & (ankle_positions_m[:, 2] < stance_height_m + FLAT_FOOT_HEIGHT_MARGIN_M)
    up_direction_in_foot = numpy.mean(rotations[is_flat, 2, :], axis=0)
    up_direction_in_foot /= numpy.linalg.norm(up_direction_in_foot)
    return rotations @ compute_rotation_from_up_to(up_direction_in_foot)


def compute_rotation_from_up_to(direction: numpy.ndarray) -> numpy.ndarray:
    """위쪽(0, 0, 1)을 주어진 방향으로 옮기는 가장 작은 회전을 계산한다."""
    axis = numpy.cross([0.0, 0.0, 1.0], direction)
    cross = numpy.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return numpy.eye(3) + cross + cross @ cross / (1.0 + direction[2])


def compute_leg_length_m(motion: HumanMotion) -> float:
    """사람의 허벅지와 정강이 길이의 합(두 다리의 평균)을 계산한다."""
    leg_lengths_m = []
    for hip, knee, ankle_positions_m in zip(HIP_NAMES, KNEE_NAMES, ANKLE_NAMES, strict=True):
        thigh_length_m = numpy.linalg.norm(motion.get_position_m(knee)[0] - motion.get_position_m(hip)[0])
        shin_length_m = numpy.linalg.norm(motion.get_position_m(ankle_positions_m)[0] - motion.get_position_m(knee)[0])
        leg_lengths_m.append(thigh_length_m + shin_length_m)
    return float(numpy.mean(leg_lengths_m))


def compute_robot_footsteps(motion: HumanMotion, robot_dimensions: RobotDimensions) -> Footsteps:
    """로봇의 크기에 맞춘 골반의 위치와 두 발의 위치를 계산한다."""
    scale = robot_dimensions.leg_length_m / compute_leg_length_m(motion)
    hip_positions_m = [motion.get_position_m(name) for name in HIP_NAMES]
    half_width_m = float(numpy.mean(numpy.linalg.norm(hip_positions_m[0] - hip_positions_m[1], axis=1))) / 2.0
    outward_offset_m = robot_dimensions.hip_half_width_m - scale * half_width_m
    hip_vectors_m = hip_positions_m[0] - hip_positions_m[1]
    headings_rad = numpy.unwrap(numpy.arctan2(-hip_vectors_m[:, 0], hip_vectors_m[:, 1]))
    foot_positions_by_side = []
    stance_flags = []
    stance_heights_m = []
    for side, sign in enumerate(SIDE_SIGNS):
        is_stance = detect_stance_frames(motion, side)
        ankle_positions_m = motion.get_position_m(ANKLE_NAMES[side])
        stance_height_m = compute_stance_height_m(
            ankle_positions_m, compute_speeds_mps(ankle_positions_m, motion.frame_period_s)
        )
        held_headings_rad = hold_angles_during_stance(headings_rad, is_stance)
        foot_positions_m = scale * ankle_positions_m
        foot_positions_m[:, 0] += -sign * outward_offset_m * numpy.sin(held_headings_rad)
        foot_positions_m[:, 1] += sign * outward_offset_m * numpy.cos(held_headings_rad)
        foot_positions_m[:, 2] += robot_dimensions.ankle_height_m - scale * stance_height_m
        foot_positions_by_side.append(foot_positions_m)
        stance_flags.append(is_stance)
        stance_heights_m.append(stance_height_m)
    hip_center_m = (hip_positions_m[0] + hip_positions_m[1]) / 2.0
    pelvis_positions_m = scale * hip_center_m
    pelvis_positions_m[:, 2] += (
        robot_dimensions.ankle_height_m
        - scale * float(numpy.mean(stance_heights_m))
        + robot_dimensions.pelvis_height_above_hips_m
    )
    return Footsteps(
        pelvis_positions_m=pelvis_positions_m,
        foot_positions_m=numpy.stack(foot_positions_by_side, axis=1),
        is_stance=numpy.stack(stance_flags, axis=1),
    )
