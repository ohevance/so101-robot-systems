"""모션 캡처 파일(BVH)을 읽고, 프레임마다 몸의 관절들의 위치와 방향을 계산한다.

BVH 파일은 두 부분으로 되어 있다. 앞부분은 뼈대다. 관절의 이름, 부모 관절, 부모에서 떨어진 거리, 움직이는 축이 적혀
있다. 뒷부분은 프레임마다 그 축들의 값이다. 카네기멜런 대학의 모션 캡처(mocap.cs.cmu.edu)를 BVH로 바꾼 파일은, 첫
프레임이 양팔을 옆으로 벌리고 T자로 선 자세다.

파일에 적힌 재생 속도(1초의 프레임 수)를 그대로 믿지 않는다. 원래의 파일(AMC)에는 1초에 몇 프레임인지 적혀 있지
않아서, BVH로 바꾼 사람이 모든 파일에 120프레임이라고 적었다. 그런데 대학의 목록에는 1초에 60프레임으로 찍은 것도
있다. 그런 동작은 2배 빠르게 재생된다. 그래서 목록에서 확인한 값을 아래에 적어 두고, 있으면 파일에 적힌 값 대신 쓴다.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy

AXES = "XYZ"
POSITION_CHANNEL_SUFFIX = "position"
ROTATION_CHANNEL_SUFFIX = "rotation"
JOINT_KEYWORDS = ("ROOT", "JOINT")

# 파일의 축은 위가 Y, 앞이 Z, 왼쪽이 X다. 로봇의 축은 위가 Z, 앞이 X, 왼쪽이 Y다.
FILE_TO_ROBOT_AXES = numpy.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# 이 데이터의 길이 1은 1/0.45인치다. 1인치는 0.0254m다.
METERS_PER_FILE_UNIT = 0.0254 / 0.45

# 동작을 한 사람마다 1초에 찍은 프레임 수. 대학의 목록(mocap.cs.cmu.edu/search.php?subjectnumber=61 등)에 framerate로
# 적혀 있다.
SUBJECT_FRAME_RATES_HZ = {"13": 120.0, "36": 120.0, "61": 60.0}


@dataclass(frozen=True)
class SkeletonJoint:
    """뼈대의 관절 하나. 부모가 없으면 parent_index는 -1이다."""

    name: str
    parent_index: int
    offset: numpy.ndarray
    channels: tuple[str, ...]


@dataclass(frozen=True)
class HumanMotion:
    """positions_m[프레임, 관절]은 위치다. rotations[프레임, 관절]은 T자로 선 자세에서 얼마나 돌아갔는지 나타내는 회전
    행렬이다. 둘 다 로봇의 축으로 나타낸다."""

    joint_names: tuple[str, ...]
    positions_m: numpy.ndarray
    rotations: numpy.ndarray
    frame_period_s: float

    def get_position_m(self, name: str) -> numpy.ndarray:
        return self.positions_m[:, self.joint_names.index(name)]

    def get_rotation(self, name: str) -> numpy.ndarray:
        return self.rotations[:, self.joint_names.index(name)]


class SkeletonReader:
    """파일의 앞부분(HIERARCHY)을 단어(token) 단위로 읽어서 관절의 목록을 만든다."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.joints: list[SkeletonJoint] = []
        self.next_token_index = 0

    def take_token(self) -> str:
        token = self.tokens[self.next_token_index]
        self.next_token_index += 1
        return token

    def take_numbers(self, count: int) -> numpy.ndarray:
        numbers = []
        for _ in range(count):
            numbers.append(float(self.take_token()))
        return numpy.array(numbers)

    def read_joints(self) -> list[SkeletonJoint]:
        parents = [-1]
        while self.next_token_index < len(self.tokens):
            token = self.take_token()
            if token in JOINT_KEYWORDS:
                self.read_joint(parents[-1])
                parents.append(len(self.joints) - 1)
            elif token == "End":
                self.skip_end_site()
            elif token == "}":
                parents.pop()
        return self.joints

    def read_joint(self, parent_index: int) -> None:
        """읽는 순서: 이름 { OFFSET x y z CHANNELS n 축들."""
        name = self.take_token()
        self.take_token()
        self.take_token()
        offset = self.take_numbers(len(AXES))
        self.take_token()
        channel_count = int(self.take_token())
        channels = []
        for _ in range(channel_count):
            channels.append(self.take_token())
        self.joints.append(SkeletonJoint(name, parent_index, offset, tuple(channels)))

    def skip_end_site(self) -> None:
        """읽는 순서: Site { OFFSET x y z }. 뼈의 끝점은 쓰지 않으므로 건너뛴다."""
        while self.take_token() != "}":
            pass


def compute_axis_rotations(axis: str, angles_deg: numpy.ndarray) -> numpy.ndarray:
    """축 하나를 중심으로 도는 회전 행렬을 프레임마다 만든다."""
    angles_rad = numpy.radians(angles_deg)
    matrices = numpy.zeros((len(angles_deg), len(AXES), len(AXES)))
    axis_index = AXES.index(axis)
    first = (axis_index + 1) % len(AXES)
    second = (axis_index + 2) % len(AXES)
    matrices[:, axis_index, axis_index] = 1.0
    matrices[:, first, first] = numpy.cos(angles_rad)
    matrices[:, second, second] = numpy.cos(angles_rad)
    matrices[:, first, second] = -numpy.sin(angles_rad)
    matrices[:, second, first] = numpy.sin(angles_rad)
    return matrices


def compute_joint_transforms(joint: SkeletonJoint, values: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """부모 관절에서 본 위치와 방향을 계산한다. 회전은 파일에 적힌 순서대로 곱한다."""
    positions = numpy.tile(joint.offset, (len(values), 1))
    rotations = numpy.tile(numpy.eye(len(AXES)), (len(values), 1, 1))
    for column, channel in enumerate(joint.channels):
        axis = channel[0]
        if channel.endswith(POSITION_CHANNEL_SUFFIX):
            positions[:, AXES.index(axis)] += values[:, column]
        elif channel.endswith(ROTATION_CHANNEL_SUFFIX):
            rotations = rotations @ compute_axis_rotations(axis, values[:, column])
    return positions, rotations


def compute_forward_kinematics(
    joints: list[SkeletonJoint], values: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """골반에서 시작해 손끝과 발끝까지 차례로 더해서, 모든 관절의 위치와 방향을 파일의 축으로 계산한다(순기구학)."""
    positions = numpy.zeros((len(values), len(joints), len(AXES)))
    rotations = numpy.zeros((len(values), len(joints), len(AXES), len(AXES)))
    first_column = 0
    for joint_index, joint in enumerate(joints):
        last_column = first_column + len(joint.channels)
        local_positions, local_rotations = compute_joint_transforms(joint, values[:, first_column:last_column])
        first_column = last_column
        if joint.parent_index < 0:
            positions[:, joint_index] = local_positions
            rotations[:, joint_index] = local_rotations
            continue
        parent_rotations = rotations[:, joint.parent_index]
        positions[:, joint_index] = positions[:, joint.parent_index] + numpy.einsum(
            "fij,fj->fi", parent_rotations, local_positions
        )
        rotations[:, joint_index] = parent_rotations @ local_rotations
    return positions, rotations


def get_frame_period_s(path: Path, file_frame_period_s: float) -> float:
    """목록에서 확인한 사람이면 목록의 값을 쓰고, 아니면 파일에 적힌 값을 쓴다. 파일의 이름은 '사람의 번호_동작의
    번호'다."""
    subject = path.stem.partition("_")[0]
    if subject in SUBJECT_FRAME_RATES_HZ:
        return 1.0 / SUBJECT_FRAME_RATES_HZ[subject]
    return file_frame_period_s


def read_motion_file(path: Path) -> HumanMotion:
    """BVH 파일 하나를 읽는다. 첫 프레임(T자로 선 자세)도 들어 있다."""
    hierarchy, motion = path.read_text(encoding="utf-8", errors="replace").split("MOTION")
    joints = SkeletonReader(hierarchy.split()).read_joints()
    lines = motion.strip().splitlines()
    frame_period_s = get_frame_period_s(path, float(lines[1].split(":")[1]))
    rows = []
    for line in lines[2:]:
        rows.append([float(token) for token in line.split()])
    positions, rotations = compute_forward_kinematics(joints, numpy.array(rows))
    axis_matrix = FILE_TO_ROBOT_AXES
    rotations_from_first_pose = rotations @ rotations[:1].transpose(0, 1, 3, 2)
    return HumanMotion(
        joint_names=tuple(joint.name for joint in joints),
        positions_m=positions @ axis_matrix.T * METERS_PER_FILE_UNIT,
        rotations=axis_matrix @ rotations_from_first_pose @ axis_matrix.T,
        frame_period_s=frame_period_s,
    )
