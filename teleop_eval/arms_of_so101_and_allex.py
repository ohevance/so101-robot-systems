"""SO-101의 팔과 ALLEX 모델의 오른팔을 같은 방법으로 잰다: 관절, 마디의 길이, 손이 닿는 거리.

리타겟팅(한 로봇의 움직임을 구조가 다른 로봇의 움직임으로 옮기는 일)을 하기 전에 두 팔을 견준다.
두 팔은 관절의 수도, 놓인 순서도, 길이도 다르다. 그래서 관절끼리 맞대지 않고, 팔마다 네 점을 같은 방법으로 정해 맞댄다.

  어깨의 점    위팔을 돌리는 관절의 축 위에서, 어깨의 첫 관절의 축에 가장 가까운 점
  팔꿈치의 점  어깨의 점에서 팔꿈치 관절의 축에 내린 수선의 발
  손목의 점    팔꿈치의 점에서 손목 관절의 축에 내린 수선의 발
  손의 점      로봇 파일이 정해 둔 손의 기준점(SO-101은 gripperframe, ALLEX는 손바닥 R_Palm_Link의 원점)

좌표는 두 로봇 파일의 것을 그대로 쓴다. 둘 다 x는 앞, y는 왼쪽, z는 위이고 단위는 m다.
ALLEX 모델은 fetch_allex_model.sh로 받는다. 메시 파일은 다시 나눠 줄 수 없어(MESHES-LICENSE) 저장소에 넣지 않는다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy

FOLDER_OF_THIS_FILE = Path(__file__).resolve().parent
FOLDER_OF_THE_REPOSITORY = FOLDER_OF_THIS_FILE.parent
FOLDER_OF_THE_SO101_MODEL = (
    FOLDER_OF_THE_REPOSITORY / "reinforcement_learning" / "external" / "mujoco_menagerie" / "robotstudio_so101"
)
FOLDER_OF_THE_ALLEX_MODEL = FOLDER_OF_THIS_FILE / "external" / "allex_model" / "mjcf"

# 로봇만 든 파일로 재고, 조명과 바닥이 든 파일(scene.xml)로 그림을 그린다.
NAME_OF_THE_SO101_FILE = "so101.xml"
NAME_OF_THE_ALLEX_FILE = "ALLEX.xml"
NAME_OF_THE_SCENE_FILE = "scene.xml"

KIND_OF_POINT_SITE = "site"
KIND_OF_POINT_BODY = "body"

# 닿는 자리의 테두리는 어깨에서 손을 보는 방향을 3도씩 나눠 잰다. 자세가 20개보다 적게 떨어진 방향은 빼 둔다.
DEGREES_OF_ONE_DIRECTION = 3.0
FEWEST_POSES_IN_ONE_DIRECTION = 20
LOWEST_DIRECTION_IN_DEGREES = -90.0
HIGHEST_DIRECTION_IN_DEGREES = 90.0

# 두 축이 나란한지 가르는 값. 두 축 사이 각도의 사인의 제곱이 이보다 작으면 나란하다고 본다.
SMALLEST_SINE_SQUARED_OF_TWO_AXES_THAT_MEET = 1e-9


@dataclass(frozen=True)
class ArmToMeasure:
    """팔 하나를 재는 데 필요한 이름들. 이름은 모두 로봇 파일에 있는 것이다. 관절은 어깨에서 손목의 순서다."""

    name_of_the_robot: str
    names_of_the_joints: tuple[str, ...]
    name_of_the_first_joint_of_the_shoulder: str
    name_of_the_joint_that_turns_the_upper_arm: str
    name_of_the_joint_of_the_elbow: str
    name_of_the_joint_of_the_wrist: str
    kind_of_the_hand_point: str
    name_of_the_hand_point: str


# SO-101: 어깨를 돌리는 관절(shoulder_pan)과 드는 관절(shoulder_lift)의 축은 만나지 않는다(약 3cm 떨어져 있다).
# 위팔은 드는 관절의 축을 중심으로 돌므로 어깨의 점은 그 축 위에 잡는다.
ARM_OF_SO101 = ArmToMeasure(
    name_of_the_robot="SO-101",
    names_of_the_joints=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    name_of_the_first_joint_of_the_shoulder="shoulder_pan",
    name_of_the_joint_that_turns_the_upper_arm="shoulder_lift",
    name_of_the_joint_of_the_elbow="elbow_flex",
    name_of_the_joint_of_the_wrist="wrist_flex",
    kind_of_the_hand_point=KIND_OF_POINT_SITE,
    name_of_the_hand_point="gripperframe",
)

# ALLEX의 오른팔: 어깨의 세 축(Pitch, Roll, Yaw)이 한 점에서 만난다. 그 점이 어깨의 점이다.
# 손목은 세 관절 가운데 손바닥 바로 앞의 것(Pitch)으로 잰다.
RIGHT_ARM_OF_ALLEX = ArmToMeasure(
    name_of_the_robot="ALLEX",
    names_of_the_joints=(
        "R_Shoulder_Pitch_Joint",
        "R_Shoulder_Roll_Joint",
        "R_Shoulder_Yaw_Joint",
        "R_Elbow_Joint",
        "R_Wrist_Yaw_Joint",
        "R_Wrist_Roll_Joint",
        "R_Wrist_Pitch_Joint",
    ),
    name_of_the_first_joint_of_the_shoulder="R_Shoulder_Pitch_Joint",
    name_of_the_joint_that_turns_the_upper_arm="R_Shoulder_Yaw_Joint",
    name_of_the_joint_of_the_elbow="R_Elbow_Joint",
    name_of_the_joint_of_the_wrist="R_Wrist_Pitch_Joint",
    kind_of_the_hand_point=KIND_OF_POINT_BODY,
    name_of_the_hand_point="R_Palm_Link",
)


@dataclass(frozen=True)
class PointFixedToABody:
    """몸체 하나에 붙어 함께 움직이는 점. 자리는 그 몸체의 좌표로 적는다."""

    number_of_the_body: int
    place_in_the_body: numpy.ndarray


@dataclass(frozen=True)
class PointsFixedToAnArm:
    """어깨, 팔꿈치, 손목의 점을 저마다의 몸체에 붙인 것. 손의 점은 로봇 파일에 이미 몸체에 붙어 있다."""

    shoulder: PointFixedToABody
    elbow: PointFixedToABody
    wrist: PointFixedToABody


@dataclass(frozen=True)
class FourPointsOfAnArm:
    """팔 하나의 네 점(어깨, 팔꿈치, 손목, 손)의 좌표. 로봇 파일의 좌표이고 단위는 m다."""

    shoulder: numpy.ndarray
    elbow: numpy.ndarray
    wrist: numpy.ndarray
    hand: numpy.ndarray


@dataclass(frozen=True)
class LengthsOfAnArm:
    """네 점 사이의 거리 셋. 단위는 m다."""

    upper_arm: float
    forearm: float
    hand: float

    def total(self) -> float:
        return self.upper_arm + self.forearm + self.hand


@dataclass(frozen=True)
class ReachOfAnArm:
    """무작위 자세 여러 개에서 잰, 어깨의 점에서 본 손의 점.

    가로는 어깨의 점을 지나는 수직선에서의 수평 거리, 세로는 어깨의 점에서의 높이, 거리는 둘을 합친 곧은 거리다.
    """

    horizontal_distances: numpy.ndarray
    heights: numpy.ndarray
    distances: numpy.ndarray

    def farthest(self) -> float:
        return float(self.distances.max())

    def nearest(self) -> float:
        return float(self.distances.min())


@dataclass(frozen=True)
class OutlineOfTheReach:
    """손이 닿는 자리의 테두리. 어깨에서 손을 보는 방향(수평에서 올려다본 각도)마다 가장 가까운 거리와 가장 먼 거리다.

    무작위 자세가 너무 적게 떨어진 방향은 넣지 않는다.
    """

    angles_in_degrees: numpy.ndarray
    nearest_distances: numpy.ndarray
    farthest_distances: numpy.ndarray


def unit_vector(vector: numpy.ndarray) -> numpy.ndarray:
    return vector / numpy.linalg.norm(vector)


def foot_of_the_perpendicular(
    point: numpy.ndarray, point_on_the_axis: numpy.ndarray, direction_of_the_axis: numpy.ndarray
) -> numpy.ndarray:
    """점에서 축(직선)에 내린 수선의 발. 축 위에서 그 점에 가장 가까운 점이다."""
    direction = unit_vector(direction_of_the_axis)
    distance_along_the_axis = float(numpy.dot(point - point_on_the_axis, direction))
    return point_on_the_axis + distance_along_the_axis * direction


def point_on_the_second_axis_nearest_to_the_first_axis(
    point_on_the_first: numpy.ndarray,
    direction_of_the_first: numpy.ndarray,
    point_on_the_second: numpy.ndarray,
    direction_of_the_second: numpy.ndarray,
) -> numpy.ndarray:
    """둘째 축 위에서 첫째 축에 가장 가까운 점. 두 축이 만나면 만나는 점이다.

    두 축이 나란하면 가장 가까운 점이 하나로 정해지지 않는다.
    그때는 첫째 축의 기준점에서 둘째 축에 내린 수선의 발을 돌려준다.
    """
    first = unit_vector(direction_of_the_first)
    second = unit_vector(direction_of_the_second)
    cosine_between_the_axes = float(numpy.dot(first, second))
    sine_squared_between_the_axes = 1.0 - cosine_between_the_axes * cosine_between_the_axes
    if sine_squared_between_the_axes < SMALLEST_SINE_SQUARED_OF_TWO_AXES_THAT_MEET:
        return foot_of_the_perpendicular(point_on_the_first, point_on_the_second, second)
    from_the_second_to_the_first = point_on_the_first - point_on_the_second
    along_the_first = float(numpy.dot(first, from_the_second_to_the_first))
    along_the_second = float(numpy.dot(second, from_the_second_to_the_first))
    distance_along_the_second = (
        along_the_second - cosine_between_the_axes * along_the_first
    ) / sine_squared_between_the_axes
    return point_on_the_second + distance_along_the_second * second


def read_the_model(file_of_the_model: Path) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(file_of_the_model))


def addresses_of_the_joints(model: mujoco.MjModel, arm: ArmToMeasure) -> list[int]:
    """팔의 관절마다, 그 각도가 MuJoCo의 자세 배열(qpos)에서 놓인 자리."""
    addresses = []
    for name in arm.names_of_the_joints:
        addresses.append(int(model.joint(name).qposadr[0]))
    return addresses


def limits_of_the_joints(model: mujoco.MjModel, arm: ArmToMeasure) -> tuple[numpy.ndarray, numpy.ndarray]:
    """팔의 관절마다 움직일 수 있는 가장 작은 각도와 가장 큰 각도(라디안)."""
    lowest = []
    highest = []
    for name in arm.names_of_the_joints:
        lower_limit, upper_limit = model.joint(name).range
        lowest.append(float(lower_limit))
        highest.append(float(upper_limit))
    return numpy.array(lowest), numpy.array(highest)


def put_the_arm_in_the_pose(
    model: mujoco.MjModel, data: mujoco.MjData, addresses: list[int], angles: numpy.ndarray
) -> None:
    """팔의 관절을 준 각도로 놓고, 몸체와 관절 축의 자리를 다시 계산한다. 힘과 속도는 계산하지 않는다."""
    for address, angle in zip(addresses, angles, strict=True):
        data.qpos[address] = angle
    mujoco.mj_kinematics(model, data)


def anchor_and_axis_of_the_joint(
    model: mujoco.MjModel, data: mujoco.MjData, name_of_the_joint: str
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """관절 축 위의 한 점과 축의 방향. 지금 자세에서의 값이다."""
    number_of_the_joint = model.joint(name_of_the_joint).id
    return data.xanchor[number_of_the_joint].copy(), data.xaxis[number_of_the_joint].copy()


def place_in_the_world(data: mujoco.MjData, point: PointFixedToABody) -> numpy.ndarray:
    """몸체에 붙은 점이 지금 자세에서 있는 자리(로봇 파일의 좌표)."""
    rotation_of_the_body = data.xmat[point.number_of_the_body].reshape(3, 3)
    return data.xpos[point.number_of_the_body] + rotation_of_the_body @ point.place_in_the_body


def shoulder_point_fixed_to_the_upper_arm(model: mujoco.MjModel, arm: ArmToMeasure) -> PointFixedToABody:
    """어깨의 점을 모든 관절이 0인 자세에서 찾아, 위팔을 돌리는 관절이 달린 몸체에 붙인다.

    자세마다 다시 찾지 않는 까닭: 어깨의 두 축이 나란해지는 자세가 있고(ALLEX는 어깨를 옆으로 105도 든 자세),
    거기서는 '가장 가까운 점'이 하나로 정해지지 않는다. 점은 위팔을 돌리는 축 위에 있으므로 그 몸체와 함께 움직인다.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    point_on_the_first, direction_of_the_first = anchor_and_axis_of_the_joint(
        model, data, arm.name_of_the_first_joint_of_the_shoulder
    )
    point_on_the_second, direction_of_the_second = anchor_and_axis_of_the_joint(
        model, data, arm.name_of_the_joint_that_turns_the_upper_arm
    )
    shoulder = point_on_the_second_axis_nearest_to_the_first_axis(
        point_on_the_first, direction_of_the_first, point_on_the_second, direction_of_the_second
    )
    return point_fixed_to_the_body_of_the_joint(model, data, arm.name_of_the_joint_that_turns_the_upper_arm, shoulder)


def point_fixed_to_the_body_of_the_joint(
    model: mujoco.MjModel, data: mujoco.MjData, name_of_the_joint: str, place: numpy.ndarray
) -> PointFixedToABody:
    """지금 자세에서 place에 있는 점을, 그 관절이 돌리는 몸체에 붙인다."""
    number_of_the_body = int(model.joint(name_of_the_joint).bodyid[0])
    rotation_of_the_body = data.xmat[number_of_the_body].reshape(3, 3)
    place_in_the_body = rotation_of_the_body.T @ (place - data.xpos[number_of_the_body])
    return PointFixedToABody(number_of_the_body=number_of_the_body, place_in_the_body=place_in_the_body)


def points_fixed_to_the_arm(model: mujoco.MjModel, arm: ArmToMeasure) -> PointsFixedToAnArm:
    """어깨, 팔꿈치, 손목의 점을 모든 관절이 0인 자세에서 한 번 찾아, 그 관절이 돌리는 몸체에 붙인다.

    자세마다 수선의 발을 다시 내리면 ALLEX에서는 손목의 점이 손목 축을 따라 움직인다. 팔꿈치와 손목 사이에 축이
    둘 더 있어, 그 축들이 돌면 수선의 발이 옮겨 가기 때문이다. 붙여 두면 점이 팔과 함께만 움직인다.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    shoulder_on_the_arm = shoulder_point_fixed_to_the_upper_arm(model, arm)
    shoulder = place_in_the_world(data, shoulder_on_the_arm)
    point_on_the_axis, direction = anchor_and_axis_of_the_joint(model, data, arm.name_of_the_joint_of_the_elbow)
    elbow = foot_of_the_perpendicular(shoulder, point_on_the_axis, direction)
    point_on_the_axis, direction = anchor_and_axis_of_the_joint(model, data, arm.name_of_the_joint_of_the_wrist)
    wrist = foot_of_the_perpendicular(elbow, point_on_the_axis, direction)
    return PointsFixedToAnArm(
        shoulder=shoulder_on_the_arm,
        elbow=point_fixed_to_the_body_of_the_joint(model, data, arm.name_of_the_joint_of_the_elbow, elbow),
        wrist=point_fixed_to_the_body_of_the_joint(model, data, arm.name_of_the_joint_of_the_wrist, wrist),
    )


def hand_point_of_the_arm(model: mujoco.MjModel, data: mujoco.MjData, arm: ArmToMeasure) -> numpy.ndarray:
    if arm.kind_of_the_hand_point == KIND_OF_POINT_SITE:
        return data.site(arm.name_of_the_hand_point).xpos.copy()
    if arm.kind_of_the_hand_point == KIND_OF_POINT_BODY:
        return data.body(arm.name_of_the_hand_point).xpos.copy()
    message = f"손의 점의 종류를 모릅니다: {arm.kind_of_the_hand_point}"
    raise ValueError(message)


def four_points_of_the_arm(
    model: mujoco.MjModel, data: mujoco.MjData, arm: ArmToMeasure, points_on_the_arm: PointsFixedToAnArm
) -> FourPointsOfAnArm:
    """지금 자세에서의 네 점. put_the_arm_in_the_pose나 mj_kinematics를 부른 뒤에 쓴다."""
    return FourPointsOfAnArm(
        shoulder=place_in_the_world(data, points_on_the_arm.shoulder),
        elbow=place_in_the_world(data, points_on_the_arm.elbow),
        wrist=place_in_the_world(data, points_on_the_arm.wrist),
        hand=hand_point_of_the_arm(model, data, arm),
    )


def lengths_between_the_four_points(points: FourPointsOfAnArm) -> LengthsOfAnArm:
    return LengthsOfAnArm(
        upper_arm=float(numpy.linalg.norm(points.elbow - points.shoulder)),
        forearm=float(numpy.linalg.norm(points.wrist - points.elbow)),
        hand=float(numpy.linalg.norm(points.hand - points.wrist)),
    )


def four_points_in_the_zero_pose(model: mujoco.MjModel, arm: ArmToMeasure) -> FourPointsOfAnArm:
    """모든 관절이 0인 자세(로봇 파일의 기준 자세)에서의 네 점."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return four_points_of_the_arm(model, data, arm, points_fixed_to_the_arm(model, arm))


def reach_of_the_arm(model: mujoco.MjModel, arm: ArmToMeasure, number_of_poses: int, seed: int) -> ReachOfAnArm:
    """팔의 관절을 한계 안에서 고르게 뽑은 자세 여러 개에서, 어깨의 점에서 본 손의 점을 잰다.

    팔이 아닌 관절(허리, 목, 손가락, 반대쪽 팔)은 0에 둔다. 같은 시드면 같은 자세가 나온다.
    몸이나 책상에 부딪히는지는 보지 않는다. 관절의 한계만으로 갈 수 있는 자리다.
    """
    random_numbers = numpy.random.default_rng(seed)
    data = mujoco.MjData(model)
    addresses = addresses_of_the_joints(model, arm)
    lowest, highest = limits_of_the_joints(model, arm)
    shoulder_on_the_arm = shoulder_point_fixed_to_the_upper_arm(model, arm)
    horizontal_distances = numpy.zeros(number_of_poses)
    heights = numpy.zeros(number_of_poses)
    distances = numpy.zeros(number_of_poses)
    for number_of_the_pose in range(number_of_poses):
        angles = random_numbers.uniform(lowest, highest)
        put_the_arm_in_the_pose(model, data, addresses, angles)
        from_the_shoulder = hand_point_of_the_arm(model, data, arm) - place_in_the_world(data, shoulder_on_the_arm)
        horizontal_distances[number_of_the_pose] = numpy.hypot(from_the_shoulder[0], from_the_shoulder[1])
        heights[number_of_the_pose] = from_the_shoulder[2]
        distances[number_of_the_pose] = numpy.linalg.norm(from_the_shoulder)
    return ReachOfAnArm(horizontal_distances=horizontal_distances, heights=heights, distances=distances)


def outline_of_the_reach(reach: ReachOfAnArm) -> OutlineOfTheReach:
    """무작위 자세의 점들에서 테두리를 뽑는다.

    점을 그대로 찍으면 점이 드문 곳이 닿지 못하는 곳처럼 보인다. 어깨가 세 방향으로 도는 팔은 어깨의 바로 위와 아래에
    자세가 덜 떨어지기 때문이다. 방향마다 가장 가까운 점과 가장 먼 점만 보면 점의 많고 적음에 덜 흔들린다.
    """
    directions = numpy.degrees(numpy.arctan2(reach.heights, reach.horizontal_distances))
    number_of_directions = round(
        (HIGHEST_DIRECTION_IN_DEGREES - LOWEST_DIRECTION_IN_DEGREES) / DEGREES_OF_ONE_DIRECTION
    )
    angles = []
    nearest_distances = []
    farthest_distances = []
    for number_of_the_direction in range(number_of_directions):
        lowest = LOWEST_DIRECTION_IN_DEGREES + number_of_the_direction * DEGREES_OF_ONE_DIRECTION
        highest = lowest + DEGREES_OF_ONE_DIRECTION
        distances_in_this_direction = reach.distances[(directions >= lowest) & (directions < highest)]
        if len(distances_in_this_direction) < FEWEST_POSES_IN_ONE_DIRECTION:
            continue
        angles.append((lowest + highest) / 2.0)
        nearest_distances.append(float(distances_in_this_direction.min()))
        farthest_distances.append(float(distances_in_this_direction.max()))
    return OutlineOfTheReach(
        angles_in_degrees=numpy.array(angles),
        nearest_distances=numpy.array(nearest_distances),
        farthest_distances=numpy.array(farthest_distances),
    )
