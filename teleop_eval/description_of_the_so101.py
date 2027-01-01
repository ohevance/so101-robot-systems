"""MuJoCo의 로봇 모델에서 ROS 2가 읽는 로봇의 설명(URDF)을 셈한다.

시뮬레이션과 ROS 2(좌표 변환, 경로 계획)가 같은 로봇을 보게 하려는 것이다. 따로 받은 URDF를 쓰면 관절의 방향이나 0도의
자리가 어긋나도 알기 어렵다. 링크마다 자리, 무게, 부딪힘을 볼 때 쓰는 모양(직육면체, 공)을 옮긴다.

모델은 MuJoCo Menagerie의 robotstudio_so101(Apache License 2.0)이다. 모양은 그 모델의 충돌용 도형이라 메시 파일이 없어도
된다.
"""

import math
from dataclasses import dataclass
from xml.etree import ElementTree

import mujoco
import numpy
from numpy.typing import NDArray
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAME_OF_THE_WRIST_CAMERA, NAMES_OF_THE_ARM_JOINTS

GROUP_OF_THE_COLLISION_SHAPES = 3
# 모델의 몸체와 URDF의 링크. 손목의 카메라 받침(camera_mount)은 집게에 붙어 움직이지 않으므로 집게의 링크에 넣는다.
LINKS_OF_THE_BODIES = {
    "base": "base_link",
    "shoulder": "shoulder_link",
    "upper_arm": "upper_arm_link",
    "lower_arm": "lower_arm_link",
    "wrist": "wrist_link",
    "gripper": "gripper_link",
    "moving_jaw_so101_v1": "moving_jaw_link",
}
NAME_OF_THE_HAND = "hand"
NAME_OF_THE_CAMERA_FRAME = "wrist_camera_optical"
# 모터가 낼 수 있는 가장 큰 토크(Nm)와 빈 채로 도는 속도(rad/s). STS3215 12V 판의 값이다(30kg·cm, 0.222초/60도).
LARGEST_TORQUE = 2.94
FASTEST_SPEED = 4.7
DIGITS = 9
# 이보다 큰 pitch의 사인은 ±90도로 본다. 그때는 roll과 yaw가 하나로 겹쳐, roll을 0으로 둔다.
SINE_OF_A_LOCKED_PITCH = 1.0 - 1e-9


@dataclass(frozen=True)
class Placement:
    """어미 좌표계에서 본 자리와 회전 행렬."""

    position: NDArray[numpy.float64]
    rotation: NDArray[numpy.float64]


def rotation_from(quaternion: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
    matrix = numpy.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion / numpy.linalg.norm(quaternion))
    return matrix.reshape(3, 3)


def roll_pitch_yaw_of(rotation: NDArray[numpy.float64]) -> tuple[float, float, float]:
    """URDF가 쓰는 세 각도. 어미의 x, y, z축을 차례로 돈다."""
    sine_of_the_pitch = -rotation[2, 0]
    if abs(sine_of_the_pitch) > SINE_OF_A_LOCKED_PITCH:
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
        return 0.0, math.copysign(math.pi / 2, sine_of_the_pitch), yaw
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return roll, math.asin(sine_of_the_pitch), yaw


def text_of(values: object) -> str:
    numbers = []
    for value in values:
        rounded = round(float(value), DIGITS)
        # -0.0과 0.0이 섞이면 같은 모델에서 다른 글이 나온다.
        numbers.append(repr(rounded + 0.0))
    return " ".join(numbers)


def add_the_origin(parent: ElementTree.Element, placement: Placement) -> None:
    ElementTree.SubElement(
        parent, "origin", xyz=text_of(placement.position), rpy=text_of(roll_pitch_yaw_of(placement.rotation))
    )


def bodies_of_the_link(model: mujoco.MjModel, name_of_the_body: str) -> list[tuple[int, Placement]]:
    """링크 하나가 되는 몸체들: 그 몸체와, 거기에 관절 없이 붙은 것(카메라 받침). 자리는 링크에서 본 것이다."""
    id_of_the_body = int(model.body(name_of_the_body).id)
    bodies = [(id_of_the_body, Placement(numpy.zeros(3), numpy.eye(3)))]
    for child in range(model.nbody):
        is_fixed_to_it = int(model.body_parentid[child]) == id_of_the_body and int(model.body_jntnum[child]) == 0
        if is_fixed_to_it and child != id_of_the_body:
            bodies.append((child, Placement(model.body_pos[child], rotation_from(model.body_quat[child]))))
    return bodies


def add_the_inertia(link: ElementTree.Element, model: mujoco.MjModel, bodies: list[tuple[int, Placement]]) -> None:
    """몸체들의 무게를 하나로 합친다. 저마다의 관성을 함께의 무게중심으로 옮겨 더한다(평행축 정리)."""
    masses = numpy.array([model.body_mass[body] for body, _ in bodies])
    centers = numpy.array([place.position + place.rotation @ model.body_ipos[body] for body, place in bodies])
    center = masses @ centers / numpy.sum(masses)
    inertia = numpy.zeros((3, 3))
    for (body, place), mass, center_of_the_body in zip(bodies, masses, centers, strict=True):
        rotation = place.rotation @ rotation_from(model.body_iquat[body])
        offset = center_of_the_body - center
        inertia += rotation @ numpy.diag(model.body_inertia[body]) @ rotation.T
        inertia += mass * (offset @ offset * numpy.eye(3) - numpy.outer(offset, offset))
    inertial = ElementTree.SubElement(link, "inertial")
    add_the_origin(inertial, Placement(center, numpy.eye(3)))
    ElementTree.SubElement(inertial, "mass", value=text_of([numpy.sum(masses)]))
    ElementTree.SubElement(
        inertial,
        "inertia",
        ixx=text_of([inertia[0, 0]]),
        iyy=text_of([inertia[1, 1]]),
        izz=text_of([inertia[2, 2]]),
        ixy=text_of([inertia[0, 1]]),
        ixz=text_of([inertia[0, 2]]),
        iyz=text_of([inertia[1, 2]]),
    )


def add_the_shapes(link: ElementTree.Element, model: mujoco.MjModel, id_of_the_body: int, body: Placement) -> None:
    """부딪힘을 볼 때와 화면에 그릴 때 쓰는 모양. body는 링크에서 본 그 몸체의 자리다."""
    for index in range(model.ngeom):
        is_of_the_body = int(model.geom_bodyid[index]) == id_of_the_body
        is_a_shape = int(model.geom_group[index]) == GROUP_OF_THE_COLLISION_SHAPES
        if not (is_of_the_body and is_a_shape):
            continue
        placement = Placement(
            body.position + body.rotation @ model.geom_pos[index],
            body.rotation @ rotation_from(model.geom_quat[index]),
        )
        for purpose in ("visual", "collision"):
            element = ElementTree.SubElement(link, purpose)
            add_the_origin(element, placement)
            add_the_geometry(ElementTree.SubElement(element, "geometry"), model, index)


def add_the_geometry(geometry: ElementTree.Element, model: mujoco.MjModel, index: int) -> None:
    kind = int(model.geom_type[index])
    size = model.geom_size[index]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        ElementTree.SubElement(geometry, "box", size=text_of(2.0 * size))
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        ElementTree.SubElement(geometry, "sphere", radius=text_of([size[0]]))
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        # URDF에는 양 끝이 둥근 기둥이 없다. 둥근 끝까지의 길이를 가진 기둥으로 둔다.
        length = 2.0 * (size[1] + size[0])
        ElementTree.SubElement(geometry, "cylinder", radius=text_of([size[0]]), length=text_of([length]))
    else:
        raise ValueError(f"옮길 줄 모르는 모양입니다: {mujoco.mjtGeom(kind)}")


def add_the_link(robot: ElementTree.Element, model: mujoco.MjModel, name_of_the_body: str) -> None:
    link = ElementTree.SubElement(robot, "link", name=LINKS_OF_THE_BODIES[name_of_the_body])
    bodies = bodies_of_the_link(model, name_of_the_body)
    add_the_inertia(link, model, bodies)
    for id_of_the_body, placement in bodies:
        add_the_shapes(link, model, id_of_the_body, placement)


def add_the_joint(robot: ElementTree.Element, model: mujoco.MjModel, name_of_the_joint: str) -> None:
    joint_of_the_model = model.joint(name_of_the_joint)
    if numpy.any(joint_of_the_model.pos != 0.0):
        raise ValueError(f"{name_of_the_joint}: 관절이 몸체의 원점에 있지 않으면 이 방법으로 옮길 수 없습니다")
    body = model.body(int(joint_of_the_model.bodyid[0]))
    parent = model.body(int(body.parentid[0]))
    joint = ElementTree.SubElement(robot, "joint", name=name_of_the_joint, type="revolute")
    add_the_origin(joint, Placement(body.pos, rotation_from(body.quat)))
    ElementTree.SubElement(joint, "parent", link=LINKS_OF_THE_BODIES[parent.name])
    ElementTree.SubElement(joint, "child", link=LINKS_OF_THE_BODIES[body.name])
    ElementTree.SubElement(joint, "axis", xyz=text_of(joint_of_the_model.axis))
    lowest, highest = joint_of_the_model.range
    ElementTree.SubElement(
        joint,
        "limit",
        lower=text_of([lowest]),
        upper=text_of([highest]),
        effort=text_of([LARGEST_TORQUE]),
        velocity=text_of([FASTEST_SPEED]),
    )


def add_a_fixed_frame(robot: ElementTree.Element, name: str, name_of_the_link: str, placement: Placement) -> None:
    ElementTree.SubElement(robot, "link", name=name)
    joint = ElementTree.SubElement(robot, "joint", name=f"{name}_joint", type="fixed")
    add_the_origin(joint, placement)
    ElementTree.SubElement(joint, "parent", link=name_of_the_link)
    ElementTree.SubElement(joint, "child", link=name)


def placement_of_the_hand(model: mujoco.MjModel) -> Placement:
    site = model.site(NAME_OF_THE_GRIPPER_SITE)
    return Placement(site.pos.copy(), rotation_from(site.quat))


def placement_of_the_wrist_camera(model: mujoco.MjModel) -> Placement:
    """집게의 링크에서 본 손목 카메라. ROS의 약속대로 z가 보는 쪽, x가 화면의 오른쪽, y가 아래쪽이다.

    MuJoCo의 카메라는 -z를 보고 y가 화면의 위쪽이라, x축으로 180도 돌린다.
    """
    camera = model.camera(NAME_OF_THE_WRIST_CAMERA)
    mount = model.body(int(camera.bodyid[0]))
    rotation_of_the_mount = rotation_from(mount.quat)
    half_turn_about_x = numpy.diag([1.0, -1.0, -1.0])
    return Placement(
        mount.pos + rotation_of_the_mount @ camera.pos,
        rotation_of_the_mount @ rotation_from(camera.quat) @ half_turn_about_x,
    )


def description_of_the_arm(model: mujoco.MjModel) -> ElementTree.Element:
    """링크 일곱, 움직이는 관절 여섯, 손끝과 손목 카메라의 좌표계."""
    robot = ElementTree.Element("robot", name="so101")
    for name_of_the_body in LINKS_OF_THE_BODIES:
        add_the_link(robot, model, name_of_the_body)
    for name_of_the_joint in NAMES_OF_THE_ARM_JOINTS:
        add_the_joint(robot, model, name_of_the_joint)
    add_a_fixed_frame(robot, NAME_OF_THE_HAND, "gripper_link", placement_of_the_hand(model))
    add_a_fixed_frame(robot, NAME_OF_THE_CAMERA_FRAME, "gripper_link", placement_of_the_wrist_camera(model))
    return robot
