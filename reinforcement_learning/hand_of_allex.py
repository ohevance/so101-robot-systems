"""ALLEX의 오른손과 정육면체만 있는 장면을, 공개된 ALLEX 모델(MJCF)에서 만든다.

공개 모델은 상반신 전체다(움직이는 관절 60개). 손 안에서 물체를 돌리는 데 쓰는 것은 오른손뿐이라, 손바닥부터 떼어 낸다.
- 모터 15개와, 끝마디 다섯 개를 앞마디에 묶는 식(equality)은 모델의 것을 그대로 쓴다.
- 손가락의 충돌 모양(볼록한 메시)은 그 메시에 맞춘 캡슐로 바꾼다. 수천 벌을 함께 셈하려면 단순한 모양이라야 한다.
  손바닥은 굽은 모양이 중요해서 메시를 그대로 둔다.
- 공개된 모델에는 마찰이 적혀 있지 않다. LEAP 손의 과제에 공개된 값을 쓴다.
- 손목은 세상에 고정한다. 손바닥이 위를 보게 하고, 손가락 쪽으로 조금, 엄지 쪽으로 조금 기울인다.

LEAP 손의 과제에서 고친 것은 둘이다.
- 손이 작아 정육면체를 한 변 7cm에서 5cm로 줄인다. 밀도는 같다.
- 모터의 버티는 힘(kp)을 모델에 적힌 값의 10분의 1로 낮춘다. 40과 20이 4와 2 N·m/rad가 되어 LEAP 손(3)과 비슷해진다.
  물리를 셈하는 간격은 10ms에서 5ms로 줄인다. 모델의 값 그대로는 39g짜리 정육면체를 다루기에 너무 세어, 시뮬레이션이
  실제에 없는 잔떨림을 만든다. 정육면체를 돌린 것도 떨어뜨린 것도 그 잔떨림이었다. 10ms마다 셈할 때 25초에 4.3바퀴를
  돌던 움직임이 5ms마다 셈하면 0.0바퀴였다. 힘을 낮춘 손은 5ms와 2.5ms의 결과가 같다.

모델의 파일은 저장소에 넣지 않는다(메시의 사용 허락이 따로 있다). 실행할 때 공개된 저장소에서 받은 것을 읽는다.
"""

import copy
import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import mujoco
from hand_of_the_task import (
    FRICTION_OF_THE_LINKS,
    FRICTION_OF_THE_TIPS,
    CubeInTheHand,
    HandOfTheTask,
    ViewOfTheHand,
    put_the_cube,
    put_the_light_and_the_background,
    put_the_sensors_of_the_cube,
    words_of,
)

NAME_OF_ALLEX = "ALLEX의 오른손"
NAME_OF_THE_PALM = "R_Palm_Link"
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
END_OF_THE_NAME_OF_A_TIP = "_Distal_Link"
HEIGHT_OF_THE_WRIST = 0.3
DEPTH_OF_A_DROP = 0.05
CUBE = CubeInTheHand(side=0.05, mass=0.0394)
TIMES_OF_THE_STIFFNESS = 0.1
SECONDS_OF_A_PHYSICS_STEP = 0.005
VIEW = ViewOfTheHand(
    point_it_looks_at=(0.12, -0.01, HEIGHT_OF_THE_WRIST + 0.02), distance=0.31, azimuth=180.0, elevation=-62.0
)
CLASS_OF_THE_LOOKS = "visual"
CLASS_OF_THE_CONTACTS = "collision"


@dataclass(frozen=True)
class PoseToHoldTheCube:
    """정육면체를 받쳐 드는 자세. 각도의 단위는 rad다."""

    # 손바닥이 똑바로 위를 보는 것에서 얼마나 기울이는가.
    toward_the_fingers: float
    toward_the_thumb: float
    # 정육면체를 어디에서 떨어뜨리는가(m). 손목에서 손가락 쪽으로, 그리고 옆으로.
    place_of_the_cube: tuple[float, float]
    # 모터마다의 처음 각도.
    angles: tuple[float, ...]


# 정육면체를 떨어뜨리는 높이: 손목에서 이만큼 위에 아랫면이 온다(m).
HEIGHT_OF_THE_CUBE_OVER_THE_WRIST = 0.055
# 정육면체를 받쳐 드는 처음 자세. 사람이 정한 것이 아니라 시뮬레이션에서 찾은 것이다(find_a_pose_to_hold_the_cube.py).
# 정육면체는 손가락의 뿌리 쪽에 놓인다. 손바닥의 안쪽에 놓이면 손가락이 닿지 않는다.
POSE = PoseToHoldTheCube(
    toward_the_fingers=0.03,
    toward_the_thumb=0.47,
    place_of_the_cube=(0.101, -0.008),
    angles=(
        -0.95, 0.86, 0.87,  # 엄지: 벌림(yaw), 뿌리(CMC), 첫 마디(MCP)
        -0.15, 0.57, 1.09,  # 검지: 벌림(ABAD), 뿌리(MCP), 가운데(PIP)
        -0.20, 0.66, 0.61,  # 중지: 벌림(ABAD), 뿌리(MCP), 가운데(PIP)
        -0.19, 0.42, 0.90,  # 약지: 벌림(ABAD), 뿌리(MCP), 가운데(PIP)
        -0.07, 0.56, 1.13,  # 소지: 벌림(ABAD), 뿌리(MCP), 가운데(PIP)
    ),
)  # fmt: skip


def product_of(first: tuple[float, ...], second: tuple[float, ...]) -> tuple[float, ...]:
    """두 회전을 잇는다(쿼터니언의 곱). second를 먼저, first를 나중에 돌린다."""
    a_w, a_x, a_y, a_z = first
    b_w, b_x, b_y, b_z = second
    return (
        a_w * b_w - a_x * b_x - a_y * b_y - a_z * b_z,
        a_w * b_x + a_x * b_w + a_y * b_z - a_z * b_y,
        a_w * b_y - a_x * b_z + a_y * b_w + a_z * b_x,
        a_w * b_z + a_x * b_y - a_y * b_x + a_z * b_w,
    )


def turn_of_the_palm(pose: PoseToHoldTheCube) -> tuple[float, ...]:
    """모델에서 손가락은 아래를, 손바닥은 앞을 본다. 앞을 위로 눕힌 다음 두 방향으로 기울인다."""
    half_of_the_pitch = (pose.toward_the_fingers - math.pi / 2) / 2
    half_of_the_roll = pose.toward_the_thumb / 2
    lying = (math.cos(half_of_the_pitch), 0.0, math.sin(half_of_the_pitch), 0.0)
    rolled = (math.cos(half_of_the_roll), math.sin(half_of_the_roll), 0.0, 0.0)
    return product_of(rolled, lying)


def start_of_the_cube(pose: PoseToHoldTheCube) -> tuple[float, float, float]:
    return (*pose.place_of_the_cube, HEIGHT_OF_THE_WRIST + HEIGHT_OF_THE_CUBE_OVER_THE_WRIST + CUBE.side / 2)


def geoms_with_their_bodies(palm: ElementTree.Element) -> list[tuple[ElementTree.Element, ElementTree.Element]]:
    pairs = []
    for body in palm.iter("body"):
        for geom in body.findall("geom"):
            pairs.append((body, geom))
    return pairs


def change_the_fingers_into_capsules(palm: ElementTree.Element) -> None:
    """메시에 가장 가까운 캡슐은 MuJoCo가 모델을 읽을 때 찾는다. 이름은 <마디의 이름>_<번호>로 붙인다."""
    for body in palm.iter("body"):
        if body.get("name") == NAME_OF_THE_PALM:
            continue
        shapes = [geom for geom in body.findall("geom") if geom.get("class") == CLASS_OF_THE_CONTACTS]
        for number, geom in enumerate(shapes, start=1):
            geom.set("type", "capsule")
            geom.set("name", f"{body.get('name')}_{number}")


def put_the_frictions(palm: ElementTree.Element) -> None:
    for body, geom in geoms_with_their_bodies(palm):
        if geom.get("class") != CLASS_OF_THE_CONTACTS:
            continue
        friction = FRICTION_OF_THE_LINKS
        if body.get("name").endswith(END_OF_THE_NAME_OF_A_TIP):
            friction = FRICTION_OF_THE_TIPS
        geom.set("friction", str(friction))


def take_the_looks_off(palm: ElementTree.Element) -> None:
    """겉모습은 배우는 데 쓰지 않는다. 영상을 만들 때만 남긴다."""
    for body, geom in geoms_with_their_bodies(palm):
        if geom.get("class") == CLASS_OF_THE_LOOKS:
            body.remove(geom)


def xml_of_the_scene(file_of_allex: Path, pose: PoseToHoldTheCube, *, with_the_looks: bool) -> str:
    """손과 정육면체만 있는 장면의 MJCF."""
    allex = ElementTree.parse(file_of_allex).getroot()
    palm = copy.deepcopy(next(body for body in allex.iter("body") if body.get("name") == NAME_OF_THE_PALM))
    change_the_fingers_into_capsules(palm)
    put_the_frictions(palm)
    if not with_the_looks:
        take_the_looks_off(palm)

    scene = ElementTree.Element("mujoco", model="right hand of ALLEX")
    folder_of_the_meshes = (file_of_allex.parent / "../meshes").resolve()
    ElementTree.SubElement(scene, "compiler", angle="radian", autolimits="true", meshdir=str(folder_of_the_meshes))
    ElementTree.SubElement(scene, "option", integrator="implicitfast")
    scene.append(copy.deepcopy(allex.find("default")))
    put_the_assets(allex, palm, scene)
    if with_the_looks:
        put_the_light_and_the_background(scene)
    world = ElementTree.SubElement(scene, "worldbody")
    ElementTree.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
    # 손목의 관절이 있던 자리를 세상의 한 점에 고정하고 돌린다. 손바닥은 모델에서처럼 거기에서 9.5cm 떨어져 있다.
    turn = turn_of_the_palm(pose)
    wrist = ElementTree.SubElement(world, "frame", pos=words_of((0.0, 0.0, HEIGHT_OF_THE_WRIST)), quat=words_of(turn))
    wrist.append(palm)
    put_the_cube(world, CUBE, start_of_the_cube(pose))
    put_the_motors_and_the_couplings(allex, palm, scene)
    leave_out_the_contacts_at_the_roots(palm, scene)
    put_the_sensors(scene)
    return ElementTree.tostring(scene, encoding="unicode")


def put_the_assets(allex: ElementTree.Element, palm: ElementTree.Element, scene: ElementTree.Element) -> None:
    """손이 쓰는 메시와 재질만 옮긴다."""
    names_of_the_meshes = {geom.get("mesh") for _, geom in geoms_with_their_bodies(palm)}
    assets = ElementTree.SubElement(scene, "asset")
    for item in allex.find("asset"):
        if item.tag == "material" or item.get("name") in names_of_the_meshes:
            assets.append(copy.deepcopy(item))


def put_the_motors_and_the_couplings(
    allex: ElementTree.Element, palm: ElementTree.Element, scene: ElementTree.Element
) -> None:
    joints = {joint.get("name") for joint in palm.iter("joint")}
    motors = ElementTree.SubElement(scene, "actuator")
    for motor in allex.find("actuator"):
        if motor.get("joint") in joints:
            motors.append(copy.deepcopy(motor))
    couplings = ElementTree.SubElement(scene, "equality")
    for coupling in allex.find("equality"):
        if coupling.get("joint1") in joints:
            couplings.append(copy.deepcopy(coupling))


def leave_out_the_contacts_at_the_roots(palm: ElementTree.Element, scene: ElementTree.Element) -> None:
    """손바닥과 손가락의 첫 마디는 서로 닿지 않는 것으로 한다.

    MuJoCo는 이어진 두 마디의 접촉을 셈하지 않는다. 그런데 앞의 것이 세상에 고정되어 있으면 셈한다. 떼어 낸 손에서는
    손바닥이 그렇게 되어, 전신 모델에는 없던 접촉이 다섯 손가락의 뿌리에서 늘 생긴다. 전신 모델과 같게 되돌린다.
    """
    contacts = ElementTree.SubElement(scene, "contact")
    for first_link in palm.findall("body"):
        ElementTree.SubElement(contacts, "exclude", body1=NAME_OF_THE_PALM, body2=first_link.get("name"))


def name_of_the_sensor_of(finger: str) -> str:
    return f"{finger.lower()}_tip_position"


def put_the_sensors(scene: ElementTree.Element) -> None:
    sensors = ElementTree.SubElement(scene, "sensor")
    put_the_sensors_of_the_cube(sensors)
    for finger in FINGERS:
        tip = f"R_{finger}{END_OF_THE_NAME_OF_A_TIP}"
        ElementTree.SubElement(sensors, "framepos", name=name_of_the_sensor_of(finger), objtype="xbody", objname=tip)


def shapes_of_the_tips(model: mujoco.MjModel) -> tuple[int, ...]:
    """손끝의 마디에 붙은 충돌 모양들. 겉모습은 아무것과도 닿지 않게 되어 있다(contype이 0)."""
    tips = []
    for shape in range(model.ngeom):
        name_of_the_body = model.body(model.geom_bodyid[shape]).name
        if model.geom_contype[shape] > 0 and name_of_the_body.endswith(END_OF_THE_NAME_OF_A_TIP):
            tips.append(shape)
    return tuple(tips)


def soften_the_motors(model: mujoco.MjModel) -> None:
    """버티는 힘(kp)을 낮춘다. 늦추는 힘(kv)은 그 제곱근만큼 낮춰, 목표에 다가가 멈추는 모양(감쇠비)을 지킨다."""
    model.actuator_gainprm[:, 0] *= TIMES_OF_THE_STIFFNESS
    model.actuator_biasprm[:, 1] *= TIMES_OF_THE_STIFFNESS
    model.actuator_biasprm[:, 2] *= math.sqrt(TIMES_OF_THE_STIFFNESS)


def hand_of_allex(
    file_of_allex: Path, *, with_the_looks: bool = False, pose: PoseToHoldTheCube = POSE
) -> HandOfTheTask:
    model = mujoco.MjModel.from_xml_string(xml_of_the_scene(file_of_allex, pose, with_the_looks=with_the_looks))
    soften_the_motors(model)
    return HandOfTheTask(
        name=NAME_OF_ALLEX,
        model=model,
        cube=CUBE,
        home=pose.angles,
        start_of_the_cube=start_of_the_cube(pose),
        height_of_a_dropped_cube=HEIGHT_OF_THE_WRIST - DEPTH_OF_A_DROP,
        seconds_of_a_physics_step=SECONDS_OF_A_PHYSICS_STEP,
        tips=shapes_of_the_tips(model),
        sensors_of_the_tips=tuple(name_of_the_sensor_of(finger) for finger in FINGERS),
        view=VIEW,
    )
