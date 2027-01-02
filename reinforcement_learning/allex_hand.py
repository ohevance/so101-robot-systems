"""ALLEX의 오른손과 정육면체만 있는 장면을, 공개된 ALLEX 모델(MJCF)로 만든다.

공개된 모델은 상반신 전체다(움직이는 관절 60개). 손 안에서 물체를 돌리는 데에는 오른손만 필요하므로, 손바닥부터 떼어
낸다.
- 모터 15개와, 손가락 끝마디 5개를 앞마디에 연동하는 식(equality)은 모델의 것을 그대로 쓴다.
- 손가락의 충돌 모양(볼록한 메시)은 그 메시에 맞춘 캡슐로 바꾼다. 환경 수천 개를 동시에 계산하려면 모양이 단순해야
  한다. 손바닥은 굽은 모양이 중요하므로 메시를 그대로 둔다.
- 공개된 모델에는 마찰 계수가 적혀 있지 않다. LEAP 손의 공개된 과제에 있는 값을 쓴다.
- 손목은 공간에 고정한다. 손바닥이 위를 보게 하고, 손가락 쪽과 엄지 쪽으로 조금씩 기울인다.

LEAP 손의 과제에서 바꾼 것은 두 가지다.
- 손이 작아서, 정육면체의 한 변을 7cm에서 5cm로 줄였다. 밀도는 같다.
- 모터의 버티는 힘(강성, kp)을 모델에 적힌 값의 10분의 1로 낮췄다. 40과 20이 4와 2 N·m/rad가 되어 LEAP 손(3)과
  비슷해진다. 물리를 계산하는 시간 간격은 10ms에서 5ms로 줄였다. 모델의 값을 그대로 쓰면 39g인 정육면체를 다루기에
  모터의 힘이 너무 세서, 실제에는 없는 떨림이 시뮬레이션에서 생긴다. 그때는 정육면체를 돌린 것도 떨어뜨린 것도 그
  떨림이었다. 10ms 간격으로 계산할 때 25초에 4.3바퀴를 돌던 움직임이, 5ms 간격으로 계산하면 0.0바퀴였다. 버티는 힘을
  낮춘 손은 5ms와 2.5ms의 결과가 같다.

모델 파일은 저장소에 넣지 않는다(메시에 별도의 사용 허가 조건이 있다). 실행할 때 공개된 저장소에서 받은 파일을 읽는다.
"""

import copy
import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import mujoco
from rotation_hand import (
    LINK_FRICTION,
    TIP_FRICTION,
    CameraView,
    CubeProperties,
    RotationHand,
    add_cube,
    add_cube_sensors,
    add_light_and_background,
    format_mjcf_numbers,
)

ALLEX_HAND_NAME = "ALLEX의 오른손"
PALM_BODY_NAME = "R_Palm_Link"
FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Little")
TIP_BODY_SUFFIX = "_Distal_Link"
WRIST_HEIGHT_M = 0.3
DROP_DEPTH_M = 0.05
CUBE = CubeProperties(side_m=0.05, mass_kg=0.0394)
STIFFNESS_SCALE = 0.1
PHYSICS_TIMESTEP_S = 0.005
CAMERA_VIEW = CameraView(
    look_at_point_m=(0.12, -0.01, WRIST_HEIGHT_M + 0.02), distance_m=0.31, azimuth_deg=180.0, elevation_deg=-62.0
)
VISUAL_GEOM_CLASS = "visual"
COLLISION_GEOM_CLASS = "collision"


@dataclass(frozen=True)
class CubeHoldingPose:
    """손이 정육면체를 받쳐 드는 자세."""

    # 손바닥이 똑바로 위를 보는 방향에서 기울인 각도.
    tilt_toward_fingers_rad: float
    tilt_toward_thumb_rad: float
    # 정육면체를 떨어뜨리는 위치(m): 손목에서 손가락 쪽으로의 거리와 옆으로의 거리.
    cube_position_m: tuple[float, float]
    # 모터마다의 처음 각도.
    joint_angles_rad: tuple[float, ...]


# 정육면체를 떨어뜨리는 높이: 정육면체의 아랫면이 손목에서 이만큼 위에 온다(m).
CUBE_HEIGHT_ABOVE_WRIST_M = 0.055
# 정육면체를 받쳐 드는 처음 자세. 사람이 정한 것이 아니라 시뮬레이션에서 탐색해서 찾은
# 것이다(search_cube_holding_pose.py). 정육면체는 손가락의 첫 관절 쪽에 놓인다. 손바닥의 안쪽에 놓으면 손가락이 닿지
# 않는다.
HOLDING_POSE = CubeHoldingPose(
    tilt_toward_fingers_rad=0.03,
    tilt_toward_thumb_rad=0.47,
    cube_position_m=(0.101, -0.008),
    joint_angles_rad=(
        -0.95, 0.86, 0.87,  # 엄지: 벌림(yaw), 첫 관절(CMC), 둘째 관절(MCP)
        -0.15, 0.57, 1.09,  # 검지: 벌림(ABAD), 첫 관절(MCP), 가운데 관절(PIP)
        -0.20, 0.66, 0.61,  # 중지: 벌림(ABAD), 첫 관절(MCP), 가운데 관절(PIP)
        -0.19, 0.42, 0.90,  # 약지: 벌림(ABAD), 첫 관절(MCP), 가운데 관절(PIP)
        -0.07, 0.56, 1.13,  # 소지: 벌림(ABAD), 첫 관절(MCP), 가운데 관절(PIP)
    ),
)  # fmt: skip


def multiply_quaternions(first: tuple[float, ...], second: tuple[float, ...]) -> tuple[float, ...]:
    """두 회전을 합친다(쿼터니언의 곱). second를 먼저, first를 나중에 적용한다."""
    a_w, a_x, a_y, a_z = first
    b_w, b_x, b_y, b_z = second
    return (
        a_w * b_w - a_x * b_x - a_y * b_y - a_z * b_z,
        a_w * b_x + a_x * b_w + a_y * b_z - a_z * b_y,
        a_w * b_y - a_x * b_z + a_y * b_w + a_z * b_x,
        a_w * b_z + a_x * b_y - a_y * b_x + a_z * b_w,
    )


def compute_palm_quaternion(pose: CubeHoldingPose) -> tuple[float, ...]:
    """모델에서 손가락은 아래를 향하고 손바닥은 앞을 본다. 손바닥이 위를 보도록 눕힌 다음 두 방향으로 기울인다."""
    half_pitch_rad = (pose.tilt_toward_fingers_rad - math.pi / 2) / 2
    half_roll_rad = pose.tilt_toward_thumb_rad / 2
    pitch_quaternion = (math.cos(half_pitch_rad), 0.0, math.sin(half_pitch_rad), 0.0)
    roll_quaternion = (math.cos(half_roll_rad), math.sin(half_roll_rad), 0.0, 0.0)
    return multiply_quaternions(roll_quaternion, pitch_quaternion)


def compute_initial_cube_position(pose: CubeHoldingPose) -> tuple[float, float, float]:
    return (*pose.cube_position_m, WRIST_HEIGHT_M + CUBE_HEIGHT_ABOVE_WRIST_M + CUBE.side_m / 2)


def find_geoms_with_bodies(palm: ElementTree.Element) -> list[tuple[ElementTree.Element, ElementTree.Element]]:
    pairs = []
    for body in palm.iter("body"):
        for geom in body.findall("geom"):
            pairs.append((body, geom))
    return pairs


def convert_finger_geoms_to_capsules(palm: ElementTree.Element) -> None:
    """메시에 가장 가까운 캡슐은 MuJoCo가 모델을 읽을 때 계산한다. 이름은 <마디의 이름>_<번호>로 붙인다."""
    for body in palm.iter("body"):
        if body.get("name") == PALM_BODY_NAME:
            continue
        collision_geoms = [geom for geom in body.findall("geom") if geom.get("class") == COLLISION_GEOM_CLASS]
        for geom_number, geom in enumerate(collision_geoms, start=1):
            geom.set("type", "capsule")
            geom.set("name", f"{body.get('name')}_{geom_number}")


def set_friction(palm: ElementTree.Element) -> None:
    for body, geom in find_geoms_with_bodies(palm):
        if geom.get("class") != COLLISION_GEOM_CLASS:
            continue
        friction = LINK_FRICTION
        if body.get("name").endswith(TIP_BODY_SUFFIX):
            friction = TIP_FRICTION
        geom.set("friction", str(friction))


def remove_visual_geoms(palm: ElementTree.Element) -> None:
    """눈에 보이는 메시는 학습에 쓰지 않는다. 영상을 만들 때만 남긴다."""
    for body, geom in find_geoms_with_bodies(palm):
        if geom.get("class") == VISUAL_GEOM_CLASS:
            body.remove(geom)


def build_scene_xml(allex_model_path: Path, pose: CubeHoldingPose, *, has_visuals: bool) -> str:
    """손과 정육면체만 있는 장면의 MJCF를 만든다."""
    allex = ElementTree.parse(allex_model_path).getroot()
    palm = copy.deepcopy(next(body for body in allex.iter("body") if body.get("name") == PALM_BODY_NAME))
    convert_finger_geoms_to_capsules(palm)
    set_friction(palm)
    if not has_visuals:
        remove_visual_geoms(palm)

    scene = ElementTree.Element("mujoco", model="right hand of ALLEX")
    mesh_directory = (allex_model_path.parent / "../meshes").resolve()
    ElementTree.SubElement(scene, "compiler", angle="radian", autolimits="true", meshdir=str(mesh_directory))
    ElementTree.SubElement(scene, "option", integrator="implicitfast")
    scene.append(copy.deepcopy(allex.find("default")))
    add_assets(allex, palm, scene)
    if has_visuals:
        add_light_and_background(scene)
    world_body = ElementTree.SubElement(scene, "worldbody")
    ElementTree.SubElement(world_body, "light", pos="0 0 2", dir="0 0 -1")
    # 손목 관절이 있던 점을 공간에 고정하고, 그 점을 중심으로 손을 돌린다. 손바닥은 모델에서처럼 그 점에서 9.5cm
    # 떨어져 있다.
    palm_quaternion = compute_palm_quaternion(pose)
    wrist_frame = ElementTree.SubElement(
        world_body,
        "frame",
        pos=format_mjcf_numbers((0.0, 0.0, WRIST_HEIGHT_M)),
        quat=format_mjcf_numbers(palm_quaternion),
    )
    wrist_frame.append(palm)
    add_cube(world_body, CUBE, compute_initial_cube_position(pose))
    add_motors_and_joint_couplings(allex, palm, scene)
    exclude_finger_base_contacts(palm, scene)
    add_sensors(scene)
    return ElementTree.tostring(scene, encoding="unicode")


def add_assets(allex: ElementTree.Element, palm: ElementTree.Element, scene: ElementTree.Element) -> None:
    """손이 쓰는 메시와 재질만 옮긴다."""
    mesh_names = {geom.get("mesh") for _, geom in find_geoms_with_bodies(palm)}
    assets = ElementTree.SubElement(scene, "asset")
    for asset in allex.find("asset"):
        if asset.tag == "material" or asset.get("name") in mesh_names:
            assets.append(copy.deepcopy(asset))


def add_motors_and_joint_couplings(
    allex: ElementTree.Element, palm: ElementTree.Element, scene: ElementTree.Element
) -> None:
    joint_names = {joint.get("name") for joint in palm.iter("joint")}
    motors = ElementTree.SubElement(scene, "actuator")
    for motor in allex.find("actuator"):
        if motor.get("joint") in joint_names:
            motors.append(copy.deepcopy(motor))
    couplings = ElementTree.SubElement(scene, "equality")
    for coupling in allex.find("equality"):
        if coupling.get("joint1") in joint_names:
            couplings.append(copy.deepcopy(coupling))


def exclude_finger_base_contacts(palm: ElementTree.Element, scene: ElementTree.Element) -> None:
    """손바닥과 손가락 첫 마디 사이의 접촉은 계산하지 않는다.

    MuJoCo는 바로 연결된 두 마디의 접촉을 계산하지 않는다. 그런데 앞의 마디가 공간에 고정되어 있으면 계산한다. 떼어 낸
    손에서는 손바닥이 고정되어 있으므로, 상반신 모델에는 없던 접촉이 손가락 5개의 첫 마디에서 항상 생긴다. 상반신
    모델과 같게 만든다.

    """
    contacts = ElementTree.SubElement(scene, "contact")
    for first_link in palm.findall("body"):
        ElementTree.SubElement(contacts, "exclude", body1=PALM_BODY_NAME, body2=first_link.get("name"))


def make_tip_sensor_name(finger: str) -> str:
    return f"{finger.lower()}_tip_position"


def add_sensors(scene: ElementTree.Element) -> None:
    sensors = ElementTree.SubElement(scene, "sensor")
    add_cube_sensors(sensors)
    for finger in FINGER_NAMES:
        tip = f"R_{finger}{TIP_BODY_SUFFIX}"
        ElementTree.SubElement(sensors, "framepos", name=make_tip_sensor_name(finger), objtype="xbody", objname=tip)


def find_tip_geom_ids(model: mujoco.MjModel) -> tuple[int, ...]:
    """손끝 마디에 붙은 충돌 모양들의 번호를 찾는다. 눈에 보이는 메시는 접촉을 계산하지 않는다(contype이 0)."""
    tip_geom_ids = []
    for geom_id in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[geom_id]).name
        if model.geom_contype[geom_id] > 0 and body_name.endswith(TIP_BODY_SUFFIX):
            tip_geom_ids.append(geom_id)
    return tuple(tip_geom_ids)


def reduce_motor_stiffness(model: mujoco.MjModel) -> None:
    """버티는 힘(kp)을 낮춘다. 움직임을 늦추는 힘(kv)은 그 제곱근의 비율로 낮춰서, 목표에 다가가 멈추는 모양(감쇠비)을
    유지한다."""
    model.actuator_gainprm[:, 0] *= STIFFNESS_SCALE
    model.actuator_biasprm[:, 1] *= STIFFNESS_SCALE
    model.actuator_biasprm[:, 2] *= math.sqrt(STIFFNESS_SCALE)


def load_allex_hand(
    allex_model_path: Path, *, has_visuals: bool = False, pose: CubeHoldingPose = HOLDING_POSE
) -> RotationHand:
    model = mujoco.MjModel.from_xml_string(build_scene_xml(allex_model_path, pose, has_visuals=has_visuals))
    reduce_motor_stiffness(model)
    return RotationHand(
        name=ALLEX_HAND_NAME,
        model=model,
        cube=CUBE,
        home_targets_rad=pose.joint_angles_rad,
        initial_cube_position=compute_initial_cube_position(pose),
        drop_height_m=WRIST_HEIGHT_M - DROP_DEPTH_M,
        physics_timestep_s=PHYSICS_TIMESTEP_S,
        tip_geom_ids=find_tip_geom_ids(model),
        tip_position_sensors=tuple(make_tip_sensor_name(finger) for finger in FINGER_NAMES),
        camera_view=CAMERA_VIEW,
    )
