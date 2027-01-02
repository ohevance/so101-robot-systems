"""LEAP 손(손가락 4개, 모터 16개인 공개된 로봇 손)과 정육면체만 있는 장면을, MuJoCo Playground가 공개한 모델로 만든다.

- 관절, 모터, 충돌 모양(상자 36개), 접촉을 계산하지 않는 쌍, 물리 설정은 공개된 모델의 것을 그대로 쓴다.
- 처음 자세, 정육면체의 크기와 무게와 위치, 떨어뜨린 것으로 판단하는 높이는 공개된 과제(LeapCubeRotateZAxis)의 값이다.
- 눈에 보이는 메시(mesh)는 학습에 필요하지 않으므로 뺀다. 영상을 만들 때만 MuJoCo Menagerie의 메시를 넣는다.

모델 파일은 저장소에 넣지 않는다. fetch_leap_hand_model.sh로 받은 파일을 읽는다.
"""

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
from rotation_hand import (
    CameraView,
    CubeProperties,
    RotationHand,
    add_cube,
    add_cube_sensors,
    add_light_and_background,
)

LEAP_HAND_DIRECTORY = Path(__file__).resolve().parent / "external" / "leap_hand"
LEAP_MODEL_PATH = (
    LEAP_HAND_DIRECTORY
    / "playground"
    / "mujoco_playground"
    / "_src"
    / "manipulation"
    / "leap_hand"
    / "xmls"
    / "leap_rh_mjx.xml"
)
VISUAL_MESH_DIRECTORY = LEAP_HAND_DIRECTORY / "menagerie" / "leap_hand" / "assets"

LEAP_HAND_NAME = "LEAP 손"
VISUAL_GEOM_CLASS = "visual"
CUBE = CubeProperties(side_m=0.07, mass_kg=0.108)
INITIAL_CUBE_POSITION = (0.1, 0.0, 0.05)
DROP_HEIGHT_M = -0.05
PHYSICS_TIMESTEP_S = 0.01
HOME_TARGETS_RAD = (
    0.8, 0.0, 0.8, 0.8,  # 검지: 첫 관절, 벌림, 가운데 관절, 끝 관절
    0.8, 0.0, 0.8, 0.8,  # 중지
    0.8, 0.0, 0.8, 0.8,  # 약지
    0.8, 0.8, 0.8, 0.0,  # 엄지
)  # fmt: skip
TIP_NAMES = ("th_tip", "if_tip", "mf_tip", "rf_tip")
CAMERA_VIEW = CameraView(look_at_point_m=(0.08, 0.0, 0.01), distance_m=0.36, azimuth_deg=180.0, elevation_deg=-55.0)


def remove_visual_geoms(scene: ElementTree.Element) -> None:
    for body in scene.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == VISUAL_GEOM_CLASS:
                body.remove(geom)
    scene.remove(scene.find("asset"))


def set_visual_mesh_paths(visual_mesh_directory: Path, scene: ElementTree.Element) -> None:
    """모델에 적힌 메시 파일의 경로는 Playground가 받아 둔 폴더를 가리킨다. 파일 이름만 남기고, 우리가 받은 폴더로
    바꾼다."""
    for mesh in scene.iter("mesh"):
        mesh.set("file", str(visual_mesh_directory / Path(mesh.get("file")).name))


def build_scene_xml(leap_model_path: Path, visual_mesh_directory: Path | None) -> str:
    """손과 정육면체만 있는 장면의 MJCF를 만든다. 메시 폴더를 주지 않으면 눈에 보이는 메시를 뺀다."""
    scene = ElementTree.parse(leap_model_path).getroot()
    # MJX가 접촉을 계산할 때 쓰는 설정이다. 일반 MuJoCo는 쓰지 않는다.
    scene.remove(scene.find("custom"))
    if visual_mesh_directory is None:
        remove_visual_geoms(scene)
    else:
        set_visual_mesh_paths(visual_mesh_directory, scene)
        add_light_and_background(scene)
    add_cube(scene.find("worldbody"), CUBE, INITIAL_CUBE_POSITION)
    sensors = ElementTree.SubElement(scene, "sensor")
    add_cube_sensors(sensors)
    for tip in TIP_NAMES:
        ElementTree.SubElement(sensors, "framepos", name=f"{tip}_position", objtype="site", objname=tip)
    return ElementTree.tostring(scene, encoding="unicode")


def load_leap_hand(leap_model_path: Path = LEAP_MODEL_PATH, *, has_visuals: bool = False) -> RotationHand:
    visual_mesh_directory = None
    if has_visuals:
        visual_mesh_directory = VISUAL_MESH_DIRECTORY
    model = mujoco.MjModel.from_xml_string(build_scene_xml(leap_model_path, visual_mesh_directory))
    return RotationHand(
        name=LEAP_HAND_NAME,
        model=model,
        cube=CUBE,
        home_targets_rad=HOME_TARGETS_RAD,
        initial_cube_position=INITIAL_CUBE_POSITION,
        drop_height_m=DROP_HEIGHT_M,
        physics_timestep_s=PHYSICS_TIMESTEP_S,
        tip_geom_ids=tuple(model.geom(tip).id for tip in TIP_NAMES),
        tip_position_sensors=tuple(f"{tip}_position" for tip in TIP_NAMES),
        camera_view=CAMERA_VIEW,
    )
