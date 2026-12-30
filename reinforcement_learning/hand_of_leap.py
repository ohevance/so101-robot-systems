"""LEAP 손(손가락 넷, 모터 16개인 공개된 로봇 손)과 정육면체만 있는 장면을, MuJoCo Playground가 공개한 모델에서 만든다.

- 관절, 모터, 충돌 모양(상자 36개), 서로 닿지 않는 것으로 하는 짝, 물리의 설정은 모델의 것을 그대로 쓴다.
- 처음 자세, 정육면체의 크기와 무게와 자리, 떨어뜨린 것으로 보는 높이는 공개된 과제(LeapCubeRotateZAxis)의 값이다.
- 겉모습(메시)은 배우는 데 쓰지 않으므로 뺀다. 영상을 만들 때만 MuJoCo Menagerie의 것을 붙인다.

모델의 파일은 저장소에 넣지 않는다. fetch_leap_hand_model.sh가 받은 것을 읽는다.
"""

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
from hand_of_the_task import (
    CubeInTheHand,
    HandOfTheTask,
    ViewOfTheHand,
    put_the_cube,
    put_the_light_and_the_background,
    put_the_sensors_of_the_cube,
)

FOLDER_OF_THE_FETCHED_FILES = Path(__file__).resolve().parent / "external" / "leap_hand"
FILE_OF_LEAP = (
    FOLDER_OF_THE_FETCHED_FILES
    / "playground"
    / "mujoco_playground"
    / "_src"
    / "manipulation"
    / "leap_hand"
    / "xmls"
    / "leap_rh_mjx.xml"
)
FOLDER_OF_THE_LOOKS = FOLDER_OF_THE_FETCHED_FILES / "menagerie" / "leap_hand" / "assets"

NAME_OF_LEAP = "LEAP 손"
CLASS_OF_THE_LOOKS = "visual"
CUBE = CubeInTheHand(side=0.07, mass=0.108)
START_OF_THE_CUBE = (0.1, 0.0, 0.05)
HEIGHT_OF_A_DROPPED_CUBE = -0.05
SECONDS_OF_A_PHYSICS_STEP = 0.01
HOME = (
    0.8, 0.0, 0.8, 0.8,  # 검지: 뿌리, 벌림, 가운데, 끝
    0.8, 0.0, 0.8, 0.8,  # 중지
    0.8, 0.0, 0.8, 0.8,  # 약지
    0.8, 0.8, 0.8, 0.0,  # 엄지
)  # fmt: skip
TIPS = ("th_tip", "if_tip", "mf_tip", "rf_tip")
VIEW = ViewOfTheHand(point_it_looks_at=(0.08, 0.0, 0.01), distance=0.36, azimuth=180.0, elevation=-55.0)


def take_the_looks_off(scene: ElementTree.Element) -> None:
    for body in scene.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == CLASS_OF_THE_LOOKS:
                body.remove(geom)
    scene.remove(scene.find("asset"))


def read_the_looks_from(folder_of_the_looks: Path, scene: ElementTree.Element) -> None:
    """모델에 적힌 메시의 길은 Playground가 받아 둔 폴더의 것이다. 이름만 남기고 우리가 받은 폴더로 바꾼다."""
    for mesh in scene.iter("mesh"):
        mesh.set("file", str(folder_of_the_looks / Path(mesh.get("file")).name))


def xml_of_the_scene(file_of_leap: Path, folder_of_the_looks: Path | None) -> str:
    """손과 정육면체만 있는 장면의 MJCF. 겉모습의 폴더를 주지 않으면 겉모습을 뺀다."""
    scene = ElementTree.parse(file_of_leap).getroot()
    # MJX가 접촉을 셈하는 데 쓰는 설정이다. 보통의 MuJoCo는 쓰지 않는다.
    scene.remove(scene.find("custom"))
    if folder_of_the_looks is None:
        take_the_looks_off(scene)
    else:
        read_the_looks_from(folder_of_the_looks, scene)
        put_the_light_and_the_background(scene)
    put_the_cube(scene.find("worldbody"), CUBE, START_OF_THE_CUBE)
    sensors = ElementTree.SubElement(scene, "sensor")
    put_the_sensors_of_the_cube(sensors)
    for tip in TIPS:
        ElementTree.SubElement(sensors, "framepos", name=f"{tip}_position", objtype="site", objname=tip)
    return ElementTree.tostring(scene, encoding="unicode")


def hand_of_leap(file_of_leap: Path = FILE_OF_LEAP, *, with_the_looks: bool = False) -> HandOfTheTask:
    folder_of_the_looks = None
    if with_the_looks:
        folder_of_the_looks = FOLDER_OF_THE_LOOKS
    model = mujoco.MjModel.from_xml_string(xml_of_the_scene(file_of_leap, folder_of_the_looks))
    return HandOfTheTask(
        name=NAME_OF_LEAP,
        model=model,
        cube=CUBE,
        home=HOME,
        start_of_the_cube=START_OF_THE_CUBE,
        height_of_a_dropped_cube=HEIGHT_OF_A_DROPPED_CUBE,
        seconds_of_a_physics_step=SECONDS_OF_A_PHYSICS_STEP,
        tips=tuple(model.geom(tip).id for tip in TIPS),
        sensors_of_the_tips=tuple(f"{tip}_position" for tip in TIPS),
        view=VIEW,
    )
