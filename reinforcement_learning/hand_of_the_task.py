"""정육면체를 돌리는 과제에서 손마다 다른 것을 한데 모은 것. 과제, 학습, 평가, 영상은 이것만 보고 돈다.

손은 둘이다. 공개된 과제가 있는 LEAP 손(hand_of_leap.py)과, 그 과제를 옮겨 간 ALLEX의 오른손(hand_of_allex.py)이다.
"""

import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco

NAME_OF_THE_CUBE = "cube"
NUMBER_OF_SPEEDS_OF_THE_CUBE = 6

# 마찰 계수. LEAP 손의 과제에 공개된 값이고, ALLEX의 손에도 똑같이 쓴다. MuJoCo는 닿은 두 물체의 값 가운데 큰 것을 쓴다.
FRICTION_OF_THE_CUBE = 0.3
FRICTION_OF_THE_LINKS = 0.2
FRICTION_OF_THE_TIPS = 0.7
# 정육면체가 닿은 점에서 제자리로 도는 것을 막는 마찰(m).
TURNING_FRICTION_OF_THE_CUBE = 0.05


@dataclass(frozen=True)
class CubeInTheHand:
    side: float
    mass: float


@dataclass(frozen=True)
class ViewOfTheHand:
    """영상을 찍는 자리. 각도의 단위는 도다."""

    point_it_looks_at: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float


@dataclass(frozen=True)
class HandOfTheTask:
    """정육면체를 돌릴 손 하나."""

    name: str
    model: mujoco.MjModel
    cube: CubeInTheHand
    # 모터마다의 처음 목표(rad). 정육면체를 받쳐 드는 자세다. 행동은 여기에서 얼마나 떨어진 곳을 목표로 삼을지다.
    home: tuple[float, ...]
    start_of_the_cube: tuple[float, float, float]
    height_of_a_dropped_cube: float
    # 물리를 셈하는 간격(초). 이보다 촘촘하게 셈해도 결과가 같아야 한다. 모터가 센 손일수록 촘촘해야 한다.
    seconds_of_a_physics_step: float
    # 손끝의 충돌 모양들의 번호. 이것들의 마찰을 벌마다 바꾼다.
    tips: tuple[int, ...]
    sensors_of_the_tips: tuple[str, ...]
    view: ViewOfTheHand

    @property
    def number_of_motors(self) -> int:
        return self.model.nu

    @property
    def number_of_joints(self) -> int:
        """손의 관절의 수. 모델의 나머지는 정육면체다."""
        return self.model.nv - NUMBER_OF_SPEEDS_OF_THE_CUBE


def words_of(numbers: Sequence[float]) -> str:
    return " ".join(f"{number:.9g}" for number in numbers)


def put_the_cube(world: ElementTree.Element, cube: CubeInTheHand, place: tuple[float, float, float]) -> None:
    """simple="false": 무게중심을 정육면체의 가운데에서 옮길 수 있게 한다. MuJoCo는 가운데에 있는 물체를 빨리 셈하려고
    따로 다루는데(simple), 그러면 나중에 무게중심을 옮겨도 셈에 들어가지 않는다."""
    body = ElementTree.SubElement(world, "body", name=NAME_OF_THE_CUBE, pos=words_of(place), simple="false")
    ElementTree.SubElement(body, "freejoint", name="cube_freejoint")
    half = cube.side / 2
    ElementTree.SubElement(
        body,
        "geom",
        name=NAME_OF_THE_CUBE,
        type="box",
        size=words_of((half, half, half)),
        mass=f"{cube.mass:.9g}",
        friction=words_of((FRICTION_OF_THE_CUBE, TURNING_FRICTION_OF_THE_CUBE)),
        rgba="0.16 0.47 0.84 1",
    )


def put_the_sensors_of_the_cube(sensors: ElementTree.Element) -> None:
    for kind, name in (
        ("framepos", "cube_position"),
        ("framequat", "cube_orientation"),
        ("framelinvel", "cube_linvel"),
        ("frameangvel", "cube_angvel"),
    ):
        ElementTree.SubElement(sensors, kind, name=name, objtype="geom", objname=NAME_OF_THE_CUBE)


def put_the_light_and_the_background(scene: ElementTree.Element) -> None:
    """영상을 만들 때만 쓴다. 손의 색이 어두워서, 배경을 밝게 하고 앞에서 고르게 비춘다."""
    visual = ElementTree.SubElement(scene, "visual")
    ElementTree.SubElement(visual, "headlight", ambient="0.5 0.5 0.5", diffuse="0.7 0.7 0.7", specular="0.2 0.2 0.2")
    ElementTree.SubElement(
        scene.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.94 0.95 0.97",
        rgb2="0.80 0.83 0.88",
        width="512",
        height="512",
    )
