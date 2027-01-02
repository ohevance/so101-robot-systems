"""정육면체를 돌리는 과제에서 손마다 다른 값을 모아 둔 모듈. 환경, 학습, 평가, 영상은 모두 여기의 RotationHand를 쓴다.

손은 두 가지다. 공개된 과제가 있는 LEAP 손(leap_hand.py)과, 그 과제를 옮겨서 적용한 ALLEX의 오른손(allex_hand.py)이다.
"""

import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco

CUBE_NAME = "cube"
CUBE_VELOCITY_SIZE = 6

# 마찰 계수. LEAP 손의 공개된 과제에 있는 값이고, ALLEX의 손에도 같은 값을 쓴다. MuJoCo는 닿은 두 물체의 값 가운데 큰
# 값을 쓴다.
CUBE_FRICTION = 0.3
LINK_FRICTION = 0.2
TIP_FRICTION = 0.7
# 정육면체가 닿은 점을 중심으로 제자리에서 도는 것을 막는 마찰(m).
CUBE_TORSIONAL_FRICTION_M = 0.05


@dataclass(frozen=True)
class CubeProperties:
    side_m: float
    mass_kg: float


@dataclass(frozen=True)
class CameraView:
    """영상을 찍는 카메라의 위치와 방향."""

    look_at_point_m: tuple[float, float, float]
    distance_m: float
    azimuth_deg: float
    elevation_deg: float


@dataclass(frozen=True)
class RotationHand:
    """정육면체를 돌릴 손 하나의 모델과 설정."""

    name: str
    model: mujoco.MjModel
    cube: CubeProperties
    # 모터마다의 처음 목표 각도(rad). 손이 정육면체를 받쳐 드는 자세다. 정책의 명령(action)은 이 각도에 더할
    # 변화량이다.
    home_targets_rad: tuple[float, ...]
    initial_cube_position: tuple[float, float, float]
    drop_height_m: float
    # 물리를 계산하는 시간 간격(초). 이 간격을 더 줄여도 결과가 같아야 한다. 모터의 힘이 셀수록 간격이 짧아야 한다.
    physics_timestep_s: float
    # 손끝의 충돌 모양(geom)들의 번호. 이 모양들의 마찰을 환경마다 다르게 바꾼다.
    tip_geom_ids: tuple[int, ...]
    tip_position_sensors: tuple[str, ...]
    camera_view: CameraView

    @property
    def motor_count(self) -> int:
        return self.model.nu

    @property
    def joint_count(self) -> int:
        """손의 관절 수. 모델의 나머지 자유도는 정육면체의 것이다."""
        return self.model.nv - CUBE_VELOCITY_SIZE


def format_mjcf_numbers(numbers: Sequence[float]) -> str:
    return " ".join(f"{number:.9g}" for number in numbers)


def add_cube(world: ElementTree.Element, cube: CubeProperties, position: tuple[float, float, float]) -> None:
    """장면에 정육면체를 넣는다.

    simple="false"로 두어야 무게중심을 정육면체의 가운데에서 옮길 수 있다. MuJoCo는 무게중심이 가운데에 있는 물체를
    빠르게 계산하려고 따로 처리하는데(simple), 그러면 나중에 무게중심을 옮겨도 계산에 반영되지 않는다.
    """
    body = ElementTree.SubElement(world, "body", name=CUBE_NAME, pos=format_mjcf_numbers(position), simple="false")
    ElementTree.SubElement(body, "freejoint", name="cube_freejoint")
    half_side_m = cube.side_m / 2
    ElementTree.SubElement(
        body,
        "geom",
        name=CUBE_NAME,
        type="box",
        size=format_mjcf_numbers((half_side_m, half_side_m, half_side_m)),
        mass=f"{cube.mass_kg:.9g}",
        friction=format_mjcf_numbers((CUBE_FRICTION, CUBE_TORSIONAL_FRICTION_M)),
        rgba="0.16 0.47 0.84 1",
    )


def add_cube_sensors(sensors: ElementTree.Element) -> None:
    for kind, name in (
        ("framepos", "cube_position"),
        ("framequat", "cube_orientation"),
        ("framelinvel", "cube_linvel"),
        ("frameangvel", "cube_angvel"),
    ):
        ElementTree.SubElement(sensors, kind, name=name, objtype="geom", objname=CUBE_NAME)


def add_light_and_background(scene: ElementTree.Element) -> None:
    """영상을 만들 때만 쓴다. 손의 색이 어두워서, 배경을 밝게 하고 앞쪽에서 고르게 빛을 비춘다."""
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
