"""ROS 2가 읽는 로봇의 설명이 시뮬레이션의 로봇과 같은지 본다.

설명(URDF)의 글만 읽어 링크의 자리를 셈하고, MuJoCo가 같은 관절 각도에서 셈한 자리와 견준다.
"""

import math
from xml.etree import ElementTree

import mujoco
import numpy
import pytest
from description_of_the_so101 import (
    LINKS_OF_THE_BODIES,
    NAME_OF_THE_CAMERA_FRAME,
    NAME_OF_THE_HAND,
    description_of_the_arm,
    roll_pitch_yaw_of,
)
from numpy.typing import NDArray
from so101_table_environment import build_the_model_of_the_environment
from so101_table_scene import (
    NAME_OF_THE_GRIPPER_SITE,
    NAME_OF_THE_WRIST_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
)
from write_the_description_of_the_so101 import FILE_OF_THE_DESCRIPTION, text_of_the_description

A_TENTH_OF_A_MICROMETER = 1e-7
SEED = 4


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def turn_about(axis: int, angle: float) -> NDArray[numpy.float64]:
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == 0:
        return numpy.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    if axis == 1:
        return numpy.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    return numpy.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def rotation_of(rpy: tuple[float, float, float]) -> NDArray[numpy.float64]:
    """URDF의 약속: 어미의 x축, y축, z축을 차례로 돈다."""
    roll, pitch, yaw = rpy
    return turn_about(2, yaw) @ turn_about(1, pitch) @ turn_about(0, roll)


def numbers_in(text: str) -> tuple[float, ...]:
    return tuple(float(word) for word in text.split())


def places_of_the_links(
    robot: ElementTree.Element, angles: dict[str, float]
) -> dict[str, tuple[NDArray[numpy.float64], NDArray[numpy.float64]]]:
    """뿌리(base_link)에서 본 링크마다의 자리와 회전. 관절은 어미가 먼저 나오는 차례로 적혀 있다."""
    places = {"base_link": (numpy.zeros(3), numpy.eye(3))}
    for joint in robot.findall("joint"):
        position_of_the_parent, rotation_of_the_parent = places[joint.find("parent").get("link")]
        origin = joint.find("origin")
        position = position_of_the_parent + rotation_of_the_parent @ numpy.array(numbers_in(origin.get("xyz")))
        rotation = rotation_of_the_parent @ rotation_of(numbers_in(origin.get("rpy")))
        if joint.get("type") == "revolute":
            assert numbers_in(joint.find("axis").get("xyz")) == (0.0, 0.0, 1.0)
            rotation = rotation @ turn_about(2, angles[joint.get("name")])
        places[joint.find("child").get("link")] = (position, rotation)
    return places


def test_every_link_is_where_the_simulation_puts_it(model: mujoco.MjModel) -> None:
    robot = description_of_the_arm(model)
    data = mujoco.MjData(model)
    random_numbers = numpy.random.default_rng(SEED)
    for _ in range(20):
        angles = {}
        for name in NAMES_OF_THE_ARM_JOINTS:
            lowest, highest = model.joint(name).range
            angles[name] = float(random_numbers.uniform(lowest, highest))
            data.joint(name).qpos[0] = angles[name]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        places = places_of_the_links(robot, angles)
        base = data.body("base")
        base_rotation = base.xmat.reshape(3, 3)
        for body, link in LINKS_OF_THE_BODIES.items():
            position, rotation = places[link]
            expected_position = base_rotation.T @ (data.body(body).xpos - base.xpos)
            expected_rotation = base_rotation.T @ data.body(body).xmat.reshape(3, 3)
            assert position == pytest.approx(expected_position, abs=A_TENTH_OF_A_MICROMETER), link
            assert rotation == pytest.approx(expected_rotation, abs=1e-6), link
        hand_position, _ = places[NAME_OF_THE_HAND]
        hand_in_the_simulation = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        assert hand_position == pytest.approx(
            base_rotation.T @ (hand_in_the_simulation - base.xpos), abs=A_TENTH_OF_A_MICROMETER
        )


def test_the_camera_frame_looks_along_its_own_z(model: mujoco.MjModel) -> None:
    """ROS의 카메라 좌표계는 z가 보는 쪽, x가 화면의 오른쪽, y가 아래쪽이다. MuJoCo의 카메라는 -z를 본다."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    places = places_of_the_links(description_of_the_arm(model), dict.fromkeys(NAMES_OF_THE_ARM_JOINTS, 0.0))
    _, rotation = places[NAME_OF_THE_CAMERA_FRAME]
    base_rotation = data.body("base").xmat.reshape(3, 3)
    camera_in_the_simulation = base_rotation.T @ data.camera(NAME_OF_THE_WRIST_CAMERA).xmat.reshape(3, 3)
    assert rotation[:, 2] == pytest.approx(-camera_in_the_simulation[:, 2], abs=1e-6)
    assert rotation[:, 0] == pytest.approx(camera_in_the_simulation[:, 0], abs=1e-6)
    assert rotation[:, 1] == pytest.approx(-camera_in_the_simulation[:, 1], abs=1e-6)


def test_the_limits_of_the_joints_are_those_of_the_model(model: mujoco.MjModel) -> None:
    robot = description_of_the_arm(model)
    for name in NAMES_OF_THE_ARM_JOINTS:
        limit = robot.find(f"joint[@name='{name}']/limit")
        lowest, highest = model.joint(name).range
        assert float(limit.get("lower")) == pytest.approx(lowest)
        assert float(limit.get("upper")) == pytest.approx(highest)


def test_the_masses_add_up_to_the_arm_of_the_model(model: mujoco.MjModel) -> None:
    robot = description_of_the_arm(model)
    mass = sum(float(element.get("value")) for element in robot.iter("mass"))
    assert mass == pytest.approx(float(model.body("base").subtreemass[0]), abs=1e-6)


def test_the_arm_of_the_description_is_as_hard_to_move(model: mujoco.MjModel) -> None:
    """설명(URDF)을 MuJoCo로 다시 읽어, 관절을 돌리기 어려운 정도(질량 행렬)를 견준다.

    무게와 무게중심과 관성 가운데 하나라도 틀리면 달라진다.
    """
    text = ElementTree.tostring(description_of_the_arm(model), encoding="unicode")
    arm_of_the_description = mujoco.MjModel.from_xml_string(text)
    addresses = [int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
    addresses_in_the_description = [
        int(arm_of_the_description.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS
    ]
    random_numbers = numpy.random.default_rng(SEED)
    for _ in range(20):
        angles = {}
        for name in NAMES_OF_THE_ARM_JOINTS:
            angles[name] = float(random_numbers.uniform(*model.joint(name).range))
        expected = mass_matrix_at(model, angles)[numpy.ix_(addresses, addresses)]
        # 회전자의 관성(armature)은 링크의 무게가 아니라 모터의 값이라 설명에는 없다.
        expected = expected - numpy.diag(model.dof_armature[addresses])
        found = mass_matrix_at(arm_of_the_description, angles)
        found = found[numpy.ix_(addresses_in_the_description, addresses_in_the_description)]
        assert found == pytest.approx(expected, abs=2e-7)


def mass_matrix_at(model: mujoco.MjModel, angles: dict[str, float]) -> NDArray[numpy.float64]:
    data = mujoco.MjData(model)
    for name, angle in angles.items():
        data.joint(name).qpos[0] = angle
    mujoco.mj_forward(model, data)
    matrix = numpy.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, matrix)
    return matrix


@pytest.mark.parametrize("pitch", [-math.pi / 2, -0.4, 0.0, 1.2, math.pi / 2])
def test_the_three_angles_give_the_same_rotation_back(pitch: float) -> None:
    """±90도에서는 roll과 yaw가 하나로 겹친다. 그때도 돌린 결과는 같아야 한다."""
    rotation = rotation_of((0.3, pitch, -1.1))
    assert rotation_of(roll_pitch_yaw_of(rotation)) == pytest.approx(rotation, abs=1e-6)


def test_the_file_in_the_repository_is_the_one_that_is_computed() -> None:
    assert FILE_OF_THE_DESCRIPTION.read_text(encoding="utf-8") == text_of_the_description()
