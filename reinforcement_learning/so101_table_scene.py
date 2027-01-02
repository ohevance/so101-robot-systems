"""SO-101과 책상 위의 과제(블록을 집어 상자에 넣기)를 MuJoCo 모델로 만든다.

로봇은 MuJoCo Menagerie의 robotstudio_so101을 fetch_so101_model.sh로 받아 그대로 읽는다.
그 위에 책상, 조명, 위쪽 카메라, 블록, 상자를 더한다. 블록과 상자의 치수는 실제 과제에 쓴 물건의 치수다.

좌표는 로봇 파일의 것을 그대로 쓴다. 원점은 팔의 받침이고, x는 팔의 앞, y는 팔의 왼쪽, z는 위다. 단위는 m, kg이다.
"""

from pathlib import Path

import mujoco

FOLDER_OF_THIS_FILE = Path(__file__).resolve().parent
FILE_OF_THE_SO101_MODEL = FOLDER_OF_THIS_FILE / "external" / "mujoco_menagerie" / "robotstudio_so101" / "so101.xml"

# 로봇 파일에 있는 이름이다. 관절의 이름은 LeRobot이 SO-101의 모터에 붙인 이름과 같다.
NAMES_OF_THE_ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
NAME_OF_THE_GRIPPER_SITE = "gripperframe"
NAME_OF_THE_WRIST_CAMERA = "wrist_cam"

# 이 파일이 더하는 것의 이름이다.
NAME_OF_THE_DESK = "desk"
NAME_OF_THE_TOP_CAMERA = "top"
NAME_OF_THE_BLOCK = "block"
NAME_OF_THE_BOX = "box"

# 실제 과제의 블록: 한 변 3cm의 나무 정육면체. 무게는 판매 페이지에 적힌 15~20g의 가운데 값이다.
SIDE_OF_THE_BLOCK = 0.03
MASS_OF_THE_BLOCK = 0.0175

# 실제 과제의 상자: 종이 상자. 안쪽 15×12×6.5cm, 바깥 16×13×7cm. 긴 변이 팔의 좌우(y)를 향한다.
INNER_LENGTH_OF_THE_BOX_ALONG_X = 0.12
INNER_LENGTH_OF_THE_BOX_ALONG_Y = 0.15
INNER_HEIGHT_OF_THE_BOX = 0.065
THICKNESS_OF_THE_BOX_WALL = 0.005
THICKNESS_OF_THE_BOX_FLOOR = 0.005

# 아래 두 자리는 실제 책상에서 자로 재기 전의 값이다(12월 12일의 사진 한 장으로 어림함).
# 실제 팔을 쓰는 날에 받침에서의 거리를 재서 이 두 줄을 바꾼다.
PLACE_TWO_OF_THE_BLOCK = (0.25, 0.0)
CENTER_OF_THE_BOX = (0.25, 0.20)

# 블록 자리 다섯 곳은 2번 자리에서 블록의 개수로 센 거리만큼 떨어져 있다(수집 때 정한 배치).
ONE_AND_A_HALF_BLOCKS = 1.5 * SIDE_OF_THE_BLOCK
THREE_BLOCKS = 3.0 * SIDE_OF_THE_BLOCK

# 위쪽 카메라도 실제 카메라의 자리를 재기 전의 값이다. 책상을 똑바로 내려다보고, 화면의 위쪽이 팔의 앞(x)이다.
POSITION_OF_THE_TOP_CAMERA = (0.18, 0.05, 0.60)
QUATERNION_OF_THE_TOP_CAMERA = (0.7071068, 0.0, 0.0, -0.7071068)
VERTICAL_FIELD_OF_VIEW_OF_THE_TOP_CAMERA_IN_DEGREES = 60.0

POSITION_OF_THE_LIGHT = (0.2, 0.0, 1.5)
DIRECTION_OF_THE_LIGHT = (0.0, 0.0, -1.0)

COLOR_OF_THE_DESK = (0.87, 0.80, 0.68, 1.0)
COLOR_OF_THE_BLOCK = (0.80, 0.10, 0.10, 1.0)
COLOR_OF_THE_BOX_WALL = (0.10, 0.35, 0.20, 1.0)
COLOR_OF_THE_BOX_FLOOR = (0.08, 0.08, 0.08, 1.0)

# 블록의 접촉 설정은 Menagerie가 이 로봇의 예제 장면(scene_box.xml)의 상자에 쓴 값이다.
# contype 2, conaffinity 1이면 블록은 팔, 책상, 상자와 부딪힌다.
FRICTION_OF_THE_BLOCK = (1.0, 0.03, 0.003)
CONTACT_STIFFNESS_OF_THE_BLOCK = (0.01, 1.0)
CONTACT_TYPE_OF_THE_BLOCK = 2
CONTACT_AFFINITY_OF_THE_BLOCK = 1

# 자유롭게 움직이는 물체(free joint) 하나의 qpos는 위치 3개와 쿼터니언 4개, qvel은 속도 6개다.
NUMBER_OF_POSITION_VALUES = 3
NUMBER_OF_QUATERNION_VALUES = 4
NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY = 6
QUATERNION_OF_NO_ROTATION = (1.0, 0.0, 0.0, 0.0)


def places_of_the_block() -> dict[int, tuple[float, float]]:
    """블록 자리 다섯 곳의 (x, y)를 자리 번호로 돌려준다.

    2번이 기준이다. 1번과 3번은 팔 쪽으로 블록 1개 반, 좌우로 블록 1개 반씩 떨어져 있고(1번이 상자 쪽),
    4번은 2번에서, 5번은 3번에서 상자 반대쪽으로 블록 3개만큼 떨어져 있다.
    """
    x_of_place_two, y_of_place_two = PLACE_TWO_OF_THE_BLOCK
    x_of_the_row_near_the_arm = x_of_place_two - ONE_AND_A_HALF_BLOCKS
    y_of_place_three = y_of_place_two - ONE_AND_A_HALF_BLOCKS
    return {
        1: (x_of_the_row_near_the_arm, y_of_place_two + ONE_AND_A_HALF_BLOCKS),
        2: (x_of_place_two, y_of_place_two),
        3: (x_of_the_row_near_the_arm, y_of_place_three),
        4: (x_of_place_two, y_of_place_two - THREE_BLOCKS),
        5: (x_of_the_row_near_the_arm, y_of_place_three - THREE_BLOCKS),
    }


def add_the_desk(specification: mujoco.MjSpec) -> None:
    """책상을 높이 0의 평면으로 더한다. 팔의 받침이 이 평면 위에 놓인다. 번들거리지 않는 면으로 한다."""
    surface = specification.add_material()
    surface.name = NAME_OF_THE_DESK
    surface.rgba = COLOR_OF_THE_DESK
    surface.specular = 0.0
    surface.shininess = 0.0
    desk = specification.worldbody.add_geom()
    desk.name = NAME_OF_THE_DESK
    desk.type = mujoco.mjtGeom.mjGEOM_PLANE
    desk.size = (0.0, 0.0, 0.05)
    desk.material = NAME_OF_THE_DESK


def add_the_light(world: mujoco.MjsBody) -> None:
    """위에서 아래로 비추는 조명을 더한다."""
    light = world.add_light()
    light.name = "light_above_the_desk"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = POSITION_OF_THE_LIGHT
    light.dir = DIRECTION_OF_THE_LIGHT


def add_the_top_camera(world: mujoco.MjsBody) -> None:
    """책상을 내려다보는 카메라를 더한다. 실제 과제의 top 카메라에 해당한다."""
    camera = world.add_camera()
    camera.name = NAME_OF_THE_TOP_CAMERA
    camera.pos = POSITION_OF_THE_TOP_CAMERA
    camera.quat = QUATERNION_OF_THE_TOP_CAMERA
    camera.fovy = VERTICAL_FIELD_OF_VIEW_OF_THE_TOP_CAMERA_IN_DEGREES


def add_block(
    world: mujoco.MjsBody, name: str, position_m: tuple[float, float], rgba: tuple[float, float, float, float]
) -> None:
    """블록 하나를 책상 위의 position_m에, 자유롭게 움직이는 물체로 추가한다."""
    half_side = SIDE_OF_THE_BLOCK / 2
    block = world.add_body()
    block.name = name
    block.pos = (*position_m, half_side)
    free_joint = block.add_freejoint()
    free_joint.name = name
    shape = block.add_geom()
    shape.name = name
    shape.type = mujoco.mjtGeom.mjGEOM_BOX
    shape.size = (half_side, half_side, half_side)
    shape.mass = MASS_OF_THE_BLOCK
    shape.rgba = rgba
    shape.friction = FRICTION_OF_THE_BLOCK
    shape.solref = CONTACT_STIFFNESS_OF_THE_BLOCK
    shape.contype = CONTACT_TYPE_OF_THE_BLOCK
    shape.conaffinity = CONTACT_AFFINITY_OF_THE_BLOCK


def add_one_plate_of_the_box(
    box: mujoco.MjsBody,
    name: str,
    center: tuple[float, float, float],
    half_lengths: tuple[float, float, float],
    color: tuple[float, float, float, float],
) -> None:
    """상자의 판 하나(바닥 또는 벽)를 직육면체로 더한다. center는 상자의 바닥 가운데에서 잰 자리다."""
    plate = box.add_geom()
    plate.name = name
    plate.type = mujoco.mjtGeom.mjGEOM_BOX
    plate.pos = center
    plate.size = half_lengths
    plate.rgba = color


def add_the_box(world: mujoco.MjsBody) -> None:
    """뚜껑 없는 상자를 바닥 1장과 벽 4장으로 더한다. 책상에 붙어 있어 움직이지 않는다."""
    half_inner_x = INNER_LENGTH_OF_THE_BOX_ALONG_X / 2
    half_inner_y = INNER_LENGTH_OF_THE_BOX_ALONG_Y / 2
    half_wall = THICKNESS_OF_THE_BOX_WALL / 2
    half_floor = THICKNESS_OF_THE_BOX_FLOOR / 2
    half_outer_x = half_inner_x + THICKNESS_OF_THE_BOX_WALL
    half_outer_y = half_inner_y + THICKNESS_OF_THE_BOX_WALL
    half_height_of_a_wall = (THICKNESS_OF_THE_BOX_FLOOR + INNER_HEIGHT_OF_THE_BOX) / 2

    x_of_the_center, y_of_the_center = CENTER_OF_THE_BOX
    box = world.add_body()
    box.name = NAME_OF_THE_BOX
    box.pos = (x_of_the_center, y_of_the_center, 0.0)

    add_one_plate_of_the_box(
        box, "box_floor", (0.0, 0.0, half_floor), (half_outer_x, half_outer_y, half_floor), COLOR_OF_THE_BOX_FLOOR
    )
    wall_toward_the_arm_and_away = (half_wall, half_outer_y, half_height_of_a_wall)
    wall_left_and_right = (half_outer_x, half_wall, half_height_of_a_wall)
    add_one_plate_of_the_box(
        box,
        "box_wall_near_the_arm",
        (-(half_inner_x + half_wall), 0.0, half_height_of_a_wall),
        wall_toward_the_arm_and_away,
        COLOR_OF_THE_BOX_WALL,
    )
    add_one_plate_of_the_box(
        box,
        "box_wall_far_from_the_arm",
        (half_inner_x + half_wall, 0.0, half_height_of_a_wall),
        wall_toward_the_arm_and_away,
        COLOR_OF_THE_BOX_WALL,
    )
    add_one_plate_of_the_box(
        box,
        "box_wall_on_the_left",
        (0.0, half_inner_y + half_wall, half_height_of_a_wall),
        wall_left_and_right,
        COLOR_OF_THE_BOX_WALL,
    )
    add_one_plate_of_the_box(
        box,
        "box_wall_on_the_right",
        (0.0, -(half_inner_y + half_wall), half_height_of_a_wall),
        wall_left_and_right,
        COLOR_OF_THE_BOX_WALL,
    )


def specification_of_the_table_scene() -> mujoco.MjSpec:
    """로봇 파일을 읽고 책상, 조명, 위쪽 카메라, 블록, 상자를 더한다. 모델로 만들기 전이라 더 붙일 수 있다.

    로봇 파일의 설정(계산 간격 0.005초, 적분 방법, 접촉 설정, 구동기의 게인)은 바꾸지 않는다.
    """
    if not FILE_OF_THE_SO101_MODEL.is_file():
        message = f"SO-101 모델이 없습니다: {FILE_OF_THE_SO101_MODEL}. 먼저 fetch_so101_model.sh를 실행하세요."
        raise FileNotFoundError(message)
    specification = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
    world = specification.worldbody
    add_the_desk(specification)
    add_the_light(world)
    add_the_top_camera(world)
    add_block(world, NAME_OF_THE_BLOCK, PLACE_TWO_OF_THE_BLOCK, COLOR_OF_THE_BLOCK)
    add_the_box(world)
    return specification


def build_the_table_scene() -> mujoco.MjModel:
    """책상 장면을 MuJoCo 모델로 만든다."""
    return specification_of_the_table_scene().compile()


def put_the_block_at(model: mujoco.MjModel, data: mujoco.MjData, position: tuple[float, float, float]) -> None:
    """블록을 주어진 자리에 회전 없이, 멈춘 상태로 놓는다."""
    joint_of_the_block = model.joint(NAME_OF_THE_BLOCK)
    first_position_value = joint_of_the_block.qposadr[0]
    first_quaternion_value = first_position_value + NUMBER_OF_POSITION_VALUES
    first_velocity_value = joint_of_the_block.dofadr[0]
    data.qpos[first_position_value:first_quaternion_value] = position
    data.qpos[first_quaternion_value : first_quaternion_value + NUMBER_OF_QUATERNION_VALUES] = QUATERNION_OF_NO_ROTATION
    data.qvel[first_velocity_value : first_velocity_value + NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY] = 0.0
    mujoco.mj_forward(model, data)


def put_the_block_on_a_place(model: mujoco.MjModel, data: mujoco.MjData, number_of_the_place: int) -> None:
    """블록을 블록 자리(1~5번) 위에 놓는다."""
    x_of_the_place, y_of_the_place = places_of_the_block()[number_of_the_place]
    put_the_block_at(model, data, (x_of_the_place, y_of_the_place, SIDE_OF_THE_BLOCK / 2))


def position_of_the_block(data: mujoco.MjData) -> tuple[float, float, float]:
    """블록의 가운데가 지금 있는 자리 (x, y, z). x는 팔의 앞, y는 팔의 왼쪽, z는 높이다."""
    forward, left, height = data.body(NAME_OF_THE_BLOCK).xpos
    return float(forward), float(left), float(height)


def position_of_the_gripper(data: mujoco.MjData) -> tuple[float, float, float]:
    """그리퍼의 기준점(로봇 파일의 gripperframe)이 지금 있는 자리 (x, y, z)."""
    forward, left, height = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
    return float(forward), float(left), float(height)
