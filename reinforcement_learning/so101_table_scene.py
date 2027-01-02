"""SO-101과 책상 위의 과제(블록을 집어 상자에 넣기)를 MuJoCo 모델로 만든다.

로봇은 MuJoCo Menagerie의 robotstudio_so101을 fetch_so101_model.sh로 받아 그대로 읽는다.
그 위에 책상, 조명, 위쪽 카메라, 블록, 상자를 더한다. 블록과 상자의 치수는 실제 과제에 쓴 물건의 치수다.

좌표는 로봇 모델의 것을 그대로 쓴다. 원점은 팔의 밑동이고, x는 팔의 앞, y는 팔의 왼쪽, z는 위다. 단위는 m, kg이다.
"""

from pathlib import Path

import mujoco

MODULE_DIRECTORY = Path(__file__).resolve().parent
SO101_MODEL_FILE = MODULE_DIRECTORY / "external" / "mujoco_menagerie" / "robotstudio_so101" / "so101.xml"

# 로봇 모델에 있는 이름이다. 관절의 이름은 LeRobot이 SO-101의 모터에 붙인 이름과 같다.
NAMES_OF_THE_ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
NAME_OF_THE_GRIPPER_SITE = "gripperframe"
NAME_OF_THE_WRIST_CAMERA = "wrist_cam"

# 이 파일이 더하는 것의 이름이다.
DESK_NAME = "desk"
NAME_OF_THE_TOP_CAMERA = "top"
NAME_OF_THE_BLOCK = "block"
NAME_OF_THE_BOX = "box"

# 실제 과제의 블록: 한 변 3cm의 나무 정육면체. 무게는 판매 페이지에 적힌 15~20g의 가운데 값이다.
SIDE_OF_THE_BLOCK = 0.03
BLOCK_MASS_KG = 0.0175

# 실제 과제의 상자: 종이 상자. 안쪽 15×12×6.5cm, 바깥 16×13×7cm. 긴 변이 팔의 좌우(y)를 향한다.
BOX_INNER_LENGTH_X_M = 0.12
BOX_INNER_LENGTH_Y_M = 0.15
BOX_INNER_HEIGHT_M = 0.065
BOX_WALL_THICKNESS_M = 0.005
BOX_FLOOR_THICKNESS_M = 0.005

# 아래 두 위치는 실제 책상에서 자로 측정하기 전의 값이다(12월 12일의 카메라 이미지 한 장에서 대략 읽었다).
# 실제 팔을 쓰는 날에 밑동에서의 거리를 측정해서 이 두 줄을 바꾼다.
BLOCK_POSITION_TWO = (0.25, 0.0)
CENTER_OF_THE_BOX = (0.25, 0.20)

# 블록 위치 5곳은 2번 위치에서 블록의 개수로 센 거리만큼 떨어져 있다(데이터를 수집할 때 정한 배치).
ONE_AND_A_HALF_BLOCKS = 1.5 * SIDE_OF_THE_BLOCK
THREE_BLOCKS = 3.0 * SIDE_OF_THE_BLOCK

# 위쪽 카메라도 실제 카메라의 위치를 측정하기 전의 값이다. 책상을 똑바로 내려다보고, 화면의 위쪽이 팔의 앞(x)이다.
TOP_CAMERA_POSITION = (0.18, 0.05, 0.60)
TOP_CAMERA_QUATERNION = (0.7071068, 0.0, 0.0, -0.7071068)
TOP_CAMERA_VERTICAL_FIELD_OF_VIEW_DEG = 60.0

LIGHT_POSITION = (0.2, 0.0, 1.5)
LIGHT_DIRECTION = (0.0, 0.0, -1.0)

DESK_COLOR = (0.87, 0.80, 0.68, 1.0)
BLOCK_COLOR = (0.80, 0.10, 0.10, 1.0)
BOX_WALL_COLOR = (0.10, 0.35, 0.20, 1.0)
BOX_FLOOR_COLOR = (0.08, 0.08, 0.08, 1.0)

# 블록의 접촉 설정은 Menagerie가 이 로봇의 예제 장면(scene_box.xml)의 상자에 쓴 값이다.
# contype 2, conaffinity 1이면 블록은 팔, 책상, 상자와 부딪힌다.
BLOCK_FRICTION = (1.0, 0.03, 0.003)
BLOCK_CONTACT_STIFFNESS = (0.01, 1.0)
BLOCK_CONTACT_TYPE = 2
BLOCK_CONTACT_AFFINITY = 1

# 자유롭게 움직이는 물체(free joint) 하나의 qpos는 위치 3개와 쿼터니언 4개, qvel은 속도 6개다.
NUMBER_OF_POSITION_VALUES = 3
NUMBER_OF_QUATERNION_VALUES = 4
NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY = 6
IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)


def places_of_the_block() -> dict[int, tuple[float, float]]:
    """블록 위치 5곳의 (x, y)를 위치 번호로 돌려준다.

    2번이 기준이다. 1번과 3번은 팔 쪽으로 블록 1개 반, 좌우로 블록 1개 반씩 떨어져 있고(1번이 상자 쪽),
    4번은 2번에서, 5번은 3번에서 상자 반대쪽으로 블록 3개만큼 떨어져 있다.
    """
    position_two_x, position_two_y = BLOCK_POSITION_TWO
    near_row_x = position_two_x - ONE_AND_A_HALF_BLOCKS
    position_three_y = position_two_y - ONE_AND_A_HALF_BLOCKS
    return {
        1: (near_row_x, position_two_y + ONE_AND_A_HALF_BLOCKS),
        2: (position_two_x, position_two_y),
        3: (near_row_x, position_three_y),
        4: (position_two_x, position_two_y - THREE_BLOCKS),
        5: (near_row_x, position_three_y - THREE_BLOCKS),
    }


def add_desk(specification: mujoco.MjSpec) -> None:
    """책상을 높이 0의 평면으로 더한다. 팔의 밑동이 이 평면 위에 놓인다. 빛을 반사하지 않는 면으로 한다."""
    surface = specification.add_material()
    surface.name = DESK_NAME
    surface.rgba = DESK_COLOR
    surface.specular = 0.0
    surface.shininess = 0.0
    desk = specification.worldbody.add_geom()
    desk.name = DESK_NAME
    desk.type = mujoco.mjtGeom.mjGEOM_PLANE
    desk.size = (0.0, 0.0, 0.05)
    desk.material = DESK_NAME


def add_light(world: mujoco.MjsBody) -> None:
    """위에서 아래로 비추는 조명을 더한다."""
    light = world.add_light()
    light.name = "desk_light"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = LIGHT_POSITION
    light.dir = LIGHT_DIRECTION


def add_top_camera(world: mujoco.MjsBody) -> None:
    """책상을 내려다보는 카메라를 더한다. 실제 과제의 top 카메라에 해당한다."""
    camera = world.add_camera()
    camera.name = NAME_OF_THE_TOP_CAMERA
    camera.pos = TOP_CAMERA_POSITION
    camera.quat = TOP_CAMERA_QUATERNION
    camera.fovy = TOP_CAMERA_VERTICAL_FIELD_OF_VIEW_DEG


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
    shape.mass = BLOCK_MASS_KG
    shape.rgba = rgba
    shape.friction = BLOCK_FRICTION
    shape.solref = BLOCK_CONTACT_STIFFNESS
    shape.contype = BLOCK_CONTACT_TYPE
    shape.conaffinity = BLOCK_CONTACT_AFFINITY


def add_box_plate(
    box: mujoco.MjsBody,
    name: str,
    center: tuple[float, float, float],
    half_lengths: tuple[float, float, float],
    color: tuple[float, float, float, float],
) -> None:
    """상자의 판 하나(바닥 또는 벽)를 직육면체로 더한다. center는 상자의 바닥 가운데에서 측정한 위치다."""
    plate = box.add_geom()
    plate.name = name
    plate.type = mujoco.mjtGeom.mjGEOM_BOX
    plate.pos = center
    plate.size = half_lengths
    plate.rgba = color


def add_box(world: mujoco.MjsBody) -> None:
    """뚜껑 없는 상자를 바닥 1장과 벽 4장으로 더한다. 책상에 붙어 있어 움직이지 않는다."""
    half_inner_x = BOX_INNER_LENGTH_X_M / 2
    half_inner_y = BOX_INNER_LENGTH_Y_M / 2
    half_wall = BOX_WALL_THICKNESS_M / 2
    half_floor = BOX_FLOOR_THICKNESS_M / 2
    half_outer_x = half_inner_x + BOX_WALL_THICKNESS_M
    half_outer_y = half_inner_y + BOX_WALL_THICKNESS_M
    wall_half_height_m = (BOX_FLOOR_THICKNESS_M + BOX_INNER_HEIGHT_M) / 2

    center_x, center_y = CENTER_OF_THE_BOX
    box = world.add_body()
    box.name = NAME_OF_THE_BOX
    box.pos = (center_x, center_y, 0.0)

    add_box_plate(box, "box_floor", (0.0, 0.0, half_floor), (half_outer_x, half_outer_y, half_floor), BOX_FLOOR_COLOR)
    end_wall_size = (half_wall, half_outer_y, wall_half_height_m)
    side_wall_size = (half_outer_x, half_wall, wall_half_height_m)
    add_box_plate(
        box,
        "box_wall_near",
        (-(half_inner_x + half_wall), 0.0, wall_half_height_m),
        end_wall_size,
        BOX_WALL_COLOR,
    )
    add_box_plate(
        box,
        "box_wall_far",
        (half_inner_x + half_wall, 0.0, wall_half_height_m),
        end_wall_size,
        BOX_WALL_COLOR,
    )
    add_box_plate(
        box,
        "box_wall_left",
        (0.0, half_inner_y + half_wall, wall_half_height_m),
        side_wall_size,
        BOX_WALL_COLOR,
    )
    add_box_plate(
        box,
        "box_wall_right",
        (0.0, -(half_inner_y + half_wall), wall_half_height_m),
        side_wall_size,
        BOX_WALL_COLOR,
    )


def make_table_scene_specification() -> mujoco.MjSpec:
    """로봇 모델을 읽고 책상, 조명, 위쪽 카메라, 블록, 상자를 더한다. 모델로 만들기 전이므로 다른 것을 더 추가할 수
    있다.

    로봇 모델의 설정(계산 간격 0.005초, 적분 방법, 접촉 설정, 구동기의 게인)은 바꾸지 않는다.
    """
    if not SO101_MODEL_FILE.is_file():
        message = f"SO-101 모델이 없습니다: {SO101_MODEL_FILE}. 먼저 fetch_so101_model.sh를 실행하세요."
        raise FileNotFoundError(message)
    specification = mujoco.MjSpec.from_file(str(SO101_MODEL_FILE))
    world = specification.worldbody
    add_desk(specification)
    add_light(world)
    add_top_camera(world)
    add_block(world, NAME_OF_THE_BLOCK, BLOCK_POSITION_TWO, BLOCK_COLOR)
    add_box(world)
    return specification


def build_the_table_scene() -> mujoco.MjModel:
    """책상 장면을 MuJoCo 모델로 만든다."""
    return make_table_scene_specification().compile()


def place_block_at(model: mujoco.MjModel, data: mujoco.MjData, position: tuple[float, float, float]) -> None:
    """블록을 주어진 위치에 회전 없이, 멈춘 상태로 놓는다."""
    block_joint = model.joint(NAME_OF_THE_BLOCK)
    position_address = block_joint.qposadr[0]
    quaternion_address = position_address + NUMBER_OF_POSITION_VALUES
    velocity_address = block_joint.dofadr[0]
    data.qpos[position_address:quaternion_address] = position
    data.qpos[quaternion_address : quaternion_address + NUMBER_OF_QUATERNION_VALUES] = IDENTITY_QUATERNION
    data.qvel[velocity_address : velocity_address + NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY] = 0.0
    mujoco.mj_forward(model, data)


def place_block_on_position(model: mujoco.MjModel, data: mujoco.MjData, position_number: int) -> None:
    """블록을 블록 위치(1~5번) 위에 놓는다."""
    position_x, position_y = places_of_the_block()[position_number]
    place_block_at(model, data, (position_x, position_y, SIDE_OF_THE_BLOCK / 2))


def position_of_the_block(data: mujoco.MjData) -> tuple[float, float, float]:
    """블록의 가운데가 지금 있는 위치 (x, y, z). x는 팔의 앞, y는 팔의 왼쪽, z는 높이다."""
    forward, left, height = data.body(NAME_OF_THE_BLOCK).xpos
    return float(forward), float(left), float(height)


def gripper_position(data: mujoco.MjData) -> tuple[float, float, float]:
    """그리퍼의 기준점(로봇 모델의 gripperframe)이 지금 있는 위치 (x, y, z)."""
    forward, left, height = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
    return float(forward), float(left), float(height)
