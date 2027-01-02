"""SO-101 책상 장면(reinforcement_learning/so101_table_scene.py)의 테스트.

MuJoCo가 설치돼 있지 않거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
모델은 reinforcement_learning/fetch_so101_model.sh로 받는다.
"""

import pytest

mujoco = pytest.importorskip("mujoco")

import so101_table_scene as scene  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

SETTLING_DURATION_S = 2.0
ONE_MILLIMETER = 0.001

requires_so101_model = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def make_step(model: mujoco.MjModel, data: mujoco.MjData, duration_s: float) -> None:
    for _ in range(round(duration_s / model.opt.timestep)):
        mujoco.mj_step(model, data)


def test_five_positions_match_real_desk_layout() -> None:
    positions = scene.places_of_the_block()
    one_and_a_half_blocks = 1.5 * scene.SIDE_OF_THE_BLOCK
    three_blocks = 3.0 * scene.SIDE_OF_THE_BLOCK
    position_two_x, position_two_y = positions[2]

    assert sorted(positions) == [1, 2, 3, 4, 5]
    assert positions[1] == pytest.approx(
        (position_two_x - one_and_a_half_blocks, position_two_y + one_and_a_half_blocks)
    )
    assert positions[3] == pytest.approx(
        (position_two_x - one_and_a_half_blocks, position_two_y - one_and_a_half_blocks)
    )
    assert positions[4] == pytest.approx((position_two_x, position_two_y - three_blocks))
    assert positions[5] == pytest.approx((positions[3][0], positions[3][1] - three_blocks))


def test_position_one_is_on_the_box_side() -> None:
    positions = scene.places_of_the_block()
    box_y = scene.CENTER_OF_THE_BOX[1]

    position_one_to_box_distance = abs(positions[1][1] - box_y)
    position_three_to_box_distance = abs(positions[3][1] - box_y)

    assert position_one_to_box_distance < position_three_to_box_distance


def test_block_positions_do_not_overlap() -> None:
    positions = list(scene.places_of_the_block().values())

    for index, (first_x, first_y) in enumerate(positions):
        for second_x, second_y in positions[index + 1 :]:
            distance = ((first_x - second_x) ** 2 + (first_y - second_y) ** 2) ** 0.5
            assert distance >= scene.SIDE_OF_THE_BLOCK


def test_box_size_matches_real_box() -> None:
    outer_length_along_x = scene.BOX_INNER_LENGTH_X_M + 2 * scene.BOX_WALL_THICKNESS_M
    outer_length_along_y = scene.BOX_INNER_LENGTH_Y_M + 2 * scene.BOX_WALL_THICKNESS_M
    outer_height = scene.BOX_INNER_HEIGHT_M + scene.BOX_FLOOR_THICKNESS_M

    assert outer_length_along_x == pytest.approx(0.13)
    assert outer_length_along_y == pytest.approx(0.16)
    assert outer_height == pytest.approx(0.07)


@requires_so101_model
def test_scene_has_arm_block_and_two_cameras() -> None:
    model = scene.build_the_table_scene()

    actuator_names = [model.actuator(index).name for index in range(model.nu)]
    camera_names = {model.camera(index).name for index in range(model.ncam)}

    assert actuator_names == list(scene.NAMES_OF_THE_ARM_JOINTS)
    assert camera_names == {scene.NAME_OF_THE_TOP_CAMERA, scene.NAME_OF_THE_WRIST_CAMERA}
    assert model.joint(scene.NAME_OF_THE_BLOCK).type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.opt.timestep == pytest.approx(0.005)


@requires_so101_model
def test_arm_holds_pose_when_every_target_is_zero() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)

    make_step(model, data, SETTLING_DURATION_S)

    for name in scene.NAMES_OF_THE_ARM_JOINTS:
        angle = data.qpos[model.joint(name).qposadr[0]]
        assert abs(angle) < 0.01


@requires_so101_model
@pytest.mark.parametrize("position_number", [1, 2, 3, 4, 5])
def test_block_rests_where_it_is_placed(position_number: int) -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    position_x, position_y = scene.places_of_the_block()[position_number]

    scene.place_block_on_position(model, data, position_number)
    make_step(model, data, SETTLING_DURATION_S)

    forward, left, height = scene.position_of_the_block(data)
    assert forward == pytest.approx(position_x, abs=ONE_MILLIMETER)
    assert left == pytest.approx(position_y, abs=ONE_MILLIMETER)
    assert height == pytest.approx(scene.SIDE_OF_THE_BLOCK / 2, abs=ONE_MILLIMETER)


@requires_so101_model
def test_block_dropped_into_box_stays_inside() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    box_x, box_y = scene.CENTER_OF_THE_BOX
    rim_height = scene.BOX_FLOOR_THICKNESS_M + scene.BOX_INNER_HEIGHT_M

    scene.place_block_at(model, data, (box_x + 0.03, box_y - 0.04, rim_height + 0.05))
    make_step(model, data, SETTLING_DURATION_S)

    forward, left, height = scene.position_of_the_block(data)
    room_along_x = (scene.BOX_INNER_LENGTH_X_M - scene.SIDE_OF_THE_BLOCK) / 2
    room_along_y = (scene.BOX_INNER_LENGTH_Y_M - scene.SIDE_OF_THE_BLOCK) / 2
    assert abs(forward - box_x) <= room_along_x + ONE_MILLIMETER
    assert abs(left - box_y) <= room_along_y + ONE_MILLIMETER
    assert height == pytest.approx(scene.BOX_FLOOR_THICKNESS_M + scene.SIDE_OF_THE_BLOCK / 2, abs=ONE_MILLIMETER)


@requires_so101_model
def test_gripper_goes_down_when_shoulder_lift_target_increases() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_height = scene.gripper_position(data)[2]

    data.ctrl[model.actuator("shoulder_lift").id] = 0.4
    make_step(model, data, SETTLING_DURATION_S)

    height_after_lowering = scene.gripper_position(data)[2]
    assert height_after_lowering < initial_height - 0.05
