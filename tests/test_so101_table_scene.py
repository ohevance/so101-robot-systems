"""SO-101 책상 장면(reinforcement_learning/so101_table_scene.py)의 테스트.

MuJoCo가 설치돼 있지 않거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
모델은 reinforcement_learning/fetch_so101_model.sh로 받는다.
"""

import pytest

mujoco = pytest.importorskip("mujoco")

import so101_table_scene as scene  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

SECONDS_TO_LET_THINGS_SETTLE = 2.0
ONE_MILLIMETER = 0.001

needs_the_so101_model = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


def step_for(model: mujoco.MjModel, data: mujoco.MjData, seconds: float) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def test_the_five_places_follow_the_layout_of_the_real_desk() -> None:
    places = scene.places_of_the_block()
    one_and_a_half_blocks = 1.5 * scene.SIDE_OF_THE_BLOCK
    three_blocks = 3.0 * scene.SIDE_OF_THE_BLOCK
    x_of_place_two, y_of_place_two = places[2]

    assert sorted(places) == [1, 2, 3, 4, 5]
    assert places[1] == pytest.approx((x_of_place_two - one_and_a_half_blocks, y_of_place_two + one_and_a_half_blocks))
    assert places[3] == pytest.approx((x_of_place_two - one_and_a_half_blocks, y_of_place_two - one_and_a_half_blocks))
    assert places[4] == pytest.approx((x_of_place_two, y_of_place_two - three_blocks))
    assert places[5] == pytest.approx((places[3][0], places[3][1] - three_blocks))


def test_place_one_is_on_the_side_of_the_box() -> None:
    places = scene.places_of_the_block()
    y_of_the_box = scene.CENTER_OF_THE_BOX[1]

    distance_from_place_one_to_the_box = abs(places[1][1] - y_of_the_box)
    distance_from_place_three_to_the_box = abs(places[3][1] - y_of_the_box)

    assert distance_from_place_one_to_the_box < distance_from_place_three_to_the_box


def test_no_two_places_overlap() -> None:
    places = list(scene.places_of_the_block().values())

    for index, (first_x, first_y) in enumerate(places):
        for second_x, second_y in places[index + 1 :]:
            distance = ((first_x - second_x) ** 2 + (first_y - second_y) ** 2) ** 0.5
            assert distance >= scene.SIDE_OF_THE_BLOCK


def test_the_box_measures_what_the_real_box_measures() -> None:
    outer_length_along_x = scene.INNER_LENGTH_OF_THE_BOX_ALONG_X + 2 * scene.THICKNESS_OF_THE_BOX_WALL
    outer_length_along_y = scene.INNER_LENGTH_OF_THE_BOX_ALONG_Y + 2 * scene.THICKNESS_OF_THE_BOX_WALL
    outer_height = scene.INNER_HEIGHT_OF_THE_BOX + scene.THICKNESS_OF_THE_BOX_FLOOR

    assert outer_length_along_x == pytest.approx(0.13)
    assert outer_length_along_y == pytest.approx(0.16)
    assert outer_height == pytest.approx(0.07)


@needs_the_so101_model
def test_the_scene_has_the_arm_the_block_and_two_cameras() -> None:
    model = scene.build_the_table_scene()

    names_of_the_actuators = [model.actuator(index).name for index in range(model.nu)]
    names_of_the_cameras = {model.camera(index).name for index in range(model.ncam)}

    assert names_of_the_actuators == list(scene.NAMES_OF_THE_ARM_JOINTS)
    assert names_of_the_cameras == {scene.NAME_OF_THE_TOP_CAMERA, scene.NAME_OF_THE_WRIST_CAMERA}
    assert model.joint(scene.NAME_OF_THE_BLOCK).type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.opt.timestep == pytest.approx(0.005)


@needs_the_so101_model
def test_the_arm_holds_its_pose_when_every_target_is_zero() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)

    step_for(model, data, SECONDS_TO_LET_THINGS_SETTLE)

    for name in scene.NAMES_OF_THE_ARM_JOINTS:
        angle = data.qpos[model.joint(name).qposadr[0]]
        assert abs(angle) < 0.01


@needs_the_so101_model
@pytest.mark.parametrize("number_of_the_place", [1, 2, 3, 4, 5])
def test_the_block_rests_where_it_is_put(number_of_the_place: int) -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    x_of_the_place, y_of_the_place = scene.places_of_the_block()[number_of_the_place]

    scene.put_the_block_on_a_place(model, data, number_of_the_place)
    step_for(model, data, SECONDS_TO_LET_THINGS_SETTLE)

    forward, left, height = scene.position_of_the_block(data)
    assert forward == pytest.approx(x_of_the_place, abs=ONE_MILLIMETER)
    assert left == pytest.approx(y_of_the_place, abs=ONE_MILLIMETER)
    assert height == pytest.approx(scene.SIDE_OF_THE_BLOCK / 2, abs=ONE_MILLIMETER)


@needs_the_so101_model
def test_a_block_dropped_into_the_box_stays_inside() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    x_of_the_box, y_of_the_box = scene.CENTER_OF_THE_BOX
    height_of_the_rim = scene.THICKNESS_OF_THE_BOX_FLOOR + scene.INNER_HEIGHT_OF_THE_BOX

    scene.put_the_block_at(model, data, (x_of_the_box + 0.03, y_of_the_box - 0.04, height_of_the_rim + 0.05))
    step_for(model, data, SECONDS_TO_LET_THINGS_SETTLE)

    forward, left, height = scene.position_of_the_block(data)
    room_along_x = (scene.INNER_LENGTH_OF_THE_BOX_ALONG_X - scene.SIDE_OF_THE_BLOCK) / 2
    room_along_y = (scene.INNER_LENGTH_OF_THE_BOX_ALONG_Y - scene.SIDE_OF_THE_BLOCK) / 2
    assert abs(forward - x_of_the_box) <= room_along_x + ONE_MILLIMETER
    assert abs(left - y_of_the_box) <= room_along_y + ONE_MILLIMETER
    assert height == pytest.approx(scene.THICKNESS_OF_THE_BOX_FLOOR + scene.SIDE_OF_THE_BLOCK / 2, abs=ONE_MILLIMETER)


@needs_the_so101_model
def test_the_gripper_goes_down_when_the_shoulder_lift_target_goes_up() -> None:
    model = scene.build_the_table_scene()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    height_at_the_start = scene.position_of_the_gripper(data)[2]

    data.ctrl[model.actuator("shoulder_lift").id] = 0.4
    step_for(model, data, SECONDS_TO_LET_THINGS_SETTLE)

    height_after_lowering = scene.position_of_the_gripper(data)[2]
    assert height_after_lowering < height_at_the_start - 0.05
