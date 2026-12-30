"""사진에서 카메라의 자리와 관절의 영점 찾기: 카메라의 셈, 색의 끝 찾기, 물건의 윤곽, 답을 아는 사진에서 되찾기."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("PIL")

from arm_in_the_pictures import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    ArmInThePictures,
    edges_between,
)
from brick_on_the_desk import (  # noqa: E402  위와 같은 이유다.
    BLOCK,
    BOX,
    PlaceOnTheDesk,
    corners_of,
    outline_of,
    pixels_of_the_outline,
)
from camera_over_the_desk import (  # noqa: E402  위와 같은 이유다.
    CameraOverTheDesk,
    camera_that_looks_at,
    matrix_of_the_turn,
    turn_of_the_matrix,
)
from check_the_search_with_known_answers import degrees_between, millimeters_between  # noqa: E402  위와 같은 이유다.
from colors_in_a_picture import (  # noqa: E402  위와 같은 이유다.
    LEAST_SHARE_OF_PURPLE,
    LEAST_SHARE_OF_RED,
    distances_to_the_edges,
    share_of_purple,
    share_of_red,
)
from find_the_camera_and_the_zeros import (  # noqa: E402  위와 같은 이유다.
    choose_the_roll,
    everything_in,
    guess_the_place_of_the_block,
    halves_by_episode,
    improved,
    records_to_look_at,
    with_the_things_on_the_desk,
)
from pictures_with_a_known_answer import PainterOfTheDesk  # noqa: E402  위와 같은 이유다.
from scene_in_the_pictures import (  # noqa: E402  위와 같은 이유다.
    PictureOfTheDesk,
    SceneInThePictures,
    SearchOfTheScene,
    load_the_scene,
    save_the_scene,
)
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")
needs_a_way_to_draw = pytest.mark.skipif(
    "MUJOCO_GL" not in os.environ, reason="그림을 그리는 방식(MUJOCO_GL)을 정하지 않은 PC"
)

CAMERA = camera_that_looks_at((-0.07, 0.02, 0.46), (0.35, 0.07, 0.0), 600.0)
ANSWER = SceneInThePictures(
    camera=CAMERA,
    zeros=tuple(numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -89.0, 1.0]).tolist()),
    steps_of_the_delay=1.6,
    place_of_the_box=PlaceOnTheDesk(0.30, 0.185, 0.08),
    places_of_the_blocks={
        10: PlaceOnTheDesk(0.262, 0.050, 0.05),
        14: PlaceOnTheDesk(0.280, -0.160, -0.05),
        23: PlaceOnTheDesk(0.335, -0.100, 0.02),
    },
)
MOMENTS = ((10, 0), (14, 0), (23, 0), (10, 448), (14, 123), (19, 413), (23, 190), (39, 311), (43, 294))
RED = (200, 85, 75)
DESK = (200, 195, 180)
PURPLE = (75, 55, 175)
BLACK = (40, 38, 42)


@pytest.fixture(scope="module")
def pictures() -> list[PictureOfTheDesk]:
    painter = PainterOfTheDesk(ANSWER, records_to_look_at())
    painted = [painter.picture(episode, step) for episode, step in MOMENTS]
    painter.close()
    return painted


@pytest.fixture(scope="module")
def search() -> SearchOfTheScene:
    return SearchOfTheScene(ArmInThePictures(), records_to_look_at())


def test_a_turn_becomes_a_matrix_and_comes_back() -> None:
    turn = numpy.array([0.3, -1.1, 0.7])
    assert turn_of_the_matrix(matrix_of_the_turn(turn)) == pytest.approx(turn, abs=1e-9)
    assert matrix_of_the_turn((0.0, 0.0, 0.0)) == pytest.approx(numpy.eye(3))


def test_the_place_looked_at_is_in_the_middle_of_the_picture() -> None:
    pixels = CAMERA.pixels_of(numpy.array([[0.35, 0.07, 0.0]]))
    assert pixels[0] == pytest.approx([319.5, 239.5], abs=1e-6)
    assert CAMERA.position() == pytest.approx([-0.07, 0.02, 0.46], abs=1e-9)


def test_forward_is_up_and_left_is_left_in_the_picture() -> None:
    middle, farther, to_the_left = CAMERA.pixels_of(
        numpy.array([[0.30, 0.05, 0.0], [0.35, 0.05, 0.0], [0.30, 0.10, 0.0]])
    )
    assert farther[1] < middle[1]
    assert to_the_left[0] < middle[0]


def test_a_pixel_goes_back_to_the_place_on_the_desk() -> None:
    places = numpy.array([[0.28, -0.12, 0.015], [0.40, 0.20, 0.015]])
    assert CAMERA.points_on_the_desk(CAMERA.pixels_of(places), 0.015) == pytest.approx(places, abs=1e-9)


def test_the_end_of_a_color_is_found_between_the_pixels() -> None:
    shares = numpy.zeros((40, 60))
    shares[:, :30] = 1.0
    shares[:, 30] = 0.25
    pixels = numpy.array([[25.0, 20.0], [33.0, 20.0]])
    normals = numpy.array([[1.0, 0.0], [1.0, 0.0]])
    distances = distances_to_the_edges(shares, 0.5, pixels, normals, 10.0)
    # 29번 픽셀은 1, 30번은 0.25라서, 0.5가 되는 곳은 29와 2/3이다.
    assert distances == pytest.approx([29 + 2 / 3 - 25.0, 29 + 2 / 3 - 33.0], abs=1e-6)


def test_no_edge_within_reach_is_not_a_number() -> None:
    shares = numpy.ones((40, 60))
    distances = distances_to_the_edges(shares, 0.5, numpy.array([[25.0, 20.0]]), numpy.array([[1.0, 0.0]]), 10.0)
    assert numpy.isnan(distances).all()


def test_the_colors_of_the_things_are_told_apart() -> None:
    picture = numpy.array([[RED, DESK, PURPLE, BLACK]], dtype=numpy.uint8)
    assert (share_of_red(picture)[0] >= LEAST_SHARE_OF_RED).tolist() == [True, False, False, False]
    assert (share_of_purple(picture)[0] >= LEAST_SHARE_OF_PURPLE).tolist() == [False, False, True, False]


def test_a_brick_has_its_size_and_turn() -> None:
    corners = corners_of(BOX, PlaceOnTheDesk(0.3, 0.2, numpy.pi / 2))
    assert numpy.ptp(corners, axis=0) == pytest.approx([0.16, 0.13, 0.07])
    assert corners.mean(axis=0) == pytest.approx([0.3, 0.2, 0.035])


def test_the_outline_of_a_brick_looks_outward() -> None:
    outline = outline_of(BLOCK, PlaceOnTheDesk(0.3, 0.0, 0.2), CAMERA)
    middle = outline.pixels.mean(axis=0)
    assert (((outline.pixels - middle) * outline.normals).sum(axis=1) > 0.0).all()
    assert numpy.linalg.norm(outline.normals, axis=1) == pytest.approx(1.0)


def test_the_points_of_an_outline_follow_the_brick() -> None:
    place, moved = PlaceOnTheDesk(0.3, 0.0, 0.2), PlaceOnTheDesk(0.3, -0.01, 0.2)
    outline = outline_of(BLOCK, place, CAMERA)
    assert pixels_of_the_outline(outline, BLOCK, place, CAMERA) == pytest.approx(outline.pixels)
    assert (pixels_of_the_outline(outline, BLOCK, moved, CAMERA)[:, 0] > outline.pixels[:, 0]).all()


def test_the_edges_of_a_shape_look_at_the_desk() -> None:
    is_there = numpy.zeros((60, 80), dtype=bool)
    is_there[20:40, 30:60] = True
    rows, columns, normals = edges_between(is_there, ~is_there)
    in_the_middle_of_the_left_side = (columns == 30) & (rows > 27) & (rows < 32)
    assert normals[in_the_middle_of_the_left_side] == pytest.approx(numpy.tile([-1.0, 0.0], (4, 1)), abs=1e-9)


def test_a_hole_for_a_screw_is_not_an_outline() -> None:
    is_there = numpy.zeros((60, 80), dtype=bool)
    is_there[20:40, 30:60] = True
    is_there[29:32, 44:47] = False
    rows, columns, _ = edges_between(is_there, ~is_there)
    is_around_the_hole = (numpy.abs(rows - 30) < 5) & (numpy.abs(columns - 45) < 5)
    assert not is_around_the_hole.any()


def test_the_numbers_of_a_scene_come_back() -> None:
    again = ANSWER.with_numbers(ANSWER.as_numbers())
    assert again.as_numbers() == pytest.approx(ANSWER.as_numbers())
    assert again.places_of_the_blocks == ANSWER.places_of_the_blocks


def test_a_scene_is_saved_and_read(tmp_path: Path) -> None:
    save_the_scene(ANSWER, tmp_path / "scene.json", {"pictures": 9})
    again = load_the_scene(tmp_path / "scene.json")
    assert again.zeros == pytest.approx(ANSWER.zeros, abs=1e-4)
    assert again.camera.position() == pytest.approx(ANSWER.camera.position(), abs=1e-5)
    assert again.places_of_the_blocks[14].left == pytest.approx(-0.160)


def test_the_halves_share_no_episode() -> None:
    nothing = numpy.zeros((1, 1))
    pictures = [PictureOfTheDesk(episode, step, nothing, nothing, nothing) for episode, step in MOMENTS]
    to_find, to_check = halves_by_episode(pictures)
    assert not {picture.number_of_the_episode for picture in to_find} & {
        picture.number_of_the_episode for picture in to_check
    }
    assert len(to_find) + len(to_check) == len(pictures)


@needs_a_way_to_draw
def test_the_block_is_found_on_the_desk(pictures: list[PictureOfTheDesk]) -> None:
    place = guess_the_place_of_the_block(pictures[1], CAMERA, ANSWER.place_of_the_box)
    assert place is not None
    assert millimeters_between(place, ANSWER.places_of_the_blocks[14]) < 10.0


@needs_a_way_to_draw
def test_the_roll_of_the_wrist_is_chosen_by_the_shape(
    pictures: list[PictureOfTheDesk], search: SearchOfTheScene
) -> None:
    turned = choose_the_roll(search, replace(ANSWER, zeros=(*ANSWER.zeros[:4], 0.0, ANSWER.zeros[5])), pictures)
    assert numpy.rad2deg(turned.zeros[4]) == pytest.approx(-90.0)


@needs_a_way_to_draw
def test_a_known_answer_is_found_again(pictures: list[PictureOfTheDesk], search: SearchOfTheScene) -> None:
    """영점을 하나도 모르고 카메라도 2cm쯤 틀린 채로 시작해, 답으로 돌아온다."""
    camera = camera_that_looks_at((-0.06, 0.02, 0.47), (0.34, 0.06, 0.0), 620.0)
    zeros = (0.0, 0.0, 0.0, 0.0, float(numpy.deg2rad(-90.0)), 0.0)
    start = SceneInThePictures(camera, zeros, 0.0, PlaceOnTheDesk(0.0, 0.0, 0.0), {})
    start = with_the_things_on_the_desk(start, pictures)
    reaches = (40.0, 40.0, 30.0, 20.0, 10.0)
    found = improved(search, start, pictures, reaches, everything_in(start))
    for right, seen in zip(ANSWER.zeros[1:5], found.zeros[1:5], strict=True):
        assert degrees_between(right, seen) < 1.0
    assert found.steps_of_the_delay == pytest.approx(ANSWER.steps_of_the_delay, abs=0.3)
    for episode, place in found.places_of_the_blocks.items():
        assert millimeters_between(place, ANSWER.places_of_the_blocks[episode]) < 4.0


def test_the_camera_of_mujoco_sees_the_same_pixels() -> None:
    """MuJoCo에 넣은 카메라의 자리, 방향, 화각이 이 카메라의 것과 같다."""
    specification = mujoco.MjSpec()
    specification.worldbody.add_camera(name="camera")
    model = specification.compile()
    CAMERA.put_into(model, "camera")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    point = numpy.array([0.28, 0.12, 0.03])
    across, upward, behind = data.camera("camera").xmat.reshape(3, 3).T @ (point - data.camera("camera").xpos)
    focal_length = 240.0 / numpy.tan(numpy.deg2rad(model.cam_fovy[0]) / 2)
    expected = [319.5 + focal_length * across / -behind, 239.5 - focal_length * upward / -behind]
    assert CAMERA.pixels_of(point[None])[0] == pytest.approx(expected, abs=1e-6)
    assert isinstance(CAMERA.with_numbers(CAMERA.as_numbers()), CameraOverTheDesk)
