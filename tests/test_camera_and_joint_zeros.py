"""이미지로 카메라의 위치와 관절의 영점 추정하기: 카메라 계산, 색의 경계 찾기, 물체의 윤곽, 정답을 아는 이미지로
확인."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("PIL")

from arm_silhouette import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    ArmSilhouette,
    find_edges,
)
from color_segmentation import (  # noqa: E402  위와 같은 이유다.
    MIN_PURPLE_RATIO,
    MIN_RED_RATIO,
    compute_purple_ratio,
    compute_red_ratio,
    find_edge_distances,
)
from cuboid_outline import (  # noqa: E402  위와 같은 이유다.
    BLOCK,
    BOX,
    ObjectPose,
    compute_corners,
    compute_cuboid_outline,
    project_cuboid_outline,
)
from estimate_camera_and_joint_zeros import (  # noqa: E402  위와 같은 이유다.
    add_object_poses,
    choose_wrist_roll,
    guess_block_pose,
    read_real_arm_records,
    refine_until_converged,
    select_all,
    split_by_episode,
)
from overhead_camera import (  # noqa: E402  위와 같은 이유다.
    OverheadCamera,
    convert_matrix_to_rotation_vector,
    convert_rotation_vector_to_matrix,
    make_camera_looking_at,
)
from scene_in_the_pictures import (  # noqa: E402  위와 같은 이유다.
    DeskImage,
    DeskScene,
    SceneEstimator,
    load_the_scene,
    save_scene,
)
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.
from synthetic_images import SyntheticImageRenderer  # noqa: E402  위와 같은 이유다.
from validate_scene_estimation import compute_angle_difference_deg, compute_distance_mm  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 내려받지 않은 PC")
requires_rendering = pytest.mark.skipif(
    "MUJOCO_GL" not in os.environ, reason="화면을 그리는 방식(MUJOCO_GL)을 정하지 않은 PC"
)

CAMERA = make_camera_looking_at((-0.07, 0.02, 0.46), (0.35, 0.07, 0.0), 600.0)
TRUE_SCENE = DeskScene(
    camera=CAMERA,
    zeros=tuple(numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -89.0, 1.0]).tolist()),
    delay_steps=1.6,
    box_pose=ObjectPose(0.30, 0.185, 0.08),
    block_poses={
        10: ObjectPose(0.262, 0.050, 0.05),
        14: ObjectPose(0.280, -0.160, -0.05),
        23: ObjectPose(0.335, -0.100, 0.02),
    },
)
IMAGE_KEYS = ((10, 0), (14, 0), (23, 0), (10, 448), (14, 123), (19, 413), (23, 190), (39, 311), (43, 294))
RED_INDEX = (200, 85, 75)
DESK_COLOR = (200, 195, 180)
PURPLE_INDEX = (75, 55, 175)
BLACK = (40, 38, 42)


@pytest.fixture(scope="module")
def rendered_images() -> list[DeskImage]:
    image_renderer = SyntheticImageRenderer(TRUE_SCENE, read_real_arm_records())
    paint_detected_regions = [image_renderer.render_image(episode, step) for episode, step in IMAGE_KEYS]
    image_renderer.close()
    return paint_detected_regions


@pytest.fixture(scope="module")
def estimator() -> SceneEstimator:
    return SceneEstimator(ArmSilhouette(), read_real_arm_records())


def test_rotation_vector_is_recovered_from_matrix() -> None:
    rotation_vector = numpy.array([0.3, -1.1, 0.7])
    assert convert_matrix_to_rotation_vector(convert_rotation_vector_to_matrix(rotation_vector)) == pytest.approx(
        rotation_vector, abs=1e-9
    )
    assert convert_rotation_vector_to_matrix((0.0, 0.0, 0.0)) == pytest.approx(numpy.eye(3))


def test_look_at_point_is_at_the_image_center() -> None:
    pixels = CAMERA.project_points(numpy.array([[0.35, 0.07, 0.0]]))
    assert pixels[0] == pytest.approx([319.5, 239.5], abs=1e-6)
    assert CAMERA.compute_position() == pytest.approx([-0.07, 0.02, 0.46], abs=1e-9)


def test_forward_is_up_and_left_is_left_in_the_image() -> None:
    middle_pixel, farther_pixel, left_pixel = CAMERA.project_points(
        numpy.array([[0.30, 0.05, 0.0], [0.35, 0.05, 0.0], [0.30, 0.10, 0.0]])
    )
    assert farther_pixel[1] < middle_pixel[1]
    assert left_pixel[0] < middle_pixel[0]


def test_pixel_maps_back_to_the_same_desk_position() -> None:
    poses = numpy.array([[0.28, -0.12, 0.015], [0.40, 0.20, 0.015]])
    assert CAMERA.compute_points_on_desk(CAMERA.project_points(poses), 0.015) == pytest.approx(poses, abs=1e-9)


def test_color_edge_is_found_between_pixels() -> None:
    ratios = numpy.zeros((40, 60))
    ratios[:, :30] = 1.0
    ratios[:, 30] = 0.25
    pixels = numpy.array([[25.0, 20.0], [33.0, 20.0]])
    normals = numpy.array([[1.0, 0.0], [1.0, 0.0]])
    distances = find_edge_distances(ratios, 0.5, pixels, normals, 10.0)
    # 29번 픽셀은 1, 30번은 0.25라서, 0.5가 되는 곳은 29와 2/3이다.
    assert distances == pytest.approx([29 + 2 / 3 - 25.0, 29 + 2 / 3 - 33.0], abs=1e-6)


def test_missing_edge_gives_nan() -> None:
    ratios = numpy.ones((40, 60))
    distances = find_edge_distances(ratios, 0.5, numpy.array([[25.0, 20.0]]), numpy.array([[1.0, 0.0]]), 10.0)
    assert numpy.isnan(distances).all()


def test_object_colors_are_distinguished() -> None:
    image = numpy.array([[RED_INDEX, DESK_COLOR, PURPLE_INDEX, BLACK]], dtype=numpy.uint8)
    assert (compute_red_ratio(image)[0] >= MIN_RED_RATIO).tolist() == [True, False, False, False]
    assert (compute_purple_ratio(image)[0] >= MIN_PURPLE_RATIO).tolist() == [False, False, True, False]


def test_cuboid_corners_match_size_and_yaw() -> None:
    corners = compute_corners(BOX, ObjectPose(0.3, 0.2, numpy.pi / 2))
    assert numpy.ptp(corners, axis=0) == pytest.approx([0.16, 0.13, 0.07])
    assert corners.mean(axis=0) == pytest.approx([0.3, 0.2, 0.035])


def test_cuboid_outline_normals_point_outward() -> None:
    outline = compute_cuboid_outline(BLOCK, ObjectPose(0.3, 0.0, 0.2), CAMERA)
    outline_center = outline.pixels.mean(axis=0)
    assert (((outline.pixels - outline_center) * outline.normals).sum(axis=1) > 0.0).all()
    assert numpy.linalg.norm(outline.normals, axis=1) == pytest.approx(1.0)


def test_outline_points_move_with_the_cuboid() -> None:
    pose, pixel_shift = ObjectPose(0.3, 0.0, 0.2), ObjectPose(0.3, -0.01, 0.2)
    outline = compute_cuboid_outline(BLOCK, pose, CAMERA)
    assert project_cuboid_outline(outline, BLOCK, pose, CAMERA) == pytest.approx(outline.pixels)
    assert (project_cuboid_outline(outline, BLOCK, pixel_shift, CAMERA)[:, 0] > outline.pixels[:, 0]).all()


def test_edge_normals_point_to_the_desk() -> None:
    is_object = numpy.zeros((60, 80), dtype=bool)
    is_object[20:40, 30:60] = True
    rows, columns, normals = find_edges(is_object, ~is_object)
    is_left_side_middle = (columns == 30) & (rows > 27) & (rows < 32)
    assert normals[is_left_side_middle] == pytest.approx(numpy.tile([-1.0, 0.0], (4, 1)), abs=1e-9)


def test_screw_hole_is_not_an_edge() -> None:
    is_object = numpy.zeros((60, 80), dtype=bool)
    is_object[20:40, 30:60] = True
    is_object[29:32, 44:47] = False
    rows, columns, _ = find_edges(is_object, ~is_object)
    is_around_hole = (numpy.abs(rows - 30) < 5) & (numpy.abs(columns - 45) < 5)
    assert not is_around_hole.any()


def test_scene_is_recovered_from_its_vector() -> None:
    recovered = TRUE_SCENE.from_vector(TRUE_SCENE.to_vector())
    assert recovered.to_vector() == pytest.approx(TRUE_SCENE.to_vector())
    assert recovered.block_poses == TRUE_SCENE.block_poses


def test_scene_is_the_same_after_saving_and_loading(tmp_path: Path) -> None:
    save_scene(TRUE_SCENE, tmp_path / "scene.json", {"pictures": 9})
    recovered = load_the_scene(tmp_path / "scene.json")
    assert recovered.zeros == pytest.approx(TRUE_SCENE.zeros, abs=1e-4)
    assert recovered.camera.compute_position() == pytest.approx(TRUE_SCENE.camera.compute_position(), abs=1e-5)
    assert recovered.block_poses[14].left_m == pytest.approx(-0.160)


def test_split_groups_share_no_episode() -> None:
    empty_image = numpy.zeros((1, 1))
    rendered_images = [DeskImage(episode, step, empty_image, empty_image, empty_image) for episode, step in IMAGE_KEYS]
    estimation_images, validation_images = split_by_episode(rendered_images)
    assert not {image.episode_index for image in estimation_images} & {
        image.episode_index for image in validation_images
    }
    assert len(estimation_images) + len(validation_images) == len(rendered_images)


@requires_rendering
def test_block_pose_is_guessed_from_red_pixels(rendered_images: list[DeskImage]) -> None:
    pose = guess_block_pose(rendered_images[1], CAMERA, TRUE_SCENE.box_pose)
    assert pose is not None
    assert compute_distance_mm(pose, TRUE_SCENE.block_poses[14]) < 10.0


@requires_rendering
def test_wrist_roll_is_chosen_by_overlap(rendered_images: list[DeskImage], estimator: SceneEstimator) -> None:
    rotated_scene = choose_wrist_roll(
        estimator, replace(TRUE_SCENE, zeros=(*TRUE_SCENE.zeros[:4], 0.0, TRUE_SCENE.zeros[5])), rendered_images
    )
    assert numpy.rad2deg(rotated_scene.zeros[4]) == pytest.approx(-90.0)


@requires_rendering
def test_estimation_recovers_known_scene(rendered_images: list[DeskImage], estimator: SceneEstimator) -> None:
    """영점을 전혀 모르고 카메라 위치도 약 2cm 틀린 상태에서 시작해도, 정답을 찾는다."""
    camera = make_camera_looking_at((-0.06, 0.02, 0.47), (0.34, 0.06, 0.0), 620.0)
    zeros = (0.0, 0.0, 0.0, 0.0, float(numpy.deg2rad(-90.0)), 0.0)
    initial_scene = DeskScene(camera, zeros, 0.0, ObjectPose(0.0, 0.0, 0.0), {})
    initial_scene = add_object_poses(initial_scene, rendered_images)
    search_ranges_px = (40.0, 40.0, 30.0, 20.0, 10.0)
    estimated_scene = refine_until_converged(
        estimator, initial_scene, rendered_images, search_ranges_px, select_all(initial_scene)
    )
    for true_value, estimated_value in zip(TRUE_SCENE.zeros[1:5], estimated_scene.zeros[1:5], strict=True):
        assert compute_angle_difference_deg(true_value, estimated_value) < 1.0
    assert estimated_scene.delay_steps == pytest.approx(TRUE_SCENE.delay_steps, abs=0.3)
    for episode, pose in estimated_scene.block_poses.items():
        assert compute_distance_mm(pose, TRUE_SCENE.block_poses[episode]) < 4.0


def test_mujoco_camera_gives_the_same_pixels() -> None:
    """MuJoCo에 적용한 카메라의 위치, 방향, 시야각이 원래 카메라와 같다."""
    specification = mujoco.MjSpec()
    specification.worldbody.add_camera(name="camera")
    model = specification.compile()
    CAMERA.apply_to_model(model, "camera")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    point = numpy.array([0.28, 0.12, 0.03])
    x_px, up_axis, behind = data.camera("camera").xmat.reshape(3, 3).T @ (point - data.camera("camera").xpos)
    focal_length_px = 240.0 / numpy.tan(numpy.deg2rad(model.cam_fovy[0]) / 2)
    expected = [319.5 + focal_length_px * x_px / -behind, 239.5 - focal_length_px * up_axis / -behind]
    assert CAMERA.project_points(point[None])[0] == pytest.approx(expected, abs=1e-6)
    assert isinstance(CAMERA.from_vector(CAMERA.to_vector()), OverheadCamera)
