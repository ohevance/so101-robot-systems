"""실제 책상의 이미지와 관절 기록으로 카메라의 위치, 관절의 영점, 블록과 상자의 위치를 추정한다(Real2Sim).

측정하기 전에 정한 기준
  1. 추정에 쓰지 않은 이미지에서, 시뮬레이션 팔의 윤곽과 이미지 속 팔의 윤곽 사이의 거리(중앙값)가 3픽셀 이하여야
     한다. 이 카메라에서 3픽셀은 책상에서 약 2.5mm이고, 그리퍼와 블록 사이의 여유(한쪽에 약 1cm)보다 훨씬 작다.
  2. 정답을 아는 이미지(시뮬레이션으로 그린 것)에서 같은 방법으로 추정한 영점의 오차가 1도 이하, 블록 위치의 오차가
     3mm 이하여야 한다
     (tests/test_camera_and_joint_zeros.py).

순서
  1. 카메라의 위치를 대략 정한다. 위치와 방향의 후보 가운데, 이미지의 보라색과 시뮬레이션의 팔이 가장 많이 겹치는 것을
     고른다.
  2. 손목의 회전(wrist_roll)은 90도씩 다른 4가지를 비교해서 고른다. 영점이 몇 도가 아니라 90도 다를 수 있기 때문이다.
  3. 추정용 이미지로 모든 값을 함께 맞춘다. 처음에는 40픽셀 떨어진 곳까지 찾고, 나중에는 10픽셀 안에서만 찾는다.
  4. 검증용 이미지에서 윤곽 사이의 거리를 측정한다. 카메라와 영점은 그대로 두고 블록의 위치만 이미지마다 추정한다.

이미지의 이름은 <카메라>_episode_<번호>_step_<스텝>.jpg다. 이 데이터셋에서는 두 카메라의 이름이 서로 바뀌어 있다.
위에서 내려다본 이미지가 wrist이고, 손목에서 본 이미지가 top이다.

실행: python estimate_camera_and_joint_zeros.py --images <이미지 폴더> --output <결과 폴더>
"""

import argparse
import csv
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from arm_silhouette import BODIES_ROTATED_BY_WRIST_ROLL, ArmSilhouette
from color_segmentation import (
    MAX_BOX_BRIGHTNESS,
    MIN_PURPLE_RATIO,
    MIN_RED_RATIO,
    find_edge_distances,
)
from cuboid_outline import BLOCK, BOX, ObjectPose, compute_cuboid_outline
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW, JointRecord, records_of_the_real_arm
from overhead_camera import OverheadCamera, make_camera_looking_at
from PIL import Image
from scene_in_the_pictures import (
    FIRST_BLOCK_INDEX,
    FIRST_STEP,
    FIRST_ZERO_INDEX,
    ZERO_NAMES,
    DeskImage,
    DeskScene,
    SceneEstimator,
    make_desk_image,
    save_scene,
)

OVERHEAD_CAMERA_NAME = "wrist"
IMAGE_NAME_PATTERN = re.compile(r"(?P<camera>\w+?)_episode_(?P<episode>\d+)_step_(?P<step>\d+)")
SCENE_FILE_NAME = "scene_of_the_pictures.json"
TABLE_NAME = "misfits_of_the_pictures.csv"

MAX_OUTLINE_ERROR_PX = 3.0

# 카메라의 위치를 대략 정할 때 비교하는 후보들(m, 픽셀). 카메라는 팔의 밑동 위쪽에서 책상의 가운데를 본다.
CAMERA_X_CANDIDATES_M = (-0.10, 0.0)
CAMERA_HEIGHT_CANDIDATES_M = (0.35, 0.45, 0.55)
LOOK_AT_X_CANDIDATES_M = (0.28, 0.36)
LOOK_AT_Y_CANDIDATES_M = (-0.06, 0.0, 0.06, 0.12)
FOCAL_LENGTH_CANDIDATES_PX = (550.0, 650.0)
WRIST_ROLL_CANDIDATES_DEG = (0.0, 90.0, 180.0, -90.0)
INITIAL_GUESS_IMAGE_COUNT = 6

# 물체의 위치를 대략 정할 때 비교하는 격자(m).
OBJECT_GRID_STEP_M = 0.01
MIN_OBJECT_X_M, MAX_OBJECT_X_M = 0.18, 0.42
MAX_OBJECT_Y_M, MIN_OBJECT_Y_M = 0.32, -0.28
OBJECT_SEARCH_RANGE_PX = 12.0
MIN_RED_PIXEL_COUNT = 60

SEARCH_RANGES_WITHOUT_GRIPPER_PX = (40.0, 40.0, 30.0, 20.0)
FULL_SEARCH_RANGES_PX = (20.0, 20.0, 15.0, 15.0, 10.0)
MAX_EXTRA_ITERATIONS = 15
ZERO_CONVERGENCE_THRESHOLD_RAD = float(numpy.deg2rad(0.1))
FOCAL_LENGTH_CONVERGENCE_THRESHOLD_PX = 1.0
BLOCK_SEARCH_RANGES_PX = (10.0, 10.0, 10.0, 10.0)
VALIDATION_SEARCH_RANGE_PX = 20.0
# 값들을 벡터로 나타낼 때, 손목 회전의 영점과 그리퍼의 영점이 있는 위치.
WRIST_ROLL_ZERO_INDEX = FIRST_ZERO_INDEX + 3
GRIPPER_ZERO_INDEX = FIRST_ZERO_INDEX + 4
WRIST_ROLL_JOINT = 4


@dataclass(frozen=True)
class ImageResult:
    """이미지 한 장에서, 팔의 윤곽 사이의 거리(픽셀, 중앙값)와 겹친 비율."""

    image: DeskImage
    median_outline_error_px: float
    overlap_ratio: float


def read_images(directory: Path, camera_name: str, episode_indices: set[int]) -> list[DeskImage]:
    desk_images = []
    for path in sorted(directory.glob("*.jpg")):
        name_match = IMAGE_NAME_PATTERN.fullmatch(path.stem)
        if (
            name_match is None
            or name_match["camera"] != camera_name
            or int(name_match["episode"]) not in episode_indices
        ):
            continue
        with Image.open(path) as image_file:
            pixels = numpy.asarray(image_file.convert("RGB"))
        desk_images.append(make_desk_image(int(name_match["episode"]), int(name_match["step"]), pixels))
    return desk_images


def split_by_episode(images: list[DeskImage]) -> tuple[list[DeskImage], list[DeskImage]]:
    """에피소드를 번갈아 두 묶음으로 나눈다. 첫째 묶음은 추정에, 둘째 묶음은 검증에 쓴다.

    팔이 움직이는 이미지는 일부 에피소드에만 있어서, 그 에피소드들은 따로 번갈아 나눈다.
    """
    moving_episodes = sorted({image.episode_index for image in images if image.step != FIRST_STEP})
    still_episodes = sorted({image.episode_index for image in images} - set(moving_episodes))
    estimation_episodes = set(moving_episodes[0::2]) | set(still_episodes[0::2])
    return (
        [image for image in images if image.episode_index in estimation_episodes],
        [image for image in images if image.episode_index not in estimation_episodes],
    )


def overlap_of_the_arm(estimator: SceneEstimator, scene: DeskScene, image: DeskImage) -> float:
    """시뮬레이션의 팔이 보이는 영역과 이미지의 보라색 영역이 겹친 비율(교집합 넓이 / 합집합 넓이)."""
    parts = estimator.arm.render_geom_ids(
        scene.camera, scene.compute_joint_positions(image, estimator.records_by_episode)
    )
    is_drawn = estimator.arm.find_plastic(parts)
    is_purple = image.purple_ratio >= MIN_PURPLE_RATIO
    return float((is_drawn & is_purple).sum() / max((is_drawn | is_purple).sum(), 1))


def compute_mean_overlap(estimator: SceneEstimator, scene: DeskScene, images: Sequence[DeskImage]) -> float:
    return float(numpy.mean([overlap_of_the_arm(estimator, scene, image) for image in images]))


def choose_evenly_spaced_images(images: list[DeskImage], image_count: int) -> list[DeskImage]:
    """팔이 움직이는 이미지 가운데 몇 장을 일정한 간격으로 고른다."""
    moving_images = [image for image in images if image.step != FIRST_STEP]
    image_indices = numpy.linspace(0, len(moving_images) - 1, min(image_count, len(moving_images))).astype(int)
    return [moving_images[image_index] for image_index in image_indices]


def make_camera_candidates() -> list[OverheadCamera]:
    cameras = []
    for camera_x, camera_height, look_at_x, look_at_y, focal_length_px in itertools.product(
        CAMERA_X_CANDIDATES_M,
        CAMERA_HEIGHT_CANDIDATES_M,
        LOOK_AT_X_CANDIDATES_M,
        LOOK_AT_Y_CANDIDATES_M,
        FOCAL_LENGTH_CANDIDATES_PX,
    ):
        position, look_at_position = (camera_x, 0.0, camera_height), (look_at_x, look_at_y, 0.0)
        cameras.append(make_camera_looking_at(position, look_at_position, focal_length_px))
    return cameras


def guess_camera(estimator: SceneEstimator, images: list[DeskImage]) -> DeskScene:
    """영점은 0으로 두고, 카메라 후보 가운데 팔이 가장 많이 겹치는 것을 고른다."""
    chosen_parameters = choose_evenly_spaced_images(images, INITIAL_GUESS_IMAGE_COUNT)
    zeros = (0.0,) * len(estimator.arm.data.qpos)
    unknown_pose = ObjectPose(0.0, 0.0, 0.0)
    scenes = [DeskScene(camera, zeros, 0.0, unknown_pose, {}) for camera in make_camera_candidates()]
    overlap_ratios = [compute_mean_overlap(estimator, scene, chosen_parameters) for scene in scenes]
    best = int(numpy.argmax(overlap_ratios))
    print(f"      카메라 후보 {len(scenes)}개 가운데 {best + 1}번째: 겹친 비율 {overlap_ratios[best]:.2f}", flush=True)
    return scenes[best]


def refine_until_converged(
    estimator: SceneEstimator,
    scene: DeskScene,
    images: list[DeskImage],
    search_ranges_px: Sequence[float],
    is_parameter_updated: numpy.ndarray,
) -> DeskScene:
    """정해 둔 거리만큼씩 찾으면서 고친 다음, 마지막 거리에서 값이 거의 바뀌지 않을 때까지 더 고친다.

    더 고칠 때는 계산한 변화의 절반만 적용한다. 전부 적용하면 그리퍼의 영점이 1.1도와 2.1도 사이를 계속 왔다 갔다
    한다.
    """
    prior_scene = scene
    for iteration_index, search_range_px in enumerate(
        (*search_ranges_px, *search_ranges_px[-1:] * MAX_EXTRA_ITERATIONS)
    ):
        previous_scene = scene
        scene = estimator.refine(scene, images, prior_scene, search_range_px, is_parameter_updated)
        if iteration_index >= len(search_ranges_px):
            scene = average_scenes(previous_scene, scene)
        print(
            f"      {search_range_px:.0f}픽셀 안에서 찾음 | 초점 거리 {scene.camera.focal_length_px:.0f}픽셀, "
            f"더할 각도 {numpy.rad2deg(scene.zeros[1:]).round(1).tolist()}도, 지연 {scene.delay_steps:.1f}스텝",
            flush=True,
        )
        if search_range_px == search_ranges_px[-1] and has_converged(previous_scene, scene):
            break
    return scene


def average_scenes(previous_scene: DeskScene, refined_scene: DeskScene) -> DeskScene:
    return previous_scene.from_vector((previous_scene.to_vector() + refined_scene.to_vector()) / 2)


def has_converged(previous_scene: DeskScene, refined_scene: DeskScene) -> bool:
    """한 번 더 고쳐도 영점과 카메라가 거의 바뀌지 않는지."""
    max_zero_change_rad = float(numpy.max(numpy.abs(numpy.subtract(refined_scene.zeros, previous_scene.zeros))))
    focal_length_change_px = abs(refined_scene.camera.focal_length_px - previous_scene.camera.focal_length_px)
    return (
        max_zero_change_rad < ZERO_CONVERGENCE_THRESHOLD_RAD
        and focal_length_change_px < FOCAL_LENGTH_CONVERGENCE_THRESHOLD_PX
    )


def select_all(scene: DeskScene) -> numpy.ndarray:
    return numpy.ones(len(scene.to_vector()), dtype=bool)


def select_all_but_gripper(scene: DeskScene) -> numpy.ndarray:
    """손목 회전과 그리퍼의 영점은 아직 모르므로 그대로 두고 그리퍼의 윤곽도 쓰지 않는다. 나머지 값만 먼저
    추정한다."""
    is_selected = select_all(scene)
    is_selected[[WRIST_ROLL_ZERO_INDEX, GRIPPER_ZERO_INDEX]] = False
    return is_selected


def select_blocks_only(scene: DeskScene) -> numpy.ndarray:
    is_selected = numpy.zeros(len(scene.to_vector()), dtype=bool)
    is_selected[FIRST_BLOCK_INDEX:] = True
    return is_selected


def set_wrist_roll(scene: DeskScene, angle_deg: float) -> DeskScene:
    zeros = list(scene.zeros)
    zeros[WRIST_ROLL_JOINT] = float(numpy.deg2rad(angle_deg))
    return replace(scene, zeros=tuple(zeros))


def choose_wrist_roll(estimator: SceneEstimator, scene: DeskScene, images: list[DeskImage]) -> DeskScene:
    """손목을 90도씩 돌려 보고 팔이 가장 많이 겹치는 것을 고른다. 손목 카메라를 고정하는 부품이 있는 쪽에서 차이가
    난다."""
    moving_images = [image for image in images if image.step != FIRST_STEP]
    best_scene, best_overlap = scene, -1.0
    for angle_deg in WRIST_ROLL_CANDIDATES_DEG:
        rotated_scene = set_wrist_roll(scene, angle_deg)
        overlap_ratio = compute_mean_overlap(estimator, rotated_scene, moving_images)
        print(f"      손목에 {angle_deg:4.0f}도를 더하면 팔이 겹친 비율 {overlap_ratio:.3f}", flush=True)
        if overlap_ratio > best_overlap:
            best_scene, best_overlap = rotated_scene, overlap_ratio
    return best_scene


def make_pose_candidates() -> list[ObjectPose]:
    candidate_poses = []
    for forward in numpy.arange(MIN_OBJECT_X_M, MAX_OBJECT_X_M, OBJECT_GRID_STEP_M):
        for left_m in numpy.arange(MIN_OBJECT_Y_M, MAX_OBJECT_Y_M, OBJECT_GRID_STEP_M):
            candidate_poses.append(ObjectPose(float(forward), float(left_m), 0.0))
    return candidate_poses


def guess_box_pose(image: DeskImage, camera: OverheadCamera) -> ObjectPose:
    """격자의 위치 가운데, 상자의 윤곽이 이미지에서 어두운 영역의 경계와 가장 잘 맞는 위치."""
    best_pose = ObjectPose(0.0, 0.0, 0.0)
    best_agreement = -1.0
    for candidate_pose in make_pose_candidates():
        outline = compute_cuboid_outline(BOX, candidate_pose, camera)
        distances = find_edge_distances(
            image.darkness, -MAX_BOX_BRIGHTNESS, outline.pixels, outline.normals, OBJECT_SEARCH_RANGE_PX
        )
        absolute_errors = numpy.nan_to_num(numpy.abs(distances), nan=OBJECT_SEARCH_RANGE_PX)
        agreement = float(numpy.mean(1.0 - absolute_errors / OBJECT_SEARCH_RANGE_PX))
        if agreement > best_agreement:
            best_pose, best_agreement = candidate_pose, agreement
    return best_pose


def guess_block_pose(image: DeskImage, camera: OverheadCamera, box_pose: ObjectPose) -> ObjectPose | None:
    """빨간 픽셀들이 모인 곳의 중심. 이전 시범에서 상자에 넣은 블록은 뺀다. 빨간 픽셀이 거의 없으면 None이다."""
    rows, columns = numpy.nonzero(image.red_ratio >= MIN_RED_RATIO)
    desk_points = camera.compute_points_on_desk(
        numpy.column_stack([columns, rows]).astype(numpy.float64), BLOCK.height_m / 2
    )
    is_on_desk = (
        (desk_points[:, 0] > MIN_OBJECT_X_M)
        & (desk_points[:, 0] < MAX_OBJECT_X_M)
        & (desk_points[:, 1] > MIN_OBJECT_Y_M)
        & (desk_points[:, 1] < MAX_OBJECT_Y_M)
    )
    is_in_box = (numpy.abs(desk_points[:, 0] - box_pose.forward_m) < BOX.length_x_m / 2) & (
        numpy.abs(desk_points[:, 1] - box_pose.left_m) < BOX.length_y_m / 2
    )
    block_points = desk_points[is_on_desk & ~is_in_box]
    if len(block_points) < MIN_RED_PIXEL_COUNT:
        return None
    forward_m, left_m, _ = numpy.median(block_points, axis=0)
    return ObjectPose(float(forward_m), float(left_m), 0.0)


def add_object_poses(scene: DeskScene, images: list[DeskImage]) -> DeskScene:
    """팔이 움직이기 전의 이미지에서 상자와 블록의 위치를 대략 구해서 장면에 넣는다."""
    first_step_images = [image for image in images if image.step == FIRST_STEP]
    box_pose = guess_box_pose(first_step_images[0], scene.camera)
    block_poses = {}
    for image in first_step_images:
        block_pose = guess_block_pose(image, scene.camera, box_pose)
        if block_pose is not None:
            block_poses[image.episode_index] = block_pose
    return replace(scene, box_pose=box_pose, block_poses=block_poses)


def estimate_scene(estimator: SceneEstimator, images: list[DeskImage]) -> DeskScene:
    """추정용 이미지만으로 모든 값을 추정한다."""
    print("[1] 카메라의 위치를 대략 정합니다.", flush=True)
    scene = guess_camera(estimator, images)
    camera_position = scene.camera.compute_position()
    print(
        f"      팔의 밑동에서 앞으로 {camera_position[0]:.2f}m, 높이 {camera_position[2]:.2f}m",
        flush=True,
    )
    moving_images = [image for image in images if image.step != FIRST_STEP]
    estimator.arm.exclude_body_outlines(BODIES_ROTATED_BY_WRIST_ROLL)
    scene = refine_until_converged(
        estimator, scene, moving_images, SEARCH_RANGES_WITHOUT_GRIPPER_PX, select_all_but_gripper(scene)
    )
    estimator.arm.exclude_body_outlines(())
    print("[2] 손목의 회전을 고릅니다.", flush=True)
    scene = choose_wrist_roll(estimator, scene, images)
    print("[3] 모든 값을 함께 맞춥니다.", flush=True)
    scene = add_object_poses(scene, images)
    return refine_until_converged(estimator, scene, images, FULL_SEARCH_RANGES_PX, select_all(scene))


def estimate_block_poses(estimator: SceneEstimator, scene: DeskScene, images: list[DeskImage]) -> DeskScene:
    """카메라와 영점은 그대로 두고, 이미지마다 블록의 위치만 추정한다."""
    first_step_images = [image for image in images if image.step == FIRST_STEP]
    block_poses = {}
    for image in first_step_images:
        block_pose = guess_block_pose(image, scene.camera, scene.box_pose)
        if block_pose is not None:
            block_poses[image.episode_index] = block_pose
    scene = replace(scene, block_poses=block_poses)
    for search_range_px in BLOCK_SEARCH_RANGES_PX:
        scene = estimator.refine(scene, first_step_images, scene, search_range_px, select_blocks_only(scene))
    return scene


def evaluate_images(estimator: SceneEstimator, scene: DeskScene, images: list[DeskImage]) -> list[ImageResult]:
    """이미지마다 윤곽 사이의 거리를 구한다. 가려져서 색의 경계를 찾지 못한 점은 가장 많이 벗어난 것으로 계산한다."""
    image_results = []
    for image in images:
        outline = estimator.arm.compute_outline(
            scene.camera, scene.compute_joint_positions(image, estimator.records_by_episode)
        )
        distances = find_edge_distances(
            image.purple_ratio, MIN_PURPLE_RATIO, outline.pixels, outline.normals, VALIDATION_SEARCH_RANGE_PX
        )
        absolute_errors = numpy.nan_to_num(numpy.abs(distances), nan=VALIDATION_SEARCH_RANGE_PX)
        overlap_ratio = overlap_of_the_arm(estimator, scene, image)
        image_results.append(ImageResult(image, float(numpy.median(absolute_errors)), overlap_ratio))
    return image_results


def compute_median_outline_error(image_results: list[ImageResult]) -> float:
    return float(numpy.median([image_result.median_outline_error_px for image_result in image_results]))


def compute_median_overlap(image_results: list[ImageResult]) -> float:
    return float(numpy.median([image_result.overlap_ratio for image_result in image_results]))


def save_table(groups: dict[str, list[ImageResult]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["group", "episode", "step", "median_outline_error_px", "overlap_ratio"])
        for group_name, image_results in groups.items():
            for image_result in image_results:
                image = image_result.image
                median_error_px, overlap_ratio = (
                    round(image_result.median_outline_error_px, 2),
                    round(image_result.overlap_ratio, 4),
                )
                writer.writerow([group_name, image.episode_index, image.step, median_error_px, overlap_ratio])


def select_moving_results(image_results: list[ImageResult]) -> list[ImageResult]:
    return [image_result for image_result in image_results if image_result.image.step != FIRST_STEP]


def read_real_arm_records() -> list[JointRecord]:
    return records_of_the_real_arm(LIMITS_OF_THE_REAL_JAW)


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 책상의 이미지로 카메라의 위치와 관절의 영점을 추정한다.")
    parser.add_argument("--images", type=Path, required=True, help="이미지(.jpg)가 있는 폴더")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", default=OVERHEAD_CAMERA_NAME, help="위에서 본 카메라의 이름")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    records = read_real_arm_records()
    episode_indices = {record.number_of_the_episode for record in records}
    images = read_images(arguments.images, arguments.camera, episode_indices)
    estimation_images, validation_images = split_by_episode(images)
    print(f"이미지 {len(images)}장: 추정용 {len(estimation_images)}장, 검증용 {len(validation_images)}장")
    estimator = SceneEstimator(ArmSilhouette(), records)
    scene = estimate_scene(estimator, estimation_images)
    print("[4] 블록의 위치를 이미지마다 추정하고, 검증용 이미지에서 윤곽 사이의 거리를 측정합니다.", flush=True)
    scene = estimate_block_poses(estimator, scene, images)

    estimation_results, validation_results = (
        evaluate_images(estimator, scene, estimation_images),
        evaluate_images(estimator, scene, validation_images),
    )
    scene_without_zeros = replace(scene, zeros=(0.0,) * len(scene.zeros))
    results_without_zeros = evaluate_images(estimator, scene_without_zeros, validation_images)
    groups = {
        "to find": estimation_results,
        "to check": validation_results,
        "to check, without the zeros": results_without_zeros,
    }
    save_table(groups, arguments.output / TABLE_NAME)
    median_error_px = compute_median_outline_error(select_moving_results(validation_results))
    summary = {
        "estimation_image_count": len(estimation_images),
        "validation_image_count": len(validation_images),
        "estimation_outline_error_px": round(
            compute_median_outline_error(select_moving_results(estimation_results)), 2
        ),
        "validation_outline_error_px": round(median_error_px, 2),
        "outline_error_without_zeros_px": round(
            compute_median_outline_error(select_moving_results(results_without_zeros)), 2
        ),
        "validation_overlap_ratio": round(compute_median_overlap(select_moving_results(validation_results)), 3),
        "overlap_ratio_without_zeros": round(compute_median_overlap(select_moving_results(results_without_zeros)), 3),
        "max_outline_error_px": MAX_OUTLINE_ERROR_PX,
    }
    save_scene(scene, arguments.output / SCENE_FILE_NAME, summary)
    print_results(scene, summary)
    print(f"[저장] {arguments.output}")


def print_results(scene: DeskScene, summary: dict[str, object]) -> None:
    camera = scene.camera
    ahead_m, left_m, height_m = camera.compute_position()
    field_of_view_deg = numpy.rad2deg(camera.compute_vertical_field_of_view())
    print(f"[카메라] 초점 거리 {camera.focal_length_px:.0f}픽셀(세로 시야각 {field_of_view_deg:.1f}도)")
    print(f"  위치: 밑동에서 앞으로 {ahead_m * 100:.1f}cm, 왼쪽으로 {left_m * 100:.1f}cm, 높이 {height_m * 100:.1f}cm")
    print(f"  지연: {scene.delay_steps:.2f}스텝({scene.delay_steps * 1000 / 30:.0f}ms)")
    for joint_name, zero_rad in zip(ZERO_NAMES, scene.zeros, strict=True):
        print(f"[영점] {joint_name}: 읽은 각도에 {numpy.rad2deg(zero_rad):+.1f}도를 더한다")
    box_pose = scene.box_pose
    print(
        f"[상자] 앞으로 {box_pose.forward_m * 100:.1f}cm, 왼쪽으로 {box_pose.left_m * 100:.1f}cm, "
        f"{numpy.rad2deg(box_pose.yaw_rad):.1f}도 회전 | [블록] 위치를 추정한 에피소드 {len(scene.block_poses)}개"
    )
    median_error_px = summary["validation_outline_error_px"]
    verdict = "기준에 못 미침"
    if median_error_px <= MAX_OUTLINE_ERROR_PX:
        verdict = "통과"
    print(
        f"[판정] 추정에 쓰지 않은 이미지에서 팔의 윤곽 사이의 거리 {median_error_px}픽셀"
        f"(기준 {MAX_OUTLINE_ERROR_PX}픽셀 이하) | {verdict}"
    )
    print(
        f"  영점을 더하지 않으면 {summary['outline_error_without_zeros_px']}픽셀. "
        f"겹친 비율은 {summary['overlap_ratio_without_zeros']} → {summary['validation_overlap_ratio']}"
    )


if __name__ == "__main__":
    main()
