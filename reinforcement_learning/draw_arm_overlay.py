"""시뮬레이션의 팔을 실제 이미지의 팔에 겹쳐서 그린다. 왼쪽은 영점을 더하기 전, 오른쪽은 더한 뒤다.

실제 책상의 이미지는 그대로 싣지 않는다. 이미지에서 팔(보라색), 상자(어두운 곳), 블록(빨간색)이 차지한 영역만 칠하고,
그 위에 시뮬레이션의 팔, 상자, 블록의 윤곽을 그린다. 추정에 쓰지 않은 검증용 이미지만 쓴다.

실행: python draw_arm_overlay.py --images <이미지 폴더> --scene <scene_of_the_pictures.json>
      --image <저장할 그림 파일.png>
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
from arm_silhouette import ArmSilhouette
from color_segmentation import MAX_BOX_BRIGHTNESS, MIN_PURPLE_RATIO, MIN_RED_RATIO
from cuboid_outline import BLOCK, BOX, compute_cuboid_outline
from estimate_camera_and_joint_zeros import (
    OVERHEAD_CAMERA_NAME,
    evaluate_images,
    read_images,
    read_real_arm_records,
    split_by_episode,
)
from explained_video import REGULAR_FONTS, first_font_on_this_pc
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scene_in_the_pictures import (
    FIRST_STEP,
    DeskImage,
    DeskScene,
    SceneEstimator,
    load_the_scene,
)

DRAWN_IMAGE_COUNT = 3
BACKGROUND_COLOR = (1.0, 1.0, 1.0)
ARM_COLOR = (0.80, 0.77, 0.92)
BOX_COLOR = (0.82, 0.87, 0.82)
BLOCK_COLOR = (0.96, 0.74, 0.70)
BEFORE_COLOR = "#c62828"
AFTER_COLOR = "#1b7f3b"
LINE_WIDTH = 1.4
PANEL_SIZE_INCHES = (4.0, 3.0)
SMALL_FONT_SIZE = 9
DOTS_PER_INCH = 160


def use_korean_font() -> None:
    font_file = first_font_on_this_pc(REGULAR_FONTS, SMALL_FONT_SIZE).path
    font_manager.fontManager.addfont(font_file)
    pyplot.rcParams["font.family"] = font_manager.FontProperties(fname=font_file).get_name()
    pyplot.rcParams["axes.unicode_minus"] = False


def paint_detected_regions(image: DeskImage) -> numpy.ndarray:
    """이미지에서 물체 3가지가 차지한 영역만 옅은 색으로 칠한 그림."""
    height, width = image.purple_ratio.shape
    colors = numpy.tile(numpy.array(BACKGROUND_COLOR), (height, width, 1))
    colors[image.darkness >= -MAX_BOX_BRIGHTNESS] = BOX_COLOR
    colors[image.red_ratio >= MIN_RED_RATIO] = BLOCK_COLOR
    colors[image.purple_ratio >= MIN_PURPLE_RATIO] = ARM_COLOR
    return colors


def draw_outlines(panel: Axes, estimator: SceneEstimator, scene: DeskScene, image: DeskImage, color: str) -> None:
    visible_geoms = estimator.arm.render_geom_ids(
        scene.camera, scene.compute_joint_positions(image, estimator.records_by_episode)
    )
    is_drawn = estimator.arm.find_plastic(visible_geoms).astype(numpy.float64)
    panel.contour(is_drawn, levels=[0.5], colors=color, linewidths=LINE_WIDTH)
    draw_cuboid_outline(panel, compute_cuboid_outline(BOX, scene.box_pose, scene.camera).pixels, color)
    block_pose = scene.block_poses.get(image.episode_index)
    if image.step == FIRST_STEP and block_pose is not None:
        draw_cuboid_outline(panel, compute_cuboid_outline(BLOCK, block_pose, scene.camera).pixels, color)


def draw_cuboid_outline(panel: Axes, pixels: numpy.ndarray, color: str) -> None:
    closed_outline = numpy.vstack([pixels, pixels[:1]])
    panel.plot(closed_outline[:, 0], closed_outline[:, 1], color=color, linewidth=LINE_WIDTH)


def choose_images_to_draw(images: list[DeskImage]) -> list[DeskImage]:
    """팔이 움직이는 이미지 가운데 팔이 가장 크게 보이는 것들. 에피소드마다 하나씩만 고른다."""
    largest_images: dict[int, DeskImage] = {}
    for image in images:
        if image.step == FIRST_STEP:
            continue
        previous_image = largest_images.get(image.episode_index)
        if previous_image is None or compute_arm_area(image) > compute_arm_area(previous_image):
            largest_images[image.episode_index] = image
    return sorted(largest_images.values(), key=compute_arm_area, reverse=True)[:DRAWN_IMAGE_COUNT]


def compute_arm_area(image: DeskImage) -> int:
    return int((image.purple_ratio >= MIN_PURPLE_RATIO).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="시뮬레이션의 팔을 실제 이미지의 팔에 겹쳐서 그린다.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True, help="저장할 그림 파일(.png)")
    arguments = parser.parse_args()

    records = read_real_arm_records()
    episode_indices = {record.number_of_the_episode for record in records}
    images = read_images(arguments.images, OVERHEAD_CAMERA_NAME, episode_indices)
    _, validation_images = split_by_episode(images)
    estimator = SceneEstimator(ArmSilhouette(), records)
    scene = load_the_scene(arguments.scene)
    scene_without_zeros = replace(scene, zeros=(0.0,) * len(scene.zeros))

    use_korean_font()
    images_to_draw = choose_images_to_draw(validation_images)
    width, height = PANEL_SIZE_INCHES
    figure, panels = pyplot.subplots(
        len(images_to_draw), 2, figsize=(width * 2, height * len(images_to_draw)), squeeze=False, layout="constrained"
    )
    for panel_row, image in zip(panels, images_to_draw, strict=True):
        for panel, drawn_scene, color in zip(
            panel_row, (scene_without_zeros, scene), (BEFORE_COLOR, AFTER_COLOR), strict=True
        ):
            panel.imshow(paint_detected_regions(image))
            draw_outlines(panel, estimator, drawn_scene, image, color)
            outline_error_px = evaluate_images(estimator, drawn_scene, [image])[0].median_outline_error_px
            panel.set_xlabel(f"팔의 윤곽 사이의 거리 {outline_error_px:.1f}픽셀", fontsize=SMALL_FONT_SIZE)
            panel.set_xticks([])
            panel.set_yticks([])
    panels[0][0].set_title("영점을 더하기 전")
    panels[0][1].set_title("이미지로 추정한 영점을 더한 뒤")
    handles = [
        Patch(color=ARM_COLOR, label="실제 이미지의 팔"),
        Patch(color=BOX_COLOR, label="실제 이미지의 어두운 곳(상자, 모터, 전선)"),
        Line2D([], [], color=BEFORE_COLOR, label="시뮬레이션의 윤곽(영점을 더하기 전)"),
        Line2D([], [], color=AFTER_COLOR, label="시뮬레이션의 윤곽(영점을 더한 뒤)"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=SMALL_FONT_SIZE, frameon=False)
    figure.savefig(arguments.image, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.image}")


if __name__ == "__main__":
    main()
