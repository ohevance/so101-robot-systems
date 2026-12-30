"""시뮬레이션의 팔을 실제 사진의 팔에 겹쳐 그린다. 왼쪽은 영점을 더하기 전, 오른쪽은 더한 뒤다.

실제 책상의 사진은 그대로 싣지 않는다. 사진에서 팔(보라색), 상자(어두운 곳), 블록(빨간색)이 차지한 자리만 칠한다.
그 위에 시뮬레이션의 팔, 상자, 블록의 윤곽을 그린다. 확인하는 쪽의 사진, 곧 값을 찾는 데 쓰지 않은 사진만 쓴다.

실행: python draw_the_arm_on_the_pictures.py --pictures <사진의 폴더> --scene <scene_of_the_pictures.json>
      --picture <그림 파일.png>
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
from arm_in_the_pictures import ArmInThePictures
from brick_on_the_desk import BLOCK, BOX, outline_of
from colors_in_a_picture import BRIGHTEST_OF_THE_BOX, LEAST_SHARE_OF_PURPLE, LEAST_SHARE_OF_RED
from explained_video import REGULAR_FONTS, first_font_on_this_pc
from find_the_camera_and_the_zeros import (
    NAME_OF_THE_CAMERA_FROM_ABOVE,
    halves_by_episode,
    read_the_pictures,
    records_to_look_at,
    results_of,
)
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scene_in_the_pictures import (
    FIRST_STEP,
    PictureOfTheDesk,
    SceneInThePictures,
    SearchOfTheScene,
    load_the_scene,
)

NUMBER_OF_THE_MOMENTS = 3
COLOR_OF_THE_BACKGROUND = (1.0, 1.0, 1.0)
COLOR_OF_THE_ARM = (0.80, 0.77, 0.92)
COLOR_OF_THE_BOX = (0.82, 0.87, 0.82)
COLOR_OF_THE_BLOCK = (0.96, 0.74, 0.70)
COLOR_BEFORE = "#c62828"
COLOR_AFTER = "#1b7f3b"
WIDTH_OF_A_LINE = 1.4
INCHES_OF_ONE_PANEL = (4.0, 3.0)
POINTS_OF_THE_SMALL_TEXT = 9
DOTS_PER_INCH = 160


def use_a_korean_font() -> None:
    file_of_the_font = first_font_on_this_pc(REGULAR_FONTS, POINTS_OF_THE_SMALL_TEXT).path
    font_manager.fontManager.addfont(file_of_the_font)
    pyplot.rcParams["font.family"] = font_manager.FontProperties(fname=file_of_the_font).get_name()
    pyplot.rcParams["axes.unicode_minus"] = False


def painted(picture: PictureOfTheDesk) -> numpy.ndarray:
    """사진에서 세 가지 물건이 차지한 자리만 옅은 색으로 칠한 그림."""
    height, width = picture.purple.shape
    colors = numpy.tile(numpy.array(COLOR_OF_THE_BACKGROUND), (height, width, 1))
    colors[picture.dark >= -BRIGHTEST_OF_THE_BOX] = COLOR_OF_THE_BOX
    colors[picture.red >= LEAST_SHARE_OF_RED] = COLOR_OF_THE_BLOCK
    colors[picture.purple >= LEAST_SHARE_OF_PURPLE] = COLOR_OF_THE_ARM
    return colors


def draw_the_outlines(
    panel: Axes, search: SearchOfTheScene, scene: SceneInThePictures, picture: PictureOfTheDesk, color: str
) -> None:
    parts = search.arm.parts_seen_by(scene.camera, scene.angles_in(picture, search.records))
    is_drawn = search.arm.plastic_in(parts).astype(numpy.float64)
    panel.contour(is_drawn, levels=[0.5], colors=color, linewidths=WIDTH_OF_A_LINE)
    draw_a_brick(panel, outline_of(BOX, scene.place_of_the_box, scene.camera).pixels, color)
    place = scene.places_of_the_blocks.get(picture.number_of_the_episode)
    if picture.step == FIRST_STEP and place is not None:
        draw_a_brick(panel, outline_of(BLOCK, place, scene.camera).pixels, color)


def draw_a_brick(panel: Axes, pixels: numpy.ndarray, color: str) -> None:
    closed = numpy.vstack([pixels, pixels[:1]])
    panel.plot(closed[:, 0], closed[:, 1], color=color, linewidth=WIDTH_OF_A_LINE)


def moments_to_draw(pictures: list[PictureOfTheDesk]) -> list[PictureOfTheDesk]:
    """팔이 움직이는 사진 가운데 팔이 가장 많이 보이는 것들. 에피소드마다 하나씩만 고른다."""
    largest: dict[int, PictureOfTheDesk] = {}
    for picture in pictures:
        if picture.step == FIRST_STEP:
            continue
        seen_before = largest.get(picture.number_of_the_episode)
        if seen_before is None or area_of_the_arm(picture) > area_of_the_arm(seen_before):
            largest[picture.number_of_the_episode] = picture
    return sorted(largest.values(), key=area_of_the_arm, reverse=True)[:NUMBER_OF_THE_MOMENTS]


def area_of_the_arm(picture: PictureOfTheDesk) -> int:
    return int((picture.purple >= LEAST_SHARE_OF_PURPLE).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="시뮬레이션의 팔을 실제 사진의 팔에 겹쳐 그린다.")
    parser.add_argument("--pictures", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--picture", type=Path, required=True, help="쓸 그림 파일(.png)")
    arguments = parser.parse_args()

    records = records_to_look_at()
    numbers = {record.number_of_the_episode for record in records}
    pictures = read_the_pictures(arguments.pictures, NAME_OF_THE_CAMERA_FROM_ABOVE, numbers)
    _, to_check = halves_by_episode(pictures)
    search = SearchOfTheScene(ArmInThePictures(), records)
    scene = load_the_scene(arguments.scene)
    before = replace(scene, zeros=(0.0,) * len(scene.zeros))

    use_a_korean_font()
    moments = moments_to_draw(to_check)
    width, height = INCHES_OF_ONE_PANEL
    figure, panels = pyplot.subplots(
        len(moments), 2, figsize=(width * 2, height * len(moments)), squeeze=False, layout="constrained"
    )
    for row, picture in zip(panels, moments, strict=True):
        for panel, one, color in zip(row, (before, scene), (COLOR_BEFORE, COLOR_AFTER), strict=True):
            panel.imshow(painted(picture))
            draw_the_outlines(panel, search, one, picture, color)
            misfit = results_of(search, one, [picture])[0].misfit_of_the_arm
            panel.set_xlabel(f"팔의 윤곽의 어긋남 {misfit:.1f}픽셀", fontsize=POINTS_OF_THE_SMALL_TEXT)
            panel.set_xticks([])
            panel.set_yticks([])
    panels[0][0].set_title("영점을 더하기 전")
    panels[0][1].set_title("사진에서 찾은 영점을 더한 뒤")
    handles = [
        Patch(color=COLOR_OF_THE_ARM, label="사진의 팔"),
        Patch(color=COLOR_OF_THE_BOX, label="사진의 어두운 곳(상자, 모터, 전선)"),
        Line2D([], [], color=COLOR_BEFORE, label="시뮬레이션의 윤곽(전)"),
        Line2D([], [], color=COLOR_AFTER, label="시뮬레이션의 윤곽(뒤)"),
    ]
    figure.legend(
        handles=handles, loc="outside lower center", ncols=2, fontsize=POINTS_OF_THE_SMALL_TEXT, frameon=False
    )
    figure.savefig(arguments.picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.picture}")


if __name__ == "__main__":
    main()
