"""카메라의 그림과 관절의 각도를 짝지을 때, 지연을 모르는 짝과 지연을 뺀 짝을 나란히 보이는 영상을 만든다.

두 쪽의 그림은 같다(위쪽 카메라, 96x96). 다른 것은 그 위에 그린 테두리다. 짝지은 각도의 팔을 같은 카메라로 다시 그려
테두리만 얹었다. 짝이 맞으면 테두리가 그림 속의 팔에 겹치고, 틀리면 테두리가 앞서 간다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_delays.py
          --part <그림까지 꺼낸 도막> --true-delay-ms 70.5 --found-delay-ms 70.8 --output <영상 파일>
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from charts_in_a_video import Box, ChartOverTime, LineOfAChart
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    YELLOW,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from numpy.typing import NDArray
from part_of_a_recording import PartOfARecording, load_the_part, place_at
from PIL import Image, ImageDraw
from so101_table_environment import build_the_model_of_the_environment
from so101_table_scene import NAME_OF_THE_TOP_CAMERA, NAMES_OF_THE_ARM_JOINTS

HEADING = "카메라의 지연: 그림과 관절 각도의 짝이 맞는가"
MILLISECONDS_IN_A_SECOND = 1000.0
SIZE_OF_A_VIEW = 432
TOP_OF_THE_VIEWS = 92
LEFTS_OF_THE_VIEWS = (150, 698)
BOX_OF_THE_CHART = Box(14, 606, 1266, 700)
TIMES_SLOWER = 3
SECONDS_TO_HOLD_THE_END = 1.0
THICKNESS_OF_AN_OUTLINE = 3
NAMES_THAT_ARE_NOT_THE_ARM = ("desk", "block", "box_")
RED_LINE = (235, 60, 50)
GREEN_LINE = (30, 170, 80)
# 팔의 각도가 이만큼 틀린 짝을 문제로 본다. 손끝(팔 길이 30cm)으로 5mm쯤이다.
LARGEST_ERROR_THAT_IS_FINE_DEGREES = 1.0


@dataclass(frozen=True)
class PairOfAPicture:
    """그림 한 장에 짝지은 각도."""

    angles: NDArray[numpy.float64]
    error_degrees: float


class PairsOfThePictures:
    """그림마다, 지연을 얼마로 보느냐에 따라 짝지어지는 각도와 그 오차."""

    def __init__(self, part: PartOfARecording, true_delay_ms: float) -> None:
        self._part = part
        self._true_delay = true_delay_ms / MILLISECONDS_IN_A_SECOND

    def pair_of(self, picture: int, delay_ms: float) -> PairOfAPicture:
        stamp = float(self._part.seconds_of_the_top_pictures[picture])
        angles = self._angles_at(stamp - delay_ms / MILLISECONDS_IN_A_SECOND)
        truth = self._angles_at(stamp - self._true_delay)
        return PairOfAPicture(angles, float(numpy.degrees(numpy.max(numpy.abs(angles - truth)))))

    def _angles_at(self, second: float) -> NDArray[numpy.float64]:
        seconds = self._part.seconds_of_the_reports
        return numpy.array([numpy.interp(second, seconds, column) for column in self._part.angles.T])


class OutlineOfTheArm:
    """그 각도의 팔을 위쪽 카메라로 보았을 때의 테두리."""

    def __init__(self) -> None:
        self._model = build_the_model_of_the_environment()
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model, height=SIZE_OF_A_VIEW, width=SIZE_OF_A_VIEW)
        self._renderer.enable_segmentation_rendering()
        self._geoms_of_the_arm = []
        for geom in range(self._model.ngeom):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom)
            if name is None or not name.startswith(NAMES_THAT_ARE_NOT_THE_ARM):
                self._geoms_of_the_arm.append(geom)

    def drawn_on(self, picture: Image.Image, angles: NDArray[numpy.float64], color: tuple[int, int, int]) -> None:
        self._data.qpos[: len(NAMES_OF_THE_ARM_JOINTS)] = angles
        mujoco.mj_forward(self._model, self._data)
        self._renderer.update_scene(self._data, camera=NAME_OF_THE_TOP_CAMERA)
        kinds = self._renderer.render()
        is_arm = numpy.isin(kinds[:, :, 0], self._geoms_of_the_arm) & (kinds[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        pixels = numpy.asarray(picture).copy()
        pixels[edge_of(is_arm)] = color
        picture.paste(Image.fromarray(pixels))


def edge_of(mask: NDArray[numpy.bool_]) -> NDArray[numpy.bool_]:
    """안쪽을 뺀 가장자리. 위아래와 좌우로 조금씩 민 것이 모두 안이면 안쪽이다."""
    inside = mask.copy()
    for steps in range(1, THICKNESS_OF_AN_OUTLINE + 1):
        for axis in (0, 1):
            inside &= numpy.roll(mask, steps, axis=axis) & numpy.roll(mask, -steps, axis=axis)
    return mask & ~inside


class DrawerOfTheDelays:
    def __init__(self, part: PartOfARecording, true_delay_ms: float, found_delay_ms: float) -> None:
        self._part = part
        self._outline = OutlineOfTheArm()
        pairs = PairsOfThePictures(part, true_delay_ms)
        numbers = range(len(part.seconds_of_the_top_pictures))
        self.pairs_before = [pairs.pair_of(number, 0.0) for number in numbers]
        self.pairs_after = [pairs.pair_of(number, found_delay_ms) for number in numbers]
        seconds = part.seconds_of_the_top_pictures
        lines = (
            LineOfAChart(seconds, errors_of(self.pairs_before), RED_LINE, "지연을 모를 때 틀린 각도"),
            LineOfAChart(seconds, errors_of(self.pairs_after), GREEN_LINE, "찾은 지연을 뺐을 때 틀린 각도"),
        )
        highest = float(numpy.ceil(max(errors_of(self.pairs_before))))
        self._chart = ChartOverTime(
            BOX_OF_THE_CHART, 0.0, part.last_second(), lines, [], "도", range_to_show=(0.0, highest)
        )

    def frame_at(self, second: float) -> NDArray[numpy.uint8]:
        picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        pen = ImageDraw.Draw(picture)
        pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(28))
        words = f"볼 곳: 테두리가 그림 속의 노란 팔에 겹치는가 | {second:.1f}초 | {TIMES_SLOWER}배 느리게"
        pen.text((14, 50), words, fill=YELLOW, font=regular_font(21))
        number = place_at(self._part.seconds_of_the_top_pictures, second)
        self._draw_a_view(picture, number, 0, "지연을 모를 때", self.pairs_before[number], RED_LINE)
        self._draw_a_view(picture, number, 1, "찾은 지연을 뺐을 때", self.pairs_after[number], GREEN_LINE)
        self._chart.draw_on(picture, second)
        return numpy.asarray(picture)

    def _draw_a_view(
        self,
        picture: Image.Image,
        number: int,
        side: int,
        words: str,
        pair: PairOfAPicture,
        color: tuple[int, int, int],
    ) -> None:
        size = (SIZE_OF_A_VIEW, SIZE_OF_A_VIEW)
        view = Image.fromarray(self._part.top_pictures[number]).resize(size, Image.Resampling.NEAREST)
        self._outline.drawn_on(view, pair.angles, color)
        left = LEFTS_OF_THE_VIEWS[side]
        picture.paste(view, (left, TOP_OF_THE_VIEWS))
        label, color_of_the_label = f"정상: {words}. {pair.error_degrees:.1f}도 틀림", GREEN
        if pair.error_degrees > LARGEST_ERROR_THAT_IS_FINE_DEGREES:
            label, color_of_the_label = f"문제: {words}. {pair.error_degrees:.1f}도 틀림", RED
        top = TOP_OF_THE_VIEWS + SIZE_OF_A_VIEW + 8
        box = (left, top, left + SIZE_OF_A_VIEW, top + 38)
        draw_a_filled_label(ImageDraw.Draw(picture), box, label, color_of_the_label, bold_font(21))


def errors_of(pairs: list[PairOfAPicture]) -> NDArray[numpy.float64]:
    return numpy.array([pair.error_degrees for pair in pairs])


def rows_of_the_first_card(true_delay_ms: float) -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇",
            LESS_DARK,
            f"카메라의 그림은 찍힌 뒤 {true_delay_ms:.0f}ms 늦게 도착합니다."
            " 도착한 때의 관절 각도와 짝지으면 틀린 짝이 됩니다.",
        ),
        RowOfACard("테두리", BLUE, "그 그림에 짝지은 각도의 팔입니다. 같은 카메라로 다시 그려 테두리만 얹었습니다."),
        RowOfACard("정상이면", GREEN, "테두리가 그림 속의 노란 팔에 겹침"),
        RowOfACard("문제이면", RED, "팔이 움직이는 동안 테두리가 팔보다 앞서 감"),
    ]


def rows_of_the_last_card(drawer: DrawerOfTheDelays, true_delay_ms: float, found_delay_ms: float) -> list[RowOfACard]:
    before, after = errors_of(drawer.pairs_before), errors_of(drawer.pairs_after)
    return [
        RowOfACard(
            "찾은 지연",
            GREEN,
            f"{found_delay_ms:.1f}ms. 실제로 늦춘 시간은 {true_delay_ms:.1f}ms입니다. 기록만 보고 찾았습니다.",
        ),
        RowOfACard(
            "가장 크게 틀린 짝", BLUE, f"지연을 모를 때 {before.max():.1f}도, 찾은 지연을 빼면 {after.max():.1f}도."
        ),
        RowOfACard("뜻", LESS_DARK, "시각을 맞추지 않은 기록으로 배우면, 정책은 틀린 짝을 배웁니다."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="카메라의 지연을 빼기 전과 뒤의 짝을 견주는 영상을 만든다")
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--true-delay-ms", type=float, required=True)
    parser.add_argument("--found-delay-ms", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    part = load_the_part(arguments.part)
    drawer = DrawerOfTheDelays(part, arguments.true_delay_ms, arguments.found_delay_ms)
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING, rows_of_the_first_card(arguments.true_delay_ms)), seconds=SECONDS_OF_THE_FIRST_CARD)
    frames_per_second_of_the_part = FRAMES_PER_SECOND * TIMES_SLOWER
    for index in range(round(part.last_second() * frames_per_second_of_the_part)):
        last_frame = drawer.frame_at(index / frames_per_second_of_the_part)
        video.add(last_frame)
    video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    last_rows = rows_of_the_last_card(drawer, arguments.true_delay_ms, arguments.found_delay_ms)
    video.add(card(f"결과. {HEADING}", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
