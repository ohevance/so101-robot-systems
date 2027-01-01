"""기록에 남은 판단을 다시 해, 그때의 목표와 견주는 영상을 만든다.

왼쪽은 그때 정책이 본 그림 두 장, 오른쪽은 관절마다 그때 낸 목표와 다시 낸 목표, 아래는 둘의 차이다. 앞의 반은 같은
정책의 파일로, 뒤의 반은 다른 정책의 파일로 다시 한 것이다. 다르면 다르다고 알아채는지 보이려고 뒤의 반을 넣었다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_replay.py
          --part <그림까지 꺼낸 도막> --same <같은 정책으로 다시 한 표> --another <다른 정책으로 다시 한 표>
          --output <영상 파일>

  표는 replay_the_decisions.py --table이 만든다.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy
from charts_in_a_video import Box, ChartOverTime, LineOfAChart
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
    LIGHT_GREEN,
    LIGHT_RED,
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
from panels_of_the_system import PanelOfTheEyes
from part_of_a_recording import PartOfARecording, load_the_part
from PIL import Image, ImageDraw

HEADING = "재생 검증: 같은 것을 보여 주면 같은 목표를 내는가"
NAMES_OF_THE_JOINTS = ("어깨 돌리기", "어깨 들기", "팔꿈치", "손목 굽히기", "손목 돌리기", "집게")
NANOSECONDS_IN_A_SECOND = 1_000_000_000
TOP_OF_THE_PANEL = 88
LEFT_OF_THE_TABLE = 660
RIGHTS_OF_THE_COLUMNS = (960, 1130, 1262)
TOP_OF_THE_ROWS = 196
HEIGHT_OF_A_ROW = 42
BOX_OF_THE_CHART = Box(14, 560, 1266, 690)
TIMES_SLOWER = 2
SECONDS_TO_HOLD_THE_END = 1.0


@dataclass(frozen=True)
class DecisionsMadeAgain:
    """표 하나: 판단마다의 때와, 그때의 목표와 다시 낸 목표(rad)."""

    seconds: NDArray[numpy.float64]
    targets: NDArray[numpy.float64]
    targets_again: NDArray[numpy.float64]

    def last_before(self, second: float) -> int:
        return max(0, int(numpy.searchsorted(self.seconds, second, side="right")) - 1)

    def largest_differences(self) -> NDArray[numpy.float64]:
        return numpy.max(numpy.abs(self.targets_again - self.targets), axis=1)


@dataclass(frozen=True)
class HalfOfTheVideo:
    words: str
    decisions: DecisionsMadeAgain


def decisions_in(table: Path, part: PartOfARecording) -> DecisionsMadeAgain:
    seconds, targets, targets_again = [], [], []
    with table.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            second = (int(row["time_of_the_pictures_ns"]) - int(part.time_of_the_start_ns)) / NANOSECONDS_IN_A_SECOND
            if 0.0 <= second <= part.last_second():
                seconds.append(second)
                numbers = range(1, len(NAMES_OF_THE_JOINTS) + 1)
                targets.append([float(row[f"target_{number}_rad"]) for number in numbers])
                targets_again.append([float(row[f"target_again_{number}_rad"]) for number in numbers])
    return DecisionsMadeAgain(numpy.array(seconds), numpy.array(targets), numpy.array(targets_again))


class DrawerOfTheReplay:
    def __init__(self, part: PartOfARecording, half: HalfOfTheVideo, highest_difference: float) -> None:
        self._half = half
        self._eyes = PanelOfTheEyes(part)
        decisions = half.decisions
        self._first_second = float(decisions.seconds[0])
        differences = numpy.degrees(decisions.largest_differences())
        line = LineOfAChart(decisions.seconds, differences, WHITE, "가장 많이 다른 관절의 차이", width=4)
        self._chart = ChartOverTime(
            BOX_OF_THE_CHART,
            self._first_second,
            float(decisions.seconds[-1]),
            [line],
            [],
            unit="도",
            range_to_show=(-0.1, highest_difference),
        )

    def frame_at(self, second: float) -> NDArray[numpy.uint8]:
        picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        pen = ImageDraw.Draw(picture)
        pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(28))
        words = f"{self._half.words} | 볼 곳: 오른쪽의 차이가 모두 0인가 | {TIMES_SLOWER}배 느리게"
        pen.text((14, 50), words, fill=YELLOW, font=regular_font(21))
        picture.paste(self._eyes.picture_at(second), (0, TOP_OF_THE_PANEL))
        self._draw_the_numbers(pen, second)
        self._chart.draw_on(picture, second)
        return numpy.asarray(picture)

    def _draw_the_numbers(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        decisions = self._half.decisions
        number = decisions.last_before(second)
        done = decisions.largest_differences()[: number + 1]
        that_differ = int(numpy.sum(done > 0.0))
        words, color = f"정상: 다시 한 {number + 1}개가 모두 그때와 똑같음", GREEN
        if that_differ > 0:
            words, color = f"문제: 다시 한 {number + 1}개 가운데 {that_differ}개가 다름", RED
        draw_a_filled_label(pen, (LEFT_OF_THE_TABLE, 92, 1266, 142), words, color, bold_font(23))
        for right, title in zip(RIGHTS_OF_THE_COLUMNS, ("그때 낸 목표", "다시 낸 목표", "차이"), strict=True):
            pen.text((right, 160), title, fill=LIGHT_GRAY, font=bold_font(18), anchor="ra")
        for joint, name in enumerate(NAMES_OF_THE_JOINTS):
            top = TOP_OF_THE_ROWS + HEIGHT_OF_A_ROW * joint
            target = numpy.degrees(decisions.targets[number, joint])
            target_again = numpy.degrees(decisions.targets_again[number, joint])
            difference = target_again - target
            color_of_the_row = LIGHT_GREEN
            if difference != 0.0:
                color_of_the_row = LIGHT_RED
            pen.text((LEFT_OF_THE_TABLE, top), name, fill=WHITE, font=regular_font(20))
            values = (f"{target:.6f}", f"{target_again:.6f}", f"{difference:.6f}도")
            for right, value in zip(RIGHTS_OF_THE_COLUMNS, values, strict=True):
                pen.text((right, top), value, fill=color_of_the_row, font=regular_font(20), anchor="ra")


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇", LESS_DARK, "기록에서 그때 본 그림과 각도를 그대로 꺼내, 팔을 켜지 않고 정책이 다시 판단하게 합니다."
        ),
        RowOfACard("정상이면", GREEN, "그때 낸 목표와 다시 낸 목표가 끝자리까지 같음"),
        RowOfACard("문제이면", RED, "하나라도 다름. 코드나 정책의 파일이 바뀐 것임"),
        RowOfACard("차례", BLUE, "앞은 같은 정책의 파일, 뒤는 다른 정책의 파일. 뒤에서는 다르다고 알아채야 합니다."),
    ]


def rows_of_the_last_card(same: DecisionsMadeAgain, another: DecisionsMadeAgain) -> list[RowOfACard]:
    same_differences, other_differences = same.largest_differences(), another.largest_differences()
    return [
        RowOfACard(
            "같은 파일",
            GREEN,
            f"{len(same_differences)}개 가운데 {int(numpy.sum(same_differences == 0.0))}개가 똑같음."
            f" 가장 큰 차이 {numpy.degrees(same_differences.max()):.6f}도.",
        ),
        RowOfACard(
            "다른 파일",
            RED,
            f"{len(other_differences)}개 가운데 {int(numpy.sum(other_differences > 0.0))}개가 다름."
            f" 가장 큰 차이 {numpy.degrees(other_differences.max()):.1f}도.",
        ),
        RowOfACard("뜻", BLUE, "코드를 고친 뒤에도 같은 것을 보면 같은 목표를 내는지, 팔 없이 몇 초에 확인합니다."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="기록의 판단을 다시 해 견주는 영상을 만든다")
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--same", type=Path, required=True)
    parser.add_argument("--another", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    part = load_the_part(arguments.part)
    same, another = decisions_in(arguments.same, part), decisions_in(arguments.another, part)
    # 두 반의 세로 눈금을 같게 한다. 앞의 반에서 줄이 바닥에 붙어 있는 것이 '차이 없음'으로 보이게 하려는 것이다.
    highest_difference = float(numpy.degrees(another.largest_differences().max()))
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING, rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    for half in (
        HalfOfTheVideo("1/2 같은 정책의 파일로 다시 판단", same),
        HalfOfTheVideo("2/2 다른 정책의 파일로 다시 판단", another),
    ):
        drawer = DrawerOfTheReplay(part, half, highest_difference)
        first, last = float(half.decisions.seconds[0]), float(half.decisions.seconds[-1])
        frames_per_second_of_the_part = FRAMES_PER_SECOND * TIMES_SLOWER
        for index in range(round((last - first) * frames_per_second_of_the_part)):
            last_frame = drawer.frame_at(first + index / frames_per_second_of_the_part)
            video.add(last_frame)
        video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    video.add(card(f"결과. {HEADING}", rows_of_the_last_card(same, another)), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
