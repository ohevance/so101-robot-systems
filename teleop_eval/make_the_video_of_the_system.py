"""기록의 한 도막을 다시 그려, 팔이 움직이는 동안 시스템의 속에서 무슨 일이 일어나는지 보이는 영상을 만든다.

왼쪽은 책상의 장면, 오른쪽은 고른 그림(panels_of_the_system.py), 아래는 그동안의 그래프와 상태의 띠다.

  --panel states  상태 머신: 지금 어느 상태이고 어느 길로 바뀌었는가
  --panel nodes   노드와 메시지: 정책이 죽으면 어느 화살표가 끊기는가
  --panel eyes    정책이 보는 카메라 그림 두 장
  --panel tree    행동 트리: 지금 어느 잎이 일하고 앞의 잎은 되었는가

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_system.py
          --part <take_a_part_out.py가 만든 파일> --panel states --output <영상 파일>
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
from charts_in_a_video import Box, ChartOverTime, LineOfAChart, MomentOnAChart
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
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
    regular_font,
)
from numpy.typing import NDArray
from panels_of_the_system import (
    COLORS_OF_THE_STATES,
    NAMES_OF_THE_STATES,
    WIDTH_OF_A_PANEL,
    Panel,
    PanelOfTheEyes,
    PanelOfTheNodes,
    PanelOfTheStates,
    PanelOfTheTree,
    spans_of_the_leaves,
)
from part_of_a_recording import (
    RECOVERING,
    RUNNING,
    PartOfARecording,
    load_the_part,
    messages_in_the_last_second,
)
from PIL import Image, ImageDraw
from scene_in_a_video import SceneInAVideo

WIDTH_OF_THE_SCENE = 632
HEIGHT_OF_THE_SCENE = 400
TOP_OF_THE_SCENE = 88
BOX_OF_THE_CHART = Box(14, 546, 1266, 642)
TOP_OF_THE_BAND = 650
BOTTOM_OF_THE_BAND = 674
SECONDS_TO_HOLD_THE_END = 1.0
SECONDS_BETWEEN_TWO_COUNTS = 0.05
LIGHT_BLUE = (90, 150, 240)
LIGHT_YELLOW = (240, 205, 110)
ELBOW = 2
WRIST_ROLL = 4


@dataclass(frozen=True)
class KindOfVideo:
    """영상의 종류마다 다른 것: 제목, 볼 곳, 오른쪽의 그림, 아래의 그래프, 앞뒤의 설명."""

    heading: str
    where_to_look: str
    panel: Callable[[PartOfARecording], Panel]
    lines_of_the_chart: Callable[[PartOfARecording], list[LineOfAChart]]
    unit: str
    range_of_the_chart: tuple[float, float] | None
    rows_of_the_first_card: tuple[RowOfACard, ...]
    rows_of_the_last_card: Callable[[PartOfARecording], list[RowOfACard]]


def angles_of_a_joint(part: PartOfARecording, joint: int, name: str) -> list[LineOfAChart]:
    return [
        LineOfAChart(
            part.seconds_of_the_reports,
            numpy.degrees(part.commands[:, joint]),
            LIGHT_BLUE,
            f"{name}: 모터에 보낸 목표",
        ),
        LineOfAChart(
            part.seconds_of_the_scenes,
            numpy.degrees(part.positions[:, joint]),
            WHITE,
            f"{name}: 팔이 실제로 있는 각도",
        ),
    ]


def angles_of_the_elbow(part: PartOfARecording) -> list[LineOfAChart]:
    return angles_of_a_joint(part, ELBOW, "팔꿈치")


def counts_of_the_messages(part: PartOfARecording) -> list[LineOfAChart]:
    moments = numpy.arange(0.0, part.last_second(), SECONDS_BETWEEN_TWO_COUNTS)
    lines = []
    for name, seconds, color in (
        ("보고", part.seconds_of_the_reports, LIGHT_GRAY),
        ("그림", part.seconds_of_the_top_pictures, LIGHT_YELLOW),
        ("정책의 목표", part.seconds_of_the_targets_of_the_policy, LIGHT_BLUE),
    ):
        counts = numpy.array([messages_in_the_last_second(seconds, moment) for moment in moments], dtype=float)
        lines.append(LineOfAChart(moments, counts, color, f"{name}: 지난 1초에 온 수"))
    return lines


def last_card_of_the_states(part: PartOfARecording) -> list[RowOfACard]:
    way = [int(part.states[0])]
    for state in part.states[1:]:
        if int(state) != way[-1]:
            way.append(int(state))
    names = " → ".join(NAMES_OF_THE_STATES[state].split("\n")[1] for state in way)
    return [
        RowOfACard("지나온 길", BLUE, names),
        RowOfACard(
            "규칙", GREEN, "고장이 나으면 '정책이 움직임'이 아니라 '준비됨'으로 갑니다. 저절로 다시 움직이지 않습니다."
        ),
        RowOfACard("뜻", LESS_DARK, "상태는 한 번에 하나이고, 표에 적은 열세 가지 일에만 바뀝니다."),
    ]


def last_card_of_the_nodes(part: PartOfARecording) -> list[RowOfACard]:
    broken = part.seconds_when_it_became(RECOVERING)[0]
    counts = {
        "그림": messages_in_the_last_second(part.seconds_of_the_top_pictures, broken + 1.0),
        "보고": messages_in_the_last_second(part.seconds_of_the_reports, broken + 1.0),
        "정책의 목표": messages_in_the_last_second(part.seconds_of_the_targets_of_the_policy, broken + 1.0),
    }
    words = ", ".join(f"{name} {count}번" for name, count in counts.items())
    return [
        RowOfACard("죽은 동안", RED, f"고장을 알아챈 뒤 1초 동안 온 메시지: {words}."),
        RowOfACard("뜻", GREEN, "프로그램 하나가 죽어도 나머지는 그대로 돕니다. 팔은 제어기가 세워 둡니다."),
        RowOfACard("한계", LESS_DARK, "시뮬레이션의 팔과 카메라입니다. 실제 팔에서는 아직 돌리지 않았습니다."),
    ]


def last_card_of_the_eyes(part: PartOfARecording) -> list[RowOfACard]:
    woke = part.seconds_when_it_became(RUNNING)[0]
    in_the_box = part.second_when_the_block_stayed_in_the_box()
    result, color = "이번에는 넣지 못했습니다.", RED
    if in_the_box is not None:
        result, color = f"정책이 깨어나고 {in_the_box - woke:.1f}초 만에 상자에 넣었습니다.", GREEN
    return [
        RowOfACard("결과", color, result),
        RowOfACard("뜻", BLUE, "작은 그림 두 장만 보고 블록을 찾아 집습니다. 1초에 30번 새로 봅니다."),
        RowOfACard("한계", LESS_DARK, "시뮬레이션의 카메라입니다. 실제 카메라의 그림은 빛과 색이 다릅니다."),
    ]


def last_card_of_the_tree(part: PartOfARecording) -> list[RowOfACard]:
    in_the_box = part.second_when_the_block_stayed_in_the_box()
    attempts = max(span.attempt for span in spans_of_the_leaves(part))
    result, color = f"{attempts}번 해도 넣지 못했습니다.", RED
    if in_the_box is not None:
        result, color = f"{attempts}번째에 넣었습니다. 처음부터 {in_the_box:.1f}초입니다.", GREEN
    return [
        RowOfACard("결과", color, result),
        RowOfACard("뜻", BLUE, "나무에는 '고장이 나면'이라는 가지가 없습니다. 안 되면 준비하기부터 다시 할 뿐입니다."),
        RowOfACard("한계", LESS_DARK, "블록이 상자에 들어갔는지는 시뮬레이션이 알려 줍니다."),
    ]


KINDS = {
    "states": KindOfVideo(
        heading="상태 머신: 시스템이 다섯 상태를 지나는 모습",
        where_to_look="오른쪽에서 불이 켜진 칸(지금 상태)과 노란 화살표(방금 바뀐 길)",
        panel=PanelOfTheStates,
        lines_of_the_chart=angles_of_the_elbow,
        unit="도",
        range_of_the_chart=None,
        rows_of_the_first_card=(
            RowOfACard(
                "무엇", LESS_DARK, "켜기, 블록 넣기, 정책 죽이기, 사람이 멈추기, 풀기를 차례로 하며 상태를 봅니다."
            ),
            RowOfACard(
                "정상이면", GREEN, "파랑(정책이 움직임)일 때만 팔이 정책을 따라 움직임. 빨강과 주황에서는 서 있음"
            ),
            RowOfACard("문제이면", RED, "빨강(되살리는 중)이나 주황(사람을 기다림)인데 팔이 움직임"),
            RowOfACard("볼 곳", BLUE, "오른쪽의 불이 켜진 칸과, 그때 아래 그래프의 흰 줄이 평평한지"),
        ),
        rows_of_the_last_card=last_card_of_the_states,
    ),
    "nodes": KindOfVideo(
        heading="노드와 메시지: 정책이 죽으면 어디가 끊기는가",
        where_to_look="오른쪽의 화살표. 초록은 메시지가 오는 중, 빨강은 끊긴 것",
        panel=PanelOfTheNodes,
        lines_of_the_chart=counts_of_the_messages,
        unit="번",
        range_of_the_chart=(0.0, 120.0),
        rows_of_the_first_card=(
            RowOfACard(
                "무엇",
                LESS_DARK,
                "프로그램 넷이 메시지를 주고받으며 팔을 움직입니다. 도중에 정책의 프로그램을 죽입니다.",
            ),
            RowOfACard("정상이면", GREEN, "그림과 목표가 1초에 30번, 보고가 100번쯤 옴. 화살표가 모두 초록"),
            RowOfACard("문제이면", RED, "와야 하는 메시지가 끊겨 화살표가 빨강이 됨"),
            RowOfACard("볼 곳", BLUE, "정책이 죽을 때 '목표'만 끊기고 나머지는 그대로인지"),
        ),
        rows_of_the_last_card=last_card_of_the_nodes,
    ),
    "eyes": KindOfVideo(
        heading="정책이 보는 것: 카메라 그림 두 장",
        where_to_look="오른쪽의 두 그림. 정책은 이것과 관절의 각도만 받는다",
        panel=PanelOfTheEyes,
        lines_of_the_chart=angles_of_the_elbow,
        unit="도",
        range_of_the_chart=None,
        rows_of_the_first_card=(
            RowOfACard("무엇", LESS_DARK, "학습한 정책이 작은 카메라 그림 두 장만 보고 블록을 집어 상자에 넣습니다."),
            RowOfACard("정상이면", GREEN, "손목 카메라에 빨간 블록이 가운데로 들어오고, 집게가 물어 초록 상자로 옮김"),
            RowOfACard("문제이면", RED, "블록이 손목 카메라에서 벗어나거나, 손이 블록을 밀어 버림"),
            RowOfACard("볼 곳", BLUE, "왼쪽은 우리가 보는 장면, 오른쪽은 정책이 보는 그림"),
        ),
        rows_of_the_last_card=last_card_of_the_eyes,
    ),
    "tree": KindOfVideo(
        heading="행동 트리: 고장이 나면 준비부터 다시 하는 모습",
        where_to_look="오른쪽에서 파란 잎(지금 하는 일)과, 끝난 잎의 색",
        panel=PanelOfTheTree,
        lines_of_the_chart=angles_of_the_elbow,
        unit="도",
        range_of_the_chart=None,
        rows_of_the_first_card=(
            RowOfACard(
                "무엇", LESS_DARK, "블록 하나를 상자에 넣는 일의 차례를 나무로 적었습니다. 도중에 고장을 냅니다."
            ),
            RowOfACard("정상이면", GREEN, "잎이 왼쪽부터 차례로 초록이 되고, 빨강이 생기면 준비하기부터 다시 함"),
            RowOfACard("문제이면", RED, "빨강이 된 뒤에 아무 잎도 다시 파랗게 되지 않음"),
            RowOfACard("볼 곳", BLUE, "'정책이 집어 넣음'이 빨강이 된 뒤에 어느 잎이 파랗게 되는지"),
        ),
        rows_of_the_last_card=last_card_of_the_tree,
    ),
}


class DrawerOfTheSystem:
    def __init__(self, kind: KindOfVideo, part: PartOfARecording, words_of_the_speed: str) -> None:
        self._kind = kind
        self._words_of_the_speed = words_of_the_speed
        self._part = part
        self._panel = kind.panel(part)
        self._scene = SceneInAVideo(WIDTH_OF_THE_SCENE, HEIGHT_OF_THE_SCENE)
        moments = [MomentOnAChart(second, LIGHT_RED, "고장") for second in part.seconds_when_it_became(RECOVERING)]
        self._chart = ChartOverTime(
            BOX_OF_THE_CHART,
            0.0,
            part.last_second(),
            kind.lines_of_the_chart(part),
            moments,
            kind.unit,
            kind.range_of_the_chart,
        )

    def frame_at(self, second: float) -> NDArray[numpy.uint8]:
        picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        pen = ImageDraw.Draw(picture)
        pen.text((14, 8), self._kind.heading, fill=WHITE, font=bold_font(28))
        words = f"볼 곳: {self._kind.where_to_look} | {second:.1f}초 | {self._words_of_the_speed}"
        pen.text((14, 50), words, fill=YELLOW, font=regular_font(21))
        scene = self._scene.picture_of(self._part.positions_at(second))
        picture.paste(Image.fromarray(scene), (0, TOP_OF_THE_SCENE))
        picture.paste(self._panel.picture_at(second), (WIDTH_OF_THE_VIDEO - WIDTH_OF_A_PANEL, TOP_OF_THE_SCENE))
        self._chart.draw_on(picture, second)
        self._draw_the_band(pen, second)
        return numpy.asarray(picture)

    def _draw_the_band(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        """처음부터 끝까지의 상태를 색으로 이은 띠. 흰 줄이 지금이다."""
        last = self._part.last_second()
        left, width = BOX_OF_THE_CHART.left, BOX_OF_THE_CHART.width()
        for place, state in enumerate(self._part.states):
            start = left + round(min(self._part.seconds_of_the_states[place] / last, 1.0) * width)
            color = COLORS_OF_THE_STATES[int(state)]
            pen.rectangle((start, TOP_OF_THE_BAND, left + width, BOTTOM_OF_THE_BAND), fill=color)
        now = left + round(second / last * width)
        pen.line((now, TOP_OF_THE_BAND - 4, now, BOTTOM_OF_THE_BAND + 6), fill=WHITE, width=5)
        words = "띠의 색: 초록 준비됨, 파랑 정책이 움직임, 빨강 고장. 되살리는 중, 주황 사람을 기다림, 남색 켜는 중"
        pen.text((14, BOTTOM_OF_THE_BAND + 10), words, fill=LIGHT_GRAY, font=regular_font(20))


def main() -> None:
    parser = argparse.ArgumentParser(description="팔이 움직이는 동안 시스템의 속을 보이는 영상을 만든다")
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--panel", choices=sorted(KINDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--times-slower", type=int, default=1)
    arguments = parser.parse_args()
    kind = KINDS[arguments.panel]
    part = load_the_part(arguments.part)
    words_of_the_speed = "제 빠르기"
    if arguments.times_slower > 1:
        words_of_the_speed = f"{arguments.times_slower}배 느리게"
    drawer = DrawerOfTheSystem(kind, part, words_of_the_speed)
    frames_per_second_of_the_part = FRAMES_PER_SECOND * arguments.times_slower
    video = ExplainedVideo(arguments.output)
    video.add(card(kind.heading, list(kind.rows_of_the_first_card)), seconds=SECONDS_OF_THE_FIRST_CARD)
    for index in range(round(part.last_second() * frames_per_second_of_the_part)):
        last_frame = drawer.frame_at(index / frames_per_second_of_the_part)
        video.add(last_frame)
    video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    video.add(card(f"결과. {kind.heading}", kind.rows_of_the_last_card(part)), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
