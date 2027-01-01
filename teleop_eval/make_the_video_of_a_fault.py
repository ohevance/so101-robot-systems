"""고장 하나를 낸 기록을 다시 그려, 팔이 서고 되살아나 일을 마치는 영상을 만든다. 일곱 가지 고장마다 하나씩 만든다.

왼쪽은 책상의 장면, 오른쪽은 감독이 본 부분마다의 상태, 아래는 많이 움직이던 관절 하나의 그래프다. 고장 난 순간은 다섯
배 느리게 보이고 그래프도 크게 본다. 초록은 정상, 빨강은 문제, 파랑은 하는 중이다. 숫자는 모두 기록과 표에서 읽는다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_a_fault.py
          --part <take_a_part_out.py가 만든 파일> --faults <faults.csv> --number 13 --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy
from charts_in_a_video import Box, ChartOverTime, LineOfAChart, MomentOnAChart
from draw_the_recovery import NAMES_OF_THE_FAULTS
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
    lines_that_fit,
    regular_font,
)
from faults_on_the_running_arm import (
    LONGEST_TIME_TO_STOP_THE_ARM_MS,
    LONGEST_TIME_TO_STOP_THE_COMMAND_MS,
    SPEED_OF_AN_ARM_THAT_STANDS_STILL,
)
from numpy.typing import NDArray
from part_of_a_recording import (
    BETWEEN_THE_TROUBLES,
    READY,
    RECOVERING,
    RUNNING,
    PartOfARecording,
    load_the_part,
)
from PIL import Image, ImageDraw
from scene_in_a_video import SceneInAVideo

WIDTH_OF_THE_SCENE = 700
HEIGHT_OF_THE_SCENE = 400
TOP_OF_THE_SCENE = 88
LEFT_OF_THE_WORDS = 716
RIGHT_OF_THE_WORDS = 1266
LEFT_OF_THE_MARKS = 966
BOX_OF_THE_CHART = Box(14, 524, 1266, 640)
TOP_OF_THE_BAND = 648
BOTTOM_OF_THE_BAND = 672
MILLISECONDS_IN_A_SECOND = 1000.0
NAMES_OF_THE_JOINTS = ("어깨 돌리기", "어깨 들기", "팔꿈치", "손목 굽히기", "손목 돌리기", "집게")
JOINTS_THAT_MOVE_THE_HAND = 5

# 고장 난 순간의 앞뒤. 이 동안은 느리게 보이고 그래프도 이 동안만 크게 본다.
SECONDS_SLOW_BEFORE = 0.25
SECONDS_SLOW_AFTER = 0.65
SPEED_WHEN_SLOW = 0.2
SECONDS_TO_HOLD_THE_NUMBERS = 2.5
SECONDS_TO_HOLD_THE_END = 1.0

WHAT_IS_DONE = {
    "policy_dies": "정책을 셈하는 프로그램을 갑자기 죽입니다.",
    "policy_freezes": "정책을 셈하는 프로그램을 굳힙니다. 살아 있지만 아무 일도 하지 않습니다.",
    "top_camera_stops": "위쪽 카메라의 그림을 1초 동안 끊습니다.",
    "wrist_camera_stops": "손목 카메라의 그림을 1초 동안 끊습니다.",
    "motor_falls_silent": "모터 한 대가 1초 동안 답하지 않게 합니다.",
    "cable_is_pulled": "팔과 PC를 잇는 케이블을 2초 동안 뽑습니다.",
    "motor_gets_hot": "어깨 모터의 온도가 2초 동안 66도로 읽히게 합니다. 60도를 넘으면 멈춰야 합니다.",
}
HOW_IT_HEALS = {
    "policy_dies": "감시자가 프로그램을 다시 켜고, 감독이 정책의 파일을 다시 읽게 합니다.",
    "policy_freezes": "2초 동안 소식이 없으면 감시자가 죽이고 다시 켭니다. 그 뒤는 감독이 합니다.",
    "top_camera_stops": "그림이 다시 오고 0.5초 이어지면 준비된 것으로 봅니다.",
    "wrist_camera_stops": "그림이 다시 오고 0.5초 이어지면 준비된 것으로 봅니다.",
    "motor_falls_silent": "감독이 포트를 다시 열고, 모터에 힘을 주고, 제어기를 켭니다.",
    "cable_is_pulled": "케이블이 꽂히면 감독이 포트를 다시 열고, 모터에 힘을 주고, 제어기를 켭니다.",
    "motor_gets_hot": "55도 아래로 식고 0.5초 이어지면 준비된 것으로 봅니다.",
}


@dataclass(frozen=True)
class PartOfTheSystem:
    """오른쪽 표의 한 줄. 감독이 적은 탈에 words 가운데 하나가 들어 있으면 이 부분의 탈이다."""

    name: str
    words: tuple[str, ...]
    faults: tuple[str, ...]


PARTS = (
    PartOfTheSystem("정책(추론 노드)", ("정책", "추론 노드"), ("policy_dies", "policy_freezes")),
    PartOfTheSystem("위쪽 카메라", ("위쪽 카메라",), ("top_camera_stops",)),
    PartOfTheSystem("손목 카메라", ("손목 카메라",), ("wrist_camera_stops",)),
    PartOfTheSystem(
        "모터 버스와 제어기", ("팔의 보고", "모터 버스", "제어", "드라이버"), ("motor_falls_silent", "cable_is_pulled")
    ),
    PartOfTheSystem("모터의 온도", ("의 모터",), ("motor_gets_hot",)),
)


@dataclass(frozen=True)
class FaultOnTheArm:
    """영상 하나에 드는 것: 도막, 표의 한 줄, 거기서 읽은 순간들."""

    part: PartOfARecording
    row: Mapping[str, str]

    def name(self) -> str:
        return NAMES_OF_THE_FAULTS[self.row["fault"]]

    def second(self) -> float:
        return float(self.part.second_of_the_fault)

    def second_after(self, column: str) -> float:
        return self.second() + float(self.row[column]) / MILLISECONDS_IN_A_SECOND

    def second_when_ready(self) -> float:
        return self.second() + float(self.row["time_to_be_ready_s"])

    def joint_that_stood_last(self) -> int:
        """고장 난 뒤에 가장 늦게 선 관절. 집게는 빼고 고른다. '팔이 선 때'를 정한 것이 이 관절이다."""
        seconds = self.part.seconds_of_the_scenes
        near = (seconds > self.second() - SECONDS_SLOW_BEFORE) & (seconds < self.second() + SECONDS_SLOW_AFTER)
        angles = self.part.positions[near, :JOINTS_THAT_MOVE_THE_HAND]
        speeds = numpy.abs(numpy.diff(angles, axis=0)) / numpy.diff(seconds[near])[:, None]
        is_moving = speeds > SPEED_OF_AN_ARM_THAT_STANDS_STILL
        last_moves = [int(numpy.flatnonzero(moves)[-1]) for moves in is_moving.T if moves.any()]
        candidates = numpy.flatnonzero(is_moving[max(last_moves)])
        return int(candidates[numpy.argmax(numpy.ptp(angles[:, candidates], axis=0))])


@dataclass(frozen=True)
class SpeedOfAStretch:
    first_second: float
    last_second: float
    speed: float
    words: str


class DrawerOfAFault:
    def __init__(self, fault: FaultOnTheArm) -> None:
        self._fault = fault
        self._scene = SceneInAVideo(WIDTH_OF_THE_SCENE, HEIGHT_OF_THE_SCENE)
        self._joint = fault.joint_that_stood_last()
        self._whole_chart = self._chart_between(0.0, fault.part.last_second(), self._moments_of_the_whole())
        self._close_chart = self._chart_between(
            fault.second() - SECONDS_SLOW_BEFORE, fault.second() + SECONDS_SLOW_AFTER, self._moments_of_the_stop()
        )

    def frame_at(self, second: float, words_of_the_speed: str, *, is_close: bool) -> NDArray[numpy.uint8]:
        picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        pen = ImageDraw.Draw(picture)
        pen.text((14, 8), f"고장 내 보기: {self._fault.name()}", fill=WHITE, font=bold_font(28))
        words = "볼 곳: 고장이 나면 왼쪽의 팔이 그 자리에 서는가"
        words += f" | {self._words_of_the_time(second)} | {words_of_the_speed}"
        pen.text((14, 50), words, fill=YELLOW, font=regular_font(21))
        scene = self._scene.picture_of(self._fault.part.positions_at(second))
        picture.paste(Image.fromarray(scene), (0, TOP_OF_THE_SCENE))
        self._draw_the_system(pen, second)
        self._draw_the_parts(pen, second)
        self._write_how_it_heals(pen, second)
        chart = self._whole_chart
        if is_close:
            chart = self._close_chart
        chart.draw_on(picture, second)
        self._draw_the_band(pen, second)
        return numpy.asarray(picture)

    def _chart_between(self, first: float, last: float, moments: list[MomentOnAChart]) -> ChartOverTime:
        part = self._fault.part
        name = NAMES_OF_THE_JOINTS[self._joint]
        lines = (
            LineOfAChart(
                part.seconds_of_the_reports,
                numpy.degrees(part.commands[:, self._joint]),
                (90, 150, 240),
                f"{name}: 모터에 보낸 목표",
            ),
            LineOfAChart(
                part.seconds_of_the_scenes,
                numpy.degrees(part.positions[:, self._joint]),
                WHITE,
                f"{name}: 팔이 실제로 있는 각도",
            ),
        )
        return ChartOverTime(BOX_OF_THE_CHART, first, last, lines, moments, unit="도")

    def _moments_of_the_whole(self) -> list[MomentOnAChart]:
        return [
            MomentOnAChart(self._fault.second(), LIGHT_RED, "고장"),
            MomentOnAChart(self._fault.second_when_ready(), LIGHT_GREEN, "다시 준비됨"),
        ]

    def _moments_of_the_stop(self) -> list[MomentOnAChart]:
        row = self._fault.row
        return [
            MomentOnAChart(self._fault.second(), LIGHT_RED, "고장"),
            MomentOnAChart(
                self._fault.second_after("time_to_stop_the_arm_ms"),
                LIGHT_GREEN,
                f"팔이 섬 {float(row['time_to_stop_the_arm_ms']):.0f}ms",
            ),
        ]

    def _words_of_the_time(self, second: float) -> str:
        since = second - self._fault.second()
        if since < 0.0:
            return f"고장까지 {-since:.1f}초"
        return f"고장 난 지 {since:.2f}초"

    def _state_now(self, second: float) -> int:
        return int(self._fault.part.states[self._fault.part.state_at(second)])

    def _draw_the_system(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        words, color = self._words_and_color_of_the_system(second)
        box = (LEFT_OF_THE_WORDS, 88, RIGHT_OF_THE_WORDS, 142)
        draw_a_filled_label(pen, box, words, color, bold_font(25))

    def _words_and_color_of_the_system(self, second: float) -> tuple[str, tuple[int, int, int]]:
        in_the_box_at = self._fault.part.second_when_the_block_stayed_in_the_box()
        state = self._state_now(second)
        if in_the_box_at is not None and second >= in_the_box_at:
            return "정상: 블록을 상자에 넣음", GREEN
        if self._is_not_noticed_yet(second):
            return "문제: 고장 남. 감독은 아직 모름", RED
        if state == RECOVERING:
            return "문제: 고장. 팔은 서 있고 되살리는 중", RED
        if state == RUNNING:
            return "하는 중: 정책이 팔을 움직임", BLUE
        if second < self._fault.second():
            return "정상: 준비됨", GREEN
        return "정상: 다시 준비됨. 처음부터 다시 함", GREEN

    def _is_not_noticed_yet(self, second: float) -> bool:
        return self._fault.second() <= second < self._fault.second_after("time_to_notice_ms")

    def _draw_the_parts(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        pen.text((LEFT_OF_THE_WORDS, 156), "부분마다의 상태(감독이 본 것)", fill=LIGHT_GRAY, font=bold_font(20))
        troubles = str(self._fault.part.troubles[self._fault.part.state_at(second)]).split(BETWEEN_THE_TROUBLES)
        for number, part in enumerate(PARTS):
            top = 188 + 38 * number
            pen.text((LEFT_OF_THE_WORDS + 6, top + 4), part.name, fill=WHITE, font=regular_font(21))
            words, color = self._words_and_color_of(part, troubles, second)
            box = (LEFT_OF_THE_MARKS, top, RIGHT_OF_THE_WORDS, top + 33)
            draw_a_filled_label(pen, box, words, color, bold_font(18))

    def _words_and_color_of(
        self, part: PartOfTheSystem, troubles: list[str], second: float
    ) -> tuple[str, tuple[int, int, int]]:
        if self._is_not_noticed_yet(second) and self._fault.row["fault"] in part.faults:
            return "고장(감독은 아직 모름)", RED
        for trouble in troubles:
            if any(word in trouble for word in part.words):
                return trouble, RED
        return "정상", GREEN

    def _write_how_it_heals(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        if second < self._fault.second():
            heading, words = "이제 곧 하는 일", WHAT_IS_DONE[self._fault.row["fault"]]
        elif second < self._fault.second_when_ready():
            heading, words = "되살리는 법", HOW_IT_HEALS[self._fault.row["fault"]]
        else:
            seconds = float(self._fault.row["time_to_be_ready_s"])
            heading, words = "되살아남", f"고장 난 지 {seconds:.1f}초 만에 사람 없이 다시 준비됐습니다."
        pen.text((LEFT_OF_THE_WORDS, 392), heading, fill=LIGHT_GRAY, font=bold_font(20))
        width = RIGHT_OF_THE_WORDS - LEFT_OF_THE_WORDS
        for number, line in enumerate(lines_that_fit(words, regular_font(21), width)[:3]):
            pen.text((LEFT_OF_THE_WORDS, 420 + 28 * number), line, fill=WHITE, font=regular_font(21))

    def _draw_the_band(self, pen: ImageDraw.ImageDraw, second: float) -> None:
        """처음부터 끝까지의 상태를 색으로 이은 띠. 흰 줄이 지금이다."""
        last = self._fault.part.last_second()
        left, width = BOX_OF_THE_CHART.left, BOX_OF_THE_CHART.width()
        colors = {READY: GREEN, RUNNING: BLUE, RECOVERING: RED}
        seconds = self._fault.part.seconds_of_the_states
        for place, state in enumerate(self._fault.part.states):
            start = left + round(min(seconds[place] / last, 1.0) * width)
            pen.rectangle((start, TOP_OF_THE_BAND, left + width, BOTTOM_OF_THE_BAND), fill=colors[int(state)])
        now = left + round(second / last * width)
        pen.line((now, TOP_OF_THE_BAND - 4, now, BOTTOM_OF_THE_BAND + 6), fill=WHITE, width=5)
        words = "초록: 정상(준비됨)   파랑: 정책이 움직이는 중   빨강: 고장. 팔은 서 있고 저절로 되살아나는 중"
        pen.text((14, BOTTOM_OF_THE_BAND + 10), words, fill=LIGHT_GRAY, font=regular_font(20))


def stretches_of(fault: FaultOnTheArm) -> list[SpeedOfAStretch]:
    slow_from = fault.second() - SECONDS_SLOW_BEFORE
    slow_until = fault.second() + SECONDS_SLOW_AFTER
    return [
        SpeedOfAStretch(0.0, slow_from, 1.0, "제 빠르기"),
        SpeedOfAStretch(slow_from, slow_until, SPEED_WHEN_SLOW, "다섯 배 느리게"),
        SpeedOfAStretch(slow_until, fault.part.last_second(), 1.0, "제 빠르기"),
    ]


def moments_of(stretch: SpeedOfAStretch) -> Iterator[float]:
    number_of_frames = round((stretch.last_second - stretch.first_second) / stretch.speed * FRAMES_PER_SECOND)
    for index in range(number_of_frames):
        yield stretch.first_second + index * stretch.speed / FRAMES_PER_SECOND


def rows_of_the_first_card(fault: FaultOnTheArm) -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇", LESS_DARK, f"정책이 블록을 집는 도중에 고장을 일부러 냅니다. {WHAT_IS_DONE[fault.row['fault']]}"
        ),
        RowOfACard("정상이면", GREEN, "팔이 그 자리에 서고, 사람 없이 다시 준비되고, 블록을 다시 집어 상자에 넣음"),
        RowOfACard("문제이면", RED, "고장 뒤에도 팔이 움직이거나, 되살아나지 못함"),
        RowOfACard("볼 곳", BLUE, "고장 난 순간(다섯 배 느리게)의 왼쪽 팔과, 아래 그래프의 흰 줄이 평평해지는 때"),
    ]


def rows_of_the_last_card(fault: FaultOnTheArm) -> list[RowOfACard]:
    row = fault.row
    command_ms, arm_ms = float(row["time_to_stop_the_command_ms"]), float(row["time_to_stop_the_arm_ms"])
    return [
        RowOfACard(
            "멈춤",
            GREEN,
            f"모터에 보내는 목표는 {command_ms:.0f}ms 만에(기준 {LONGEST_TIME_TO_STOP_THE_COMMAND_MS:.0f}ms), 팔은"
            f" {arm_ms:.0f}ms 만에(기준 {LONGEST_TIME_TO_STOP_THE_ARM_MS:.0f}ms) 섰습니다. 손끝은"
            f" {float(row['distance_the_hand_went_mm']):.1f}mm 더 갔습니다.",
        ),
        RowOfACard("알아챔", BLUE, f"{float(row['time_to_notice_ms']):.0f}ms 만에. 감독이 적은 까닭: {row['why']}."),
        RowOfACard(
            "되살아남", GREEN, f"{float(row['time_to_be_ready_s']):.1f}초 만에. 사람은 아무것도 하지 않았습니다."
        ),
        RowOfACard("한계", LESS_DARK, "시뮬레이션의 팔입니다. 실제 팔에서는 아직 돌리지 않았습니다."),
    ]


def row_of(table: Path, number: int) -> dict[str, str]:
    with table.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["number"]) == number:
                return row
    raise ValueError(f"{table}에 {number}번째 고장이 없습니다")


def main() -> None:
    parser = argparse.ArgumentParser(description="고장 하나의 영상을 만든다")
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--faults", type=Path, required=True)
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    fault = FaultOnTheArm(load_the_part(arguments.part), row_of(arguments.faults, arguments.number))
    drawer = DrawerOfAFault(fault)
    video = ExplainedVideo(arguments.output)
    video.add(card(f"고장 내 보기: {fault.name()}", rows_of_the_first_card(fault)), seconds=SECONDS_OF_THE_FIRST_CARD)
    for stretch in stretches_of(fault):
        is_close = stretch.speed == SPEED_WHEN_SLOW
        for second in moments_of(stretch):
            last_frame = drawer.frame_at(second, stretch.words, is_close=is_close)
            video.add(last_frame)
        if is_close:
            video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_NUMBERS)
    video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    video.add(card(f"결과: {fault.name()}", rows_of_the_last_card(fault)), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
