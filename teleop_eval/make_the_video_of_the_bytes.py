"""드라이버와 모터 여섯 대가 주고받은 바이트를 주기마다 펼쳐 보이는 영상을 만든다.

왼쪽은 팔, 오른쪽은 그 주기에 실제로 지나간 바이트, 아래는 모터 하나의 목표와 답한 각도다. 정상인 주기, 답 하나가 깨진
주기, 모터 하나가 조용해진 주기들, 다시 이어진 주기를 차례로 보인다. 어느 주기인지는 적어 둔 바이트에서 찾는다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_bytes.py
          --bytes <bytes.npz> --part <같은 때의 도막.npz> --output <영상 파일>

바이트와 기록은 ros2/record_the_bytes_of_the_motors.sh가 남긴다.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy
from bytes_of_the_motors import BytesThatPassed, CycleOfTheBus, Packet, checksum_of, cycles_in, load_the_bytes
from calibration_of_the_arm import CalibrationOfTheArm, load_the_calibration
from charts_in_a_video import Box, ChartOverTime, LineOfAChart, MomentOnAChart
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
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
from part_of_a_recording import PartOfARecording, load_the_part
from PIL import Image, ImageDraw
from scene_in_a_video import SceneInAVideo

HEADING = "모터 드라이버: 0.01초마다 모터 여섯 대와 주고받는 바이트"
CALIBRATION = Path(__file__).resolve().parent / "ros2/so101_description/config/follower_calibration.json"
NAMES_OF_THE_JOINTS = ("어깨 돌리기", "어깨 들기", "팔꿈치", "손목 굽히기", "손목 돌리기", "집게")
NANOSECONDS_IN_A_SECOND = 1_000_000_000
SIGN_BIT = 0x8000
BITS_OF_A_BYTE = 8
# 모터의 직렬 통신은 한 바이트에 10비트(시작, 8비트, 끝)를 쓴다. 빠르기는 1초에 100만 비트다.
MILLISECONDS_FOR_A_BYTE = 0.01
MILLISECONDS_OF_A_CYCLE = 10.0

SIZE_OF_THE_SCENE = (410, 330)
PLACE_OF_THE_SCENE = (14, 92)
LEFT_OF_THE_BYTES = 440
LEFT_OF_THE_BOXES = 562
STEP_OF_A_BOX = 27
WIDTH_OF_A_BOX = 25
HEIGHT_OF_A_BOX = 27
LEFT_OF_A_BADGE = 1134
RIGHT_EDGE = 1266
TOP_OF_THE_QUESTION = 90
TOP_OF_THE_ANSWERS = 174
HEIGHT_OF_AN_ANSWER = 33
TOP_OF_THE_GOALS = 431
SPACE_FOR_THE_TITLE = 29
SPACE_FOR_THE_CAPTIONS = 18
BOX_OF_THE_BANNER = (440, 524, 1266, 566)
BOX_OF_THE_CHART = Box(440, 602, 1266, 704)
TOP_OF_THE_STEPS = 440
HEIGHT_OF_A_STEP = 50

COLOR_OF_THE_FRAME_OF_A_PACKET = (92, 99, 112)
COLOR_OF_AN_ADDRESS = (106, 78, 160)
COLOR_OF_AN_ANGLE = (0, 128, 138)
COLOR_OF_THE_OTHER_VALUES = (58, 84, 118)
COLOR_OF_AN_EMPTY_BOX = (70, 76, 86)
LINE_OF_THE_GOALS = (90, 160, 255)
LINE_OF_THE_ANSWERS = (255, 190, 70)

SECONDS_OF_A_SLOW_CYCLE = 8.0
SECONDS_TO_LOOK_AT_THE_END = 2.0
FRAMES_OF_A_FAST_CYCLE = 2
MILLISECONDS_OF_A_FAST_CYCLE = 1000.0 * FRAMES_OF_A_FAST_CYCLE / FRAMES_PER_SECOND
CYCLES_BEFORE_THE_BROKEN_ONE = 70
SECONDS_OF_A_SILENT_CYCLE = 0.9
SECONDS_TO_LOOK_AT_THE_CLOSED_PORT = 4.0
CYCLES_AFTER_THE_REOPENING = 60


@dataclass(frozen=True)
class CaptionOfBytes:
    """이어진 바이트 몇 개의 뜻과 색."""

    words: str
    number_of_bytes: int
    color: tuple[int, int, int]


FRONT = CaptionOfBytes("머리", 2, COLOR_OF_THE_FRAME_OF_A_PACKET)
LENGTH = CaptionOfBytes("길이", 1, COLOR_OF_THE_FRAME_OF_A_PACKET)
CHECKSUM = CaptionOfBytes("검사", 1, GREEN)
TO_EVERY_MOTOR = CaptionOfBytes("모두", 1, BLUE)
PLACE_IN_THE_TABLE = (
    CaptionOfBytes("번지", 1, COLOR_OF_AN_ADDRESS),
    CaptionOfBytes("개수", 1, COLOR_OF_AN_ADDRESS),
)
CAPTIONS_OF_THE_QUESTION = (
    FRONT,
    TO_EVERY_MOTOR,
    LENGTH,
    CaptionOfBytes("읽기", 1, COLOR_OF_AN_ADDRESS),
    *PLACE_IN_THE_TABLE,
    CaptionOfBytes("답할 모터", 6, BLUE),
    CHECKSUM,
)
CAPTIONS_OF_AN_ANSWER = (
    FRONT,
    CaptionOfBytes("번호", 1, BLUE),
    LENGTH,
    CaptionOfBytes("경보", 1, COLOR_OF_AN_ADDRESS),
    CaptionOfBytes("각도", 2, COLOR_OF_AN_ANGLE),
    CaptionOfBytes("속도", 2, COLOR_OF_THE_OTHER_VALUES),
    CaptionOfBytes("부하", 2, COLOR_OF_THE_OTHER_VALUES),
    CaptionOfBytes("전압", 1, COLOR_OF_THE_OTHER_VALUES),
    CaptionOfBytes("온도", 1, COLOR_OF_THE_OTHER_VALUES),
    CaptionOfBytes("그 밖", 5, COLOR_OF_THE_OTHER_VALUES),
    CaptionOfBytes("전류", 2, COLOR_OF_THE_OTHER_VALUES),
    CHECKSUM,
)
CAPTIONS_OF_THE_GOALS = (
    FRONT,
    TO_EVERY_MOTOR,
    LENGTH,
    CaptionOfBytes("쓰기", 1, COLOR_OF_AN_ADDRESS),
    *PLACE_IN_THE_TABLE,
    *(CaptionOfBytes(f"{number}번 목표", 3, COLOR_OF_AN_ANGLE) for number in range(1, 7)),
    CHECKSUM,
)


@dataclass(frozen=True)
class BannerOfTheMoment:
    words: str
    color: tuple[int, int, int]


@dataclass(frozen=True)
class CyclesToShow:
    """영상에 보일 주기들의 번호."""

    normal: int
    broken: int
    first_silent: int
    last_silent: int
    first_after_the_reopening: int


class StoryOfTheBytes:
    """적어 둔 바이트에서 주기를 나누고, 모터가 말한 각도와 받은 목표를 읽는다."""

    def __init__(self, passed: BytesThatPassed, calibration: CalibrationOfTheArm) -> None:
        self.cycles = cycles_in(passed)
        self.ids = calibration.ids
        self._calibration = calibration

    def cycles_to_show(self) -> CyclesToShow:
        missing = [cycle.motors_without_a_right_answer(self.ids) for cycle in self.cycles]
        last_silent = self._last_cycle_before_the_port_closed()
        first_silent = last_silent
        while missing[first_silent - 1] == missing[last_silent]:
            first_silent -= 1
        broken = first_silent - 1
        while len(missing[broken]) != 1 or len(self.cycles[broken].answers) != len(self.ids):
            broken -= 1
        after = last_silent + 1
        while self.cycles[after].goals is None or len(missing[after]) > 0:
            after += 1
        return CyclesToShow(broken - CYCLES_BEFORE_THE_BROKEN_ONE, broken, first_silent, last_silent, after)

    def angle_told_by(self, answer: Packet) -> float:
        """답의 처음 두 바이트가 눈금이다. 낮은 바이트가 앞에 있다."""
        return self._degrees_of(answer.id_of_the_motor(), ticks_in(answer.values()))

    def goal_for(self, motor: int, goals: Packet) -> float:
        """목표의 패킷은 번지와 개수 다음에, 모터마다 번호 한 바이트와 눈금 두 바이트를 싣는다."""
        start = 2 + 3 * self.ids.index(motor) + 1
        return self._degrees_of(motor, ticks_in(goals.values()[start:]))

    def seconds_since(self, start_ns: int) -> NDArray[numpy.float64]:
        times = numpy.array([cycle.question.time_ns for cycle in self.cycles], dtype=numpy.int64)
        return (times - start_ns) / NANOSECONDS_IN_A_SECOND

    def _last_cycle_before_the_port_closed(self) -> int:
        for number, cycle in enumerate(self.cycles):
            if number > 0 and cycle.goals is None and len(cycle.answers) < len(self.ids):
                return number
        message = "모터가 조용해져 포트를 닫은 주기가 이 기록에 없습니다"
        raise ValueError(message)

    def _degrees_of(self, motor: int, ticks: int) -> float:
        joint = self._calibration.joints[self.ids.index(motor)]
        return float(numpy.degrees((ticks - joint.ticks_at_zero) * joint.radians_per_tick))


class DrawerOfTheBytes:
    def __init__(self, story: StoryOfTheBytes, part: PartOfARecording) -> None:
        self._story = story
        self._part = part
        self._seconds = story.seconds_since(int(part.time_of_the_start_ns))
        self._shown = story.cycles_to_show()
        self._silent_motor = story.cycles[self._shown.last_silent].motors_without_a_right_answer(story.ids)[0]
        self._scene = SceneInAVideo(*SIZE_OF_THE_SCENE)
        self._chart = self._chart_of(self._silent_motor)

    def frame(self, number: int, bytes_that_came: int, speed: str, banner: BannerOfTheMoment) -> NDArray[numpy.uint8]:
        cycle = self._story.cycles[number]
        second = float(self._seconds[number])
        picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        pen = ImageDraw.Draw(picture)
        pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(28))
        words = f"볼 곳: 여섯 답의 오른쪽 칸이 모두 초록인가 | {second:.2f}초 | {speed}"
        pen.text((14, 50), words, fill=YELLOW, font=regular_font(21))
        picture.paste(Image.fromarray(self._scene.picture_of(self._part.positions_at(second))), PLACE_OF_THE_SCENE)
        self._draw_the_steps(pen, cycle, bytes_that_came)
        self._draw_the_bytes(pen, cycle, bytes_that_came)
        draw_a_filled_label(pen, BOX_OF_THE_BANNER, banner.words, banner.color, bold_font(21))
        self._chart.draw_on(picture, second)
        return numpy.asarray(picture)

    def _chart_of(self, motor: int) -> ChartOverTime:
        first, last = self._shown.normal, self._shown.first_after_the_reopening + CYCLES_AFTER_THE_REOPENING
        times_of_the_goals, goals, times_of_the_answers, answers = [], [], [], []
        for number in range(first, last):
            cycle, second = self._story.cycles[number], float(self._seconds[number])
            if cycle.goals is not None:
                times_of_the_goals.append(second)
                goals.append(self._story.goal_for(motor, cycle.goals))
            if motor not in cycle.motors_without_a_right_answer(self._story.ids):
                times_of_the_answers.append(second)
                answers.append(self._story.angle_told_by(cycle.answers[motor]))
        name = NAMES_OF_THE_JOINTS[self._story.ids.index(motor)]
        lines = (
            LineOfAChart(
                numpy.array(times_of_the_goals), numpy.array(goals), LINE_OF_THE_GOALS, f"{name}에게 준 목표", width=5
            ),
            LineOfAChart(
                numpy.array(times_of_the_answers), numpy.array(answers), LINE_OF_THE_ANSWERS, f"{name}가 답한 각도"
            ),
        )
        moments = [
            MomentOnAChart(float(self._seconds[self._shown.first_silent]), RED, "조용해짐"),
            MomentOnAChart(float(self._seconds[self._shown.first_after_the_reopening]), BLUE, "다시 이어짐"),
        ]
        return ChartOverTime(
            BOX_OF_THE_CHART, float(self._seconds[first]), float(self._seconds[last]), lines, moments, unit="도"
        )

    def _draw_the_steps(self, pen: ImageDraw.ImageDraw, cycle: CycleOfTheBus, bytes_that_came: int) -> None:
        """한 주기의 세 단계 가운데 지금 어디인지."""
        end_of_the_question = len(cycle.question.contents)
        end_of_the_answers = end_of_the_question + sum(len(answer.contents) for answer in cycle.answers.values())
        spans = (
            ("1  드라이버가 여섯 대에게 묻는다", 0, end_of_the_question),
            ("2  모터가 한 대씩 차례로 답한다", end_of_the_question, end_of_the_answers),
            ("3  드라이버가 새 목표를 보낸다", end_of_the_answers, end_of_the_answers + bytes_of_the_goals(cycle)),
        )
        for place, (words, start, end) in enumerate(spans):
            top = TOP_OF_THE_STEPS + HEIGHT_OF_A_STEP * place
            color = LESS_DARK
            if start < bytes_that_came < end:
                color = BLUE
            elif start < end <= bytes_that_came:
                color = GREEN
            if place == 1 and bytes_that_came >= end and len(cycle.answers) < len(self._story.ids):
                color = RED
            pen.rounded_rectangle((14, top, 424, top + HEIGHT_OF_A_STEP - 8), radius=8, fill=color)
            pen.text((28, top + 21), words, fill=WHITE, font=bold_font(20), anchor="lm")
        milliseconds = min(bytes_that_came, bytes_of(cycle)) * MILLISECONDS_FOR_A_BYTE
        top = TOP_OF_THE_STEPS + HEIGHT_OF_A_STEP * len(spans) + 6
        pen.text((14, top), f"지나간 바이트 {min(bytes_that_came, bytes_of(cycle))}개", fill=WHITE, font=bold_font(20))
        words = f"실제 선의 빠르기(1Mbps)로 셈하면 {milliseconds:.2f}ms"
        pen.text((14, top + 30), words, fill=LIGHT_GRAY, font=regular_font(18))
        pen.text((14, top + 56), "한 주기는 10ms다", fill=LIGHT_GRAY, font=regular_font(18))

    def _draw_the_bytes(self, pen: ImageDraw.ImageDraw, cycle: CycleOfTheBus, bytes_that_came: int) -> None:
        left_over = bytes_that_came
        draw_a_title(pen, TOP_OF_THE_QUESTION, "1  드라이버 → 모터: 지금 상태를 말하라")
        draw_the_captions(pen, TOP_OF_THE_QUESTION, CAPTIONS_OF_THE_QUESTION)
        draw_a_packet(pen, top_of_the_boxes(TOP_OF_THE_QUESTION), CAPTIONS_OF_THE_QUESTION, cycle.question, left_over)
        left_over -= len(cycle.question.contents)
        draw_a_title(pen, TOP_OF_THE_ANSWERS, "2  모터 → 드라이버: 내 각도와 속도, 부하, 전압, 온도, 전류")
        draw_the_captions(pen, TOP_OF_THE_ANSWERS, CAPTIONS_OF_AN_ANSWER)
        bytes_of_the_answers = sum(len(answer.contents) for answer in cycle.answers.values())
        everyone_had_time = left_over >= bytes_of_the_answers
        for place, motor in enumerate(self._story.ids):
            top = top_of_the_boxes(TOP_OF_THE_ANSWERS) + HEIGHT_OF_AN_ANSWER * place
            name = f"{motor}  {NAMES_OF_THE_JOINTS[place]}"
            pen.text((LEFT_OF_THE_BYTES, top + 2), name, fill=WHITE, font=regular_font(18))
            answer = cycle.answers.get(motor)
            draw_a_packet(pen, top, CAPTIONS_OF_AN_ANSWER, answer, left_over)
            if answer is not None:
                self._draw_a_badge(pen, top, answer, is_whole=left_over >= len(answer.contents))
                left_over -= len(answer.contents)
            elif everyone_had_time:
                box = (LEFT_OF_A_BADGE, top, RIGHT_EDGE, top + HEIGHT_OF_A_BOX)
                draw_a_filled_label(pen, box, "답 없음", RED, bold_font(17))
        draw_a_title(pen, TOP_OF_THE_GOALS, "3  드라이버 → 모터: 이 자리로 가라")
        draw_the_captions(pen, TOP_OF_THE_GOALS, CAPTIONS_OF_THE_GOALS)
        draw_a_packet(pen, top_of_the_boxes(TOP_OF_THE_GOALS), CAPTIONS_OF_THE_GOALS, cycle.goals, left_over)

    def _draw_a_badge(self, pen: ImageDraw.ImageDraw, top: int, answer: Packet, *, is_whole: bool) -> None:
        if not is_whole:
            return
        words, color = f"{self._story.angle_told_by(answer):.1f}도", GREEN
        if not answer.has_the_right_checksum():
            words, color = "깨짐", RED
        draw_a_filled_label(pen, (LEFT_OF_A_BADGE, top, RIGHT_EDGE, top + HEIGHT_OF_A_BOX), words, color, bold_font(17))


def ticks_in(values: bytes) -> int:
    raw = values[0] | values[1] << BITS_OF_A_BYTE
    if raw & SIGN_BIT:
        return -(raw & ~SIGN_BIT)
    return raw


def top_of_the_boxes(top: int) -> int:
    return top + SPACE_FOR_THE_TITLE + SPACE_FOR_THE_CAPTIONS


def bytes_of_the_goals(cycle: CycleOfTheBus) -> int:
    if cycle.goals is None:
        return 0
    return len(cycle.goals.contents)


def bytes_of(cycle: CycleOfTheBus) -> int:
    bytes_of_the_answers = sum(len(answer.contents) for answer in cycle.answers.values())
    return len(cycle.question.contents) + bytes_of_the_answers + bytes_of_the_goals(cycle)


def draw_a_title(pen: ImageDraw.ImageDraw, top: int, words: str) -> None:
    pen.text((LEFT_OF_THE_BYTES, top), words, fill=WHITE, font=bold_font(18))


def draw_the_captions(pen: ImageDraw.ImageDraw, top: int, captions: tuple[CaptionOfBytes, ...]) -> None:
    left = LEFT_OF_THE_BOXES
    for caption in captions:
        width = STEP_OF_A_BOX * caption.number_of_bytes
        middle = (left + (width - STEP_OF_A_BOX + WIDTH_OF_A_BOX) / 2, top + SPACE_FOR_THE_TITLE)
        pen.text(middle, caption.words, fill=LIGHT_GRAY, font=regular_font(13), anchor="mt")
        left += width


def draw_a_packet(
    pen: ImageDraw.ImageDraw,
    top: int,
    captions: tuple[CaptionOfBytes, ...],
    packet: Packet | None,
    bytes_that_came: int,
) -> None:
    """바이트마다 상자 하나. 아직 오지 않은 것은 빈 상자다."""
    colors = []
    for caption in captions:
        colors.extend([caption.color] * caption.number_of_bytes)
    if packet is not None and not packet.has_the_right_checksum():
        colors[-1] = RED
    for place, color in enumerate(colors):
        left = LEFT_OF_THE_BOXES + STEP_OF_A_BOX * place
        box = (left, top, left + WIDTH_OF_A_BOX, top + HEIGHT_OF_A_BOX)
        if packet is None or place >= bytes_that_came:
            pen.rounded_rectangle(box, radius=4, outline=COLOR_OF_AN_EMPTY_BOX)
            continue
        pen.rounded_rectangle(box, radius=4, fill=color)
        middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        pen.text(middle, f"{packet.contents[place]:02X}", fill=WHITE, font=bold_font(15), anchor="mm")


def add_a_slow_cycle(
    video: ExplainedVideo, drawer: DrawerOfTheBytes, cycle: CycleOfTheBus, number: int, end: BannerOfTheMoment
) -> None:
    """바이트를 하나씩 놓는다. 다 지나간 뒤에 판정을 보인다."""
    frames = round(SECONDS_OF_A_SLOW_CYCLE * FRAMES_PER_SECOND)
    times_slower = SECONDS_OF_A_SLOW_CYCLE * 1000.0 / MILLISECONDS_OF_A_CYCLE
    speed = f"한 주기를 {times_slower:.0f}배 느리게"
    under_way = BannerOfTheMoment("바이트가 하나씩 지나간다", BLUE)
    for index in range(frames):
        video.add(drawer.frame(number, round(bytes_of(cycle) * index / frames), speed, under_way))
    video.add(drawer.frame(number, bytes_of(cycle), speed, end), seconds=SECONDS_TO_LOOK_AT_THE_END)


def add_fast_cycles(
    video: ExplainedVideo, drawer: DrawerOfTheBytes, story: StoryOfTheBytes, numbers: range, words: str
) -> None:
    speed = f"{MILLISECONDS_OF_A_FAST_CYCLE / MILLISECONDS_OF_A_CYCLE:.0f}배 느리게"
    for number in numbers:
        cycle = story.cycles[number]
        missing = cycle.motors_without_a_right_answer(story.ids)
        banner = BannerOfTheMoment(words, GREEN)
        if len(missing) > 0:
            motors = ", ".join(str(motor) for motor in missing)
            banner = BannerOfTheMoment(f"{motors}번의 답이 늦음. 이번 주기는 앞의 값을 쓴다", RED)
        picture = drawer.frame(number, bytes_of(cycle), speed, banner)
        video.add(picture, seconds=FRAMES_OF_A_FAST_CYCLE / FRAMES_PER_SECOND)


def add_the_silent_cycles(
    video: ExplainedVideo, drawer: DrawerOfTheBytes, story: StoryOfTheBytes, shown: CyclesToShow
) -> None:
    motor = story.cycles[shown.last_silent].motors_without_a_right_answer(story.ids)[0]
    speed = f"한 주기를 {SECONDS_OF_A_SILENT_CYCLE * 1000.0 / MILLISECONDS_OF_A_CYCLE:.0f}배 느리게"
    for number in range(shown.first_silent, shown.last_silent):
        silent_for = number - shown.first_silent + 1
        words = f"문제: {motor}번이 답하지 않음. {silent_for}주기째(앞의 값으로 버틴다)"
        picture = drawer.frame(number, bytes_of(story.cycles[number]), speed, BannerOfTheMoment(words, RED))
        video.add(picture, seconds=SECONDS_OF_A_SILENT_CYCLE)
    silent_for = shown.last_silent - shown.first_silent + 1
    words = f"{silent_for}주기째: 드라이버가 포트를 닫는다. 모터는 마지막 목표에 서 있는다"
    last_cycle = story.cycles[shown.last_silent]
    picture = drawer.frame(shown.last_silent, bytes_of(last_cycle), speed, BannerOfTheMoment(words, RED))
    video.add(picture, seconds=SECONDS_TO_LOOK_AT_THE_CLOSED_PORT)


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "드라이버(C++)와 모터 사이를 지나간 바이트를 적어, 한 주기씩 펼쳐 보입니다."),
        RowOfACard("한 주기", BLUE, "1 여섯 대에게 묻는다 → 2 한 대씩 답한다 → 3 새 목표를 보낸다"),
        RowOfACard("정상이면", GREEN, "여섯 답이 모두 오고 검사합이 맞음. 오른쪽 칸에 각도가 초록으로 적힘"),
        RowOfACard("문제이면", RED, "답이 깨지거나(검사합이 다름) 오지 않음. 오른쪽 칸이 빨강이 됨"),
    ]


def rows_of_the_last_card(story: StoryOfTheBytes, shown: CyclesToShow) -> list[RowOfACard]:
    number_of_bytes = bytes_of(story.cycles[shown.normal])
    milliseconds = number_of_bytes * MILLISECONDS_FOR_A_BYTE
    silent_cycles = shown.last_silent - shown.first_silent + 1
    closed_ns = story.cycles[shown.last_silent].question.time_ns
    seconds_closed = (
        story.cycles[shown.first_after_the_reopening].question.time_ns - closed_ns
    ) / NANOSECONDS_IN_A_SECOND
    return [
        RowOfACard(
            "한 주기",
            GREEN,
            f"{number_of_bytes}바이트. 실제 선의 빠르기로 셈하면 {milliseconds:.2f}ms로, 주기 10ms 안에 끝납니다.",
        ),
        RowOfACard("답이 깨지면", BLUE, "그 답만 버리고 그 모터의 앞의 각도를 씁니다. 팔은 멈추지 않습니다."),
        RowOfACard(
            "답이 없으면",
            BLUE,
            f"{silent_cycles}주기째에 포트를 닫았습니다. {seconds_closed:.1f}초 뒤, 감독이 다시 열어 이어졌습니다.",
        ),
        RowOfACard(
            "뜻", LESS_DARK, "모터 하나가 잠깐 답하지 않으면 버티고, 길어지면 틀린 값으로 움직이지 않고 섭니다."
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="드라이버와 모터가 주고받은 바이트의 영상을 만든다")
    parser.add_argument("--bytes", type=Path, required=True)
    parser.add_argument("--part", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    story = StoryOfTheBytes(load_the_bytes(arguments.bytes), load_the_calibration(CALIBRATION))
    shown = story.cycles_to_show()
    drawer = DrawerOfTheBytes(story, load_the_part(arguments.part))
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING, rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    all_right = BannerOfTheMoment("정상: 여섯 답이 모두 왔고 검사합이 모두 맞음", GREEN)
    add_a_slow_cycle(video, drawer, story.cycles[shown.normal], shown.normal, all_right)
    words = "정상: 주기마다 여섯 대가 모두 답한다"
    add_fast_cycles(video, drawer, story, range(shown.normal, shown.broken), words)
    add_a_slow_cycle(video, drawer, story.cycles[shown.broken], shown.broken, banner_of_the_broken_answer(story, shown))
    add_fast_cycles(video, drawer, story, range(shown.broken + 1, shown.first_silent), words)
    add_the_silent_cycles(video, drawer, story, shown)
    first = shown.first_after_the_reopening
    words = "정상: 감독이 포트를 다시 열었고, 여섯 대가 모두 답한다"
    add_fast_cycles(video, drawer, story, range(first, first + CYCLES_AFTER_THE_REOPENING), words)
    video.add(card(f"결과. {HEADING}", rows_of_the_last_card(story, shown)), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


def banner_of_the_broken_answer(story: StoryOfTheBytes, shown: CyclesToShow) -> BannerOfTheMoment:
    cycle = story.cycles[shown.broken]
    motor = cycle.motors_without_a_right_answer(story.ids)[0]
    contents = cycle.answers[motor].contents
    came, counted = contents[-1], checksum_of(contents[2:-1])
    words = f"문제: {motor}번의 검사합이 다름(온 것 {came:02X}, 셈한 것 {counted:02X}). 버리고 앞의 각도를 쓴다"
    return BannerOfTheMoment(words, RED)


if __name__ == "__main__":
    main()
