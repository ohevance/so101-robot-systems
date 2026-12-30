"""장면을 다른 프로세스로 넘기는 일을 설명하는 영상을 만든다.

  1. 읽는 도중에 덮이면   읽는 쪽 둘이 본 그림을 나란히 보인다(read_pictures_with_and_without_borrowing.py의 결과)
  2. 넘기는 시간          세 방법이 1920x1080 장면 하나를 넘기는 시간을 늘려 보인다(잰 기록의 p99)
  3. 받는 쪽이 느릴 때    카메라가 제때 장면을 내는지를 세 방법의 기록 그대로 그린다

앞뒤에 설명 화면이 있다. 숫자는 모두 잰 기록에서 읽는다. 글은 explanation_of_the_passed_pictures.py가 정한다.

실행: PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_passed_pictures.py
          --seen <본 장면의 폴더> --measured <잰 기록의 폴더> --where <잰 PC의 설명> --output <영상 파일>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy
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
    WHITE,
    WIDTH_OF_THE_VIDEO,
    YELLOW,
    ExplainedVideo,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from explanation_of_the_passed_pictures import (
    COPIES_OF_THE_WAYS,
    HEADING_OF_THE_RESULT,
    HEADING_OF_THE_VIDEO,
    MILLISECONDS_IN_A_SECOND,
    NAMES_OF_THE_WAYS,
    ResultsOnTheLastCard,
    Verdict,
    rows_of_the_first_card,
    rows_of_the_last_card,
    strips_of,
    verdict_of_a_handover,
    verdict_of_a_picture,
    verdict_of_the_camera,
)
from measure_the_passing_of_pictures import LARGEST_SIZE, MIDDLE_SIZE, SLOW_RECEIVER
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from read_pictures_with_and_without_borrowing import BORROWING, WITHOUT_PROTECTION, PicturesSeen, pictures_seen_in
from summary_of_the_passing_of_pictures import (
    LONGEST_HANDOVER_MS,
    NANOSECONDS_IN_A_SECOND,
    PICTURES_PER_SECOND_OF_THE_CAMERA,
    SENDER,
    Latency,
    RunsOfTheMeasurement,
    latency_in,
    summary_of,
)

SECONDS_OF_A_CARD = 8.0
SIZE_OF_THE_TITLE = 30
SIZE_OF_THE_WORDS = 23
SIZE_OF_THE_SMALL_WORDS = 20
TOP_OF_THE_TITLE = 16
LEFT_EDGE = 30
LEFT_EDGE_OF_THE_RIGHT_PICTURE = 650

# 1. 읽는 쪽 둘이 본 그림
WIDTH_OF_A_PICTURE = 600
HEIGHT_OF_A_PICTURE = 450
TOP_OF_THE_COLUMN_NAMES = 62
TOP_OF_THE_PICTURES = 98
TOP_OF_THE_VERDICTS = 562
HEIGHT_OF_A_VERDICT = 48
TOP_OF_THE_NOTE = 634
PICTURES_SHOWN_SLOWLY = 8
SECONDS_OF_A_SLOW_PICTURE = 1.0
SECONDS_OF_AN_ORDINARY_PICTURE = 0.1

# 2. 넘기는 시간
LEFT_EDGE_OF_THE_BARS = 330
RIGHT_EDGE_OF_THE_BARS = 1235
TOP_OF_THE_FIRST_BAR = 190
DISTANCE_BETWEEN_BARS = 140
HEIGHT_OF_A_BAR = 56
SECONDS_OF_THE_SLOWEST_HANDOVER = 8.0
SECONDS_TO_LOOK_AT_THE_END = 5.0
ROOM_BEYOND_THE_SLOWEST = 1.05
ROOM_ABOVE_THE_BARS = 24

# 3. 받는 쪽이 느릴 때
LEFT_EDGE_OF_THE_CHART = 110
RIGHT_EDGE_OF_THE_CHART = 1235
TOP_OF_THE_CHART = 130
BOTTOM_OF_THE_CHART = 560
SECONDS_TO_DRAW_THE_CHART = 8.0
# 두 판정은 느린 줄의 아래, 비어 있는 오른쪽 아래에 둔다.
LEFT_EDGE_OF_THE_CAMERA_VERDICTS = 690
TOP_OF_THE_CAMERA_VERDICTS = 436
SPACE_BETWEEN_THE_CAMERA_VERDICTS = 10
PARTS_WITH_A_LINE = (0.0, 0.5, 1.0)
SECONDS_BETWEEN_THE_MARKS = 5
WAYS_ON_THE_CHART = ("borrowing", "socket")
NAMES_OF_THE_WAYS_ON_THE_CHART = {"borrowing": "링", "socket": "소켓"}


@dataclass(frozen=True)
class SideOfTheComparison:
    left_edge: int
    name: str
    seen: PicturesSeen


@dataclass(frozen=True)
class LineOfACamera:
    """카메라가 장면마다 낸 때(초)와, 끝에 적을 판정."""

    seconds: NDArray[numpy.float64]
    verdict: Verdict


def empty_frame(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    frame = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(frame)
    pen.text((LEFT_EDGE, TOP_OF_THE_TITLE), title, fill=WHITE, font=bold_font(SIZE_OF_THE_TITLE))
    return frame, pen


# 1. 읽는 쪽 둘이 본 그림


def show_what_both_readers_saw(sides: list[SideOfTheComparison], video: ExplainedVideo) -> None:
    how_many = min(len(side.seen.pictures) for side in sides)
    for index in range(how_many):
        if index < PICTURES_SHOWN_SLOWLY:
            video.add(
                frame_of_the_comparison(sides, index, "천천히 보임: 그림 하나를 1초 동안"), SECONDS_OF_A_SLOW_PICTURE
            )
        else:
            video.add(
                frame_of_the_comparison(sides, index, "실제 빠르기: 1초에 열 장쯤"), SECONDS_OF_AN_ORDINARY_PICTURE
            )


def frame_of_the_comparison(sides: list[SideOfTheComparison], index: int, note: str) -> numpy.ndarray:
    frame, pen = empty_frame("1/3  추론이 그림 하나를 0.1초 동안 읽는 사이에 카메라는 세 장을 더 쓴다")
    for side in sides:
        name_position = (side.left_edge, TOP_OF_THE_COLUMN_NAMES)
        pen.text(name_position, side.name, fill=LIGHT_GRAY, font=regular_font(SIZE_OF_THE_WORDS))
        put_a_picture(side, index, frame)
        verdict = verdict_of_a_picture(side.seen.numbers_of_the_rows[index])
        box = (
            side.left_edge,
            TOP_OF_THE_VERDICTS,
            side.left_edge + WIDTH_OF_A_PICTURE,
            TOP_OF_THE_VERDICTS + HEIGHT_OF_A_VERDICT,
        )
        draw_a_filled_label(pen, box, verdict.words, verdict.color, bold_font(SIZE_OF_THE_WORDS))
    pen.text((LEFT_EDGE, TOP_OF_THE_NOTE), note, fill=YELLOW, font=regular_font(SIZE_OF_THE_WORDS))
    return numpy.asarray(frame)


def put_a_picture(side: SideOfTheComparison, index: int, frame: Image.Image) -> None:
    """본 그림을 놓고, 장면이 바뀌는 줄에 금을 긋고 띠마다 몇 번째 장면인지 적는다."""
    picture = Image.fromarray(side.seen.pictures[index])
    scale = HEIGHT_OF_A_PICTURE / picture.height
    frame.paste(
        picture.resize((WIDTH_OF_A_PICTURE, HEIGHT_OF_A_PICTURE), Image.LANCZOS), (side.left_edge, TOP_OF_THE_PICTURES)
    )
    pen = ImageDraw.Draw(frame)
    strips = strips_of(side.seen.numbers_of_the_rows[index])
    color = GREEN
    if len(strips) > 1:
        color = RED
    for strip in strips:
        top = TOP_OF_THE_PICTURES + round(strip.first_row * scale)
        if strip.first_row > 0:
            pen.line((side.left_edge, top, side.left_edge + WIDTH_OF_A_PICTURE, top), fill=color, width=3)
        middle = TOP_OF_THE_PICTURES + round((strip.first_row + strip.end_row) / 2 * scale)
        box = (side.left_edge + 6, middle - 15, side.left_edge + 100, middle + 15)
        draw_a_filled_label(pen, box, f"{strip.number_of_the_picture}번째", color, bold_font(SIZE_OF_THE_SMALL_WORDS))


# 2. 넘기는 시간


def show_the_handovers(latencies: dict[str, Latency], video: ExplainedVideo) -> None:
    """가장 느린 방법이 8초에 끝나도록 시간을 늘린다. 막대가 다 찬 때가 읽을 수 있게 된 때다."""
    slowest_ms = max(latency.until_it_may_read_p99_ms for latency in latencies.values())
    how_many_frames = round(SECONDS_OF_THE_SLOWEST_HANDOVER * FRAMES_PER_SECOND)
    for index in range(how_many_frames):
        video.add(frame_of_the_handovers(latencies, index / how_many_frames * slowest_ms, slowest_ms))
    video.add(frame_of_the_handovers(latencies, slowest_ms, slowest_ms), SECONDS_TO_LOOK_AT_THE_END)


def frame_of_the_handovers(latencies: dict[str, Latency], time_ms: float, slowest_ms: float) -> numpy.ndarray:
    frame, pen = empty_frame("2/3  1920x1080 장면 하나를 넘기는 시간(100장 가운데 99장이 이 안에 도착)")
    pixels_for_a_ms = (RIGHT_EDGE_OF_THE_BARS - LEFT_EDGE_OF_THE_BARS) / (slowest_ms * ROOM_BEYOND_THE_SLOWEST)
    draw_the_limit(pen, pixels_for_a_ms)
    for place, latency in enumerate(latencies.values()):
        top = TOP_OF_THE_FIRST_BAR + place * DISTANCE_BETWEEN_BARS
        draw_a_handover(pen, latency, top, time_ms, pixels_for_a_ms)
    times_slower = SECONDS_OF_THE_SLOWEST_HANDOVER * MILLISECONDS_IN_A_SECOND / slowest_ms
    note = f"지금 {time_ms:.2f}ms. 진짜 시간을 {round(times_slower, -2):,.0f}배쯤 늘려 보임"
    pen.text((LEFT_EDGE, TOP_OF_THE_NOTE), note, fill=YELLOW, font=regular_font(SIZE_OF_THE_WORDS))
    return numpy.asarray(frame)


def draw_the_limit(pen: ImageDraw.ImageDraw, pixels_for_a_ms: float) -> None:
    place = LEFT_EDGE_OF_THE_BARS + LONGEST_HANDOVER_MS * pixels_for_a_ms
    top = TOP_OF_THE_FIRST_BAR - ROOM_ABOVE_THE_BARS
    pen.line((place, top, place, TOP_OF_THE_NOTE - ROOM_ABOVE_THE_BARS), fill=LIGHT_GRAY, width=2)
    words = f"기준 {LONGEST_HANDOVER_MS:.3f}ms: 장면 사이 시간(33.3ms)의 1%"
    pen.text((place, top - 34), words, fill=LIGHT_GRAY, font=regular_font(SIZE_OF_THE_SMALL_WORDS))


def draw_a_handover(
    pen: ImageDraw.ImageDraw, latency: Latency, top: int, time_ms: float, pixels_for_a_ms: float
) -> None:
    pen.text((LEFT_EDGE, top - 4), NAMES_OF_THE_WAYS[latency.way], fill=WHITE, font=bold_font(SIZE_OF_THE_WORDS + 3))
    copies_position = (LEFT_EDGE, top + 32)
    copies = COPIES_OF_THE_WAYS[latency.way]
    pen.text(copies_position, copies, fill=LIGHT_GRAY, font=regular_font(SIZE_OF_THE_SMALL_WORDS))
    has_arrived = time_ms >= latency.until_it_may_read_p99_ms
    time_of_the_bar_ms = min(time_ms, latency.until_it_may_read_p99_ms)
    right_edge = LEFT_EDGE_OF_THE_BARS + max(1.0, time_of_the_bar_ms * pixels_for_a_ms)
    color = BLUE
    if has_arrived:
        verdict = verdict_of_a_handover(latency)
        color = verdict.color
        right_of_the_limit = LEFT_EDGE_OF_THE_BARS + LONGEST_HANDOVER_MS * pixels_for_a_ms + 12
        words_position = (right_of_the_limit, top + HEIGHT_OF_A_BAR + 6)
        pen.text(words_position, verdict.words, fill=WHITE, font=bold_font(SIZE_OF_THE_WORDS))
    pen.rectangle((LEFT_EDGE_OF_THE_BARS, top, right_edge, top + HEIGHT_OF_A_BAR), fill=color)


# 3. 받는 쪽이 느릴 때


def show_the_cameras(lines: list[LineOfACamera], video: ExplainedVideo) -> None:
    last_second = max(float(line.seconds.max()) for line in lines)
    how_many_frames = round(SECONDS_TO_DRAW_THE_CHART * FRAMES_PER_SECOND)
    for index in range(how_many_frames):
        video.add(frame_of_the_cameras(lines, index / how_many_frames * last_second, last_second))
    video.add(frame_of_the_cameras(lines, last_second, last_second), SECONDS_TO_LOOK_AT_THE_END)


def frame_of_the_cameras(lines: list[LineOfACamera], second: float, last_second: float) -> numpy.ndarray:
    frame, pen = empty_frame("3/3  읽는 쪽이 한 장에 0.1초를 쓸 때, 카메라는 제때 장면을 내는가")
    draw_the_axes(pen, last_second, len(lines[0].seconds))
    for place, line in enumerate(lines):
        draw_a_camera(pen, line, second, last_second)
        if second >= line.seconds.max():
            top = TOP_OF_THE_CAMERA_VERDICTS + place * (HEIGHT_OF_A_VERDICT + SPACE_BETWEEN_THE_CAMERA_VERDICTS)
            box = (LEFT_EDGE_OF_THE_CAMERA_VERDICTS, top, RIGHT_EDGE_OF_THE_CHART, top + HEIGHT_OF_A_VERDICT)
            draw_a_filled_label(pen, box, line.verdict.words, line.verdict.color, bold_font(SIZE_OF_THE_WORDS))
    note = "카메라의 계획은 1초에 30장이다. 링은 밀린 장면을 버리고 지금의 장면을 준다. 소켓은 카메라를 기다리게 한다."
    pen.text((LEFT_EDGE, TOP_OF_THE_NOTE), note, fill=YELLOW, font=regular_font(SIZE_OF_THE_WORDS))
    return numpy.asarray(frame)


def place_on_the_chart(second: float, last_second: float, part_of_the_pictures: float) -> tuple[float, float]:
    width = RIGHT_EDGE_OF_THE_CHART - LEFT_EDGE_OF_THE_CHART
    height = BOTTOM_OF_THE_CHART - TOP_OF_THE_CHART
    return (
        LEFT_EDGE_OF_THE_CHART + second / last_second * width,
        BOTTOM_OF_THE_CHART - part_of_the_pictures * height,
    )


def draw_the_axes(pen: ImageDraw.ImageDraw, last_second: float, how_many_pictures: int) -> None:
    font = regular_font(SIZE_OF_THE_SMALL_WORDS)
    pen.text((LEFT_EDGE, TOP_OF_THE_COLUMN_NAMES + 14), "카메라가 낸 장면의 수", fill=LIGHT_GRAY, font=font)
    for part in PARTS_WITH_A_LINE:
        left, height = place_on_the_chart(0.0, last_second, part)
        pen.line((left, height, RIGHT_EDGE_OF_THE_CHART, height), fill=LESS_DARK, width=2)
        pen.text((left - 12, height), f"{part * how_many_pictures:.0f}", fill=LIGHT_GRAY, font=font, anchor="rm")
    for second in range(0, int(last_second) + 1, SECONDS_BETWEEN_THE_MARKS):
        place, bottom = place_on_the_chart(second, last_second, 0.0)
        pen.text((place, bottom + 8), f"{second}초", fill=LIGHT_GRAY, font=font, anchor="ma")


def draw_a_camera(pen: ImageDraw.ImageDraw, line: LineOfACamera, second: float, last_second: float) -> None:
    points = []
    for index, time_of_the_picture in enumerate(line.seconds):
        if time_of_the_picture <= second:
            part = (index + 1) / len(line.seconds)
            points.append(place_on_the_chart(float(time_of_the_picture), last_second, part))
    color = LIGHT_GREEN
    if line.verdict.color == RED:
        color = LIGHT_RED
    if len(points) > 1:
        pen.line(points, fill=color, width=5, joint="curve")


def lines_of_the_cameras(folder: Path) -> list[LineOfACamera]:
    """한 판의 기록: 카메라가 낸 때는 계획한 때에 늦은 만큼을 더한 것이다."""
    runs = RunsOfTheMeasurement(folder)
    lines = []
    for way in WAYS_ON_THE_CHART:
        condition = (SLOW_RECEIVER.name, way, MIDDLE_SIZE.height, SENDER)
        numbers = runs.values(*condition, "number")[: SLOW_RECEIVER.pictures_in_a_run]
        lateness_ns = runs.values(*condition, "lateness_of_the_camera_ns")[: SLOW_RECEIVER.pictures_in_a_run]
        seconds = (numbers - 1) / PICTURES_PER_SECOND_OF_THE_CAMERA + lateness_ns / NANOSECONDS_IN_A_SECOND
        verdict = verdict_of_the_camera(lateness_ns, NAMES_OF_THE_WAYS_ON_THE_CHART[way])
        lines.append(LineOfACamera(seconds=seconds, verdict=verdict))
    return lines


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="장면을 다른 프로세스로 넘기는 일을 설명하는 영상을 만든다.")
    parser.add_argument("--seen", type=Path, required=True, help="read_pictures_with_and_without_borrowing.py의 폴더")
    parser.add_argument("--measured", type=Path, required=True, help="measure_the_passing_of_pictures.py의 폴더")
    parser.add_argument("--where", required=True, help="어디에서 쟀는지. 마지막 화면에 적는다")
    parser.add_argument("--output", type=Path, required=True, help="영상 파일(.mp4)")
    return parser.parse_args()


def main() -> None:
    arguments = parsed_arguments()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    without_protection = pictures_seen_in(arguments.seen / f"{WITHOUT_PROTECTION}.npz")
    borrowing = pictures_seen_in(arguments.seen / f"{BORROWING}.npz")
    summary = summary_of(arguments.measured)
    latencies = {way: latency_in(summary, way, LARGEST_SIZE) for way in NAMES_OF_THE_WAYS}
    results = ResultsOnTheLastCard(
        without_protection=without_protection,
        borrowing=borrowing,
        latencies=latencies,
        slow_receivers={row.way: row for row in summary.slow_receivers},
        where_it_was_measured=arguments.where,
    )
    sides = [
        SideOfTheComparison(LEFT_EDGE, "지키지 않음: 같은 메모리를 그냥 읽는다", without_protection),
        SideOfTheComparison(LEFT_EDGE_OF_THE_RIGHT_PICTURE, "빌려 읽음: 읽는 동안 덮지 못한다", borrowing),
    ]
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING_OF_THE_VIDEO, rows_of_the_first_card()), SECONDS_OF_A_CARD)
    show_what_both_readers_saw(sides, video)
    show_the_handovers(latencies, video)
    show_the_cameras(lines_of_the_cameras(arguments.measured), video)
    video.add(card(HEADING_OF_THE_RESULT, rows_of_the_last_card(results)), SECONDS_OF_A_CARD)
    video.close()


if __name__ == "__main__":
    main()
