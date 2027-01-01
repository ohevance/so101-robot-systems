"""살사 춤을 배운 로봇이 왜 넘어졌는지 보이는 영상을 만든다.

1부: 같은 춤을 두 빠르기로 재생한다. 왼쪽은 실제로 찍은 빠르기(1초에 60장), 오른쪽은 파일에 적혀 있던 빠르기
     (1초에 120장)다. 아래의 곡선은 사람의 무게중심이 그렇게 움직이는 데 드는 마찰이다.
2부: 2배 빠른 춤을 배운 로봇을 보통 바닥과 미끄러운 바닥에 세운다. 밀지 않는다. 로봇도 정책도 같고, 바닥만 다르다.
3부: 발이 미끄러지는 때를 4배 느리게 다시 본다. 카메라는 움직이지 않는다.
4부: 맞는 빠르기의 춤을 배운 정책(--policy-at-the-right-speed)을 주면, 같은 미끄러운 바닥에서 두 로봇을 견준다.

실행: python make_the_video_of_the_wrong_speed.py --person 61_01.bvh --motion <2배 빠른 동작.npz> --policy <그 정책.npz>
      --table <tracking_of_the_motions.csv> --output <영상.mp4> [--motion-at-the-right-speed <바로잡은 동작.npz>
      --policy-at-the-right-speed <그 정책.npz> --table-at-the-right-speed <tracking_of_the_motions.csv>]
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from check_the_speed_of_a_recording import FRICTION_OF_THE_HARDEST_SPORT, centers_of_mass_of_the_person
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    LESS_DARK,
    LIGHT_GRAY,
    LIGHT_GREEN,
    LIGHT_RED,
    RED,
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
from footsteps_of_a_person import FRAMES_IN_A_SECOND, at_even_times
from friction_of_a_moving_body import friction_needed
from g1_that_tracks_a_motion import SECONDS_OF_ONE_ACTION, G1ThatTracksAMotion, load_the_reference
from make_the_video_of_the_tracking import (
    PainterOfTheTracking,
    model_with_a_tiled_floor,
    rows_of_the_table,
)
from motion_capture_file import MotionOfAPerson, read_the_motion
from PIL import Image, ImageDraw
from slides_of_the_feet import SlideOfAFoot, give_the_soles_a_friction, slides_since, standing_feet_of
from tracking_policy_of_the_g1 import TrackingPolicy, load_the_policy
from try_the_tracking_policies import WHILE_PUSHED

HEIGHT_OF_THE_VIDEO = 720
WIDTH_OF_A_PANEL = 639
HEIGHT_OF_A_PANEL = 400
TOP_OF_THE_PANELS = 92
TOP_OF_THE_LABELS = 502
HEIGHT_OF_A_LABEL = 46
TOP_OF_THE_WORDS = 556
TOP_OF_A_CHART = 590
BOTTOM_OF_A_CHART = 706
LEFT_OF_A_CHART = 64
RIGHT_OF_A_CHART = 624
LARGEST_FRICTION_OF_THE_CHART = 1.6
LONGEST_SLIDE_OF_THE_BAR = 50.0

PICTURES_IN_A_SECOND_OF_THE_FILE = 120.0
FRICTION_OF_AN_ORDINARY_FLOOR = 0.6
FRICTION_OF_A_SLIPPERY_FLOOR = 0.35
SECONDS_AFTER_THE_FALL = 1.6
FRAMES_OF_THE_LONGEST_COMPARISON = 750
SECONDS_TO_LOOK_BACK_FOR_A_SLIDE = 0.5
# 0.5초에 이보다 길게(cm) 미끄러지면 문제로 적는다. 보통 바닥에서는 0.5초에 7cm를 넘지 않았다.
LONGEST_SLIDE_THAT_IS_FINE = 15.0
SECONDS_BEFORE_THE_FALL_TO_REPEAT = 1.2
SECONDS_AFTER_THE_FALL_TO_REPEAT = 0.4
TIMES_SLOWER = 4

HEIGHT_TO_LOOK_AT_ON_THE_PERSON = 0.9
DISTANCE_TO_THE_PERSON = 2.9
HEIGHT_TO_LOOK_AT_ON_THE_ROBOT = 0.66
DISTANCE_TO_THE_ROBOT = 2.6
HEIGHT_TO_LOOK_AT_IN_THE_REPETITION = 0.45
DISTANCE_IN_THE_REPETITION = 2.4
ELEVATION_IN_THE_REPETITION = -32.0
COLOR_OF_A_TRAIL = (0.86, 0.12, 0.12, 1.0)
RADIUS_OF_A_TRAIL = 0.012
HEIGHT_OF_A_TRAIL = 0.012
SECONDS_OF_THE_FIRST_CARD = 9.0
SECONDS_OF_A_MIDDLE_CARD = 7.0
SECONDS_OF_THE_LAST_CARD = 10.0

YELLOW_OF_A_LABEL = (150, 115, 20)

Color = tuple[int, int, int]


@dataclass(frozen=True)
class PlayedDance:
    """한 빠르기로 재생하는 춤. needed는 0.02초마다 드는 마찰이다."""

    name: str
    motion: MotionOfAPerson
    needed: numpy.ndarray


@dataclass(frozen=True)
class DanceOfTheRobot:
    """한 바닥에서 로봇이 춘 것. 넘어지지 않았으면 frame_of_the_fall은 -1이다."""

    name: str
    poses: numpy.ndarray
    slides: list[SlideOfAFoot]
    frame_of_the_fall: int

    def centimeters_slid_lately(self, frame: int) -> float:
        """그때까지 0.5초 동안 디딘 발이 미끄러진 거리."""
        first = frame - SECONDS_TO_LOOK_BACK_FOR_A_SLIDE / SECONDS_OF_ONE_ACTION
        return 100.0 * sum(slide.meters() for slide in self.slides if first < slide.frame <= frame)


@dataclass(frozen=True)
class Moment:
    """두 로봇을 그리는 한 순간. looks는 로봇마다 카메라가 보는 곳(x, y, 높이)과 거리다."""

    frame: int
    first_frame_of_the_trails: int
    looks: list[numpy.ndarray]
    words_on_the_right: str


@dataclass(frozen=True)
class WordsOfAScene:
    heading: str
    what_to_look_at: str


@dataclass(frozen=True)
class Panel:
    """영상의 반쪽 하나."""

    name: str
    picture: Image.Image
    words: str
    color: Color


def dance_at(motion: MotionOfAPerson, name: str, pictures_in_a_second: float) -> PlayedDance:
    evenly = at_even_times(replace(motion, seconds_of_a_frame=1.0 / pictures_in_a_second), FRAMES_IN_A_SECOND)
    needed = friction_needed(centers_of_mass_of_the_person(evenly), evenly.seconds_of_a_frame)
    return PlayedDance(name, evenly, needed)


def dance_of_the_robot(reference_file: Path, policy: TrackingPolicy, friction: float, name: str) -> DanceOfTheRobot:
    """밀지 않고 춘다. 넘어지면 조금 더 돌려, 쓰러지는 모습까지 남긴다."""
    reference = load_the_reference(reference_file)
    robot = G1ThatTracksAMotion(reference)
    give_the_soles_a_friction(robot.model, friction)
    robot.stand_at(0)
    poses = [robot.data.qpos.copy()]
    slides = []
    frame_of_the_fall = -1
    last_frame = reference.number_of_frames - 1
    while robot.frame < last_frame:
        standing = standing_feet_of(robot)
        robot.act(policy.action_for(robot.observation()))
        poses.append(robot.data.qpos.copy())
        slides += slides_since(standing, robot)
        if frame_of_the_fall < 0 and robot.has_fallen():
            frame_of_the_fall = robot.frame
            last_frame = min(last_frame, robot.frame + round(SECONDS_AFTER_THE_FALL / SECONDS_OF_ONE_ACTION))
    return DanceOfTheRobot(name, numpy.array(poses), slides, frame_of_the_fall)


def empty_picture(heading: str, what_to_look_at: str, words_on_the_right: str) -> Image.Image:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 10), heading, fill=WHITE, font=bold_font(28))
    pen.text((14, 52), what_to_look_at, fill=YELLOW, font=regular_font(22))
    pen.text((WIDTH_OF_THE_VIDEO - 14, 12), words_on_the_right, fill=LIGHT_GRAY, font=bold_font(28), anchor="ra")
    return picture


def left_edge_of(index: int) -> int:
    return index * (WIDTH_OF_A_PANEL + 2)


def put_the_panels(picture: Image.Image, panels: list[Panel]) -> None:
    pen = ImageDraw.Draw(picture)
    for index, panel in enumerate(panels):
        left = left_edge_of(index)
        picture.paste(panel.picture, (left, TOP_OF_THE_PANELS))
        top = TOP_OF_THE_PANELS + 8
        draw_a_filled_label(pen, (left + 8, top, left + 420, top + 36), panel.name, LESS_DARK, bold_font(22))
        box = (left + 8, TOP_OF_THE_LABELS, left + WIDTH_OF_A_PANEL - 8, TOP_OF_THE_LABELS + HEIGHT_OF_A_LABEL)
        draw_a_filled_label(pen, box, panel.words, panel.color, bold_font(25))


def height_on_the_chart(friction: float) -> float:
    share = min(friction / LARGEST_FRICTION_OF_THE_CHART, 1.0)
    return BOTTOM_OF_A_CHART - share * (BOTTOM_OF_A_CHART - TOP_OF_A_CHART)


def draw_the_chart(picture: Image.Image, index: int, needed: numpy.ndarray, frame: int, frames: int) -> None:
    """처음부터 지금까지 드는 마찰의 곡선. 0.8을 넘은 곳은 빨강이다."""
    pen = ImageDraw.Draw(picture)
    left, right = left_edge_of(index) + LEFT_OF_A_CHART, left_edge_of(index) + RIGHT_OF_A_CHART
    pen.rectangle((left, TOP_OF_A_CHART, right, BOTTOM_OF_A_CHART), fill=(33, 36, 42))
    limit = height_on_the_chart(FRICTION_OF_THE_HARDEST_SPORT)
    for dash in range(left, right, 14):
        pen.line((dash, limit, dash + 7, limit), fill=LIGHT_RED, width=2)
    pen.text((left - 8, limit), "0.8", fill=LIGHT_RED, font=bold_font(18), anchor="rm")
    pen.text((left - 8, BOTTOM_OF_A_CHART - 8), "0", fill=LIGHT_GRAY, font=regular_font(18), anchor="rm")
    width = (right - left) / frames
    for number in range(1, frame + 1):
        color = LIGHT_GREEN
        if needed[number] > FRICTION_OF_THE_HARDEST_SPORT:
            color = LIGHT_RED
        start = (left + (number - 1) * width, height_on_the_chart(needed[number - 1]))
        end = (left + number * width, height_on_the_chart(needed[number]))
        pen.line((start, end), fill=color, width=3)
    largest = needed[: frame + 1].max()
    words = f"춤에 드는 마찰   지금까지 가장 클 때 {largest:.2f}"
    pen.text((left_edge_of(index) + 14, TOP_OF_THE_WORDS), words, fill=WHITE, font=regular_font(21))


def words_about_the_person(dance: PlayedDance, frame: int) -> tuple[str, Color]:
    if dance.needed[: frame + 1].max() > FRICTION_OF_THE_HARDEST_SPORT:
        return "문제: 사람도 할 수 없는 움직임", RED
    if dance.needed.max() > FRICTION_OF_THE_HARDEST_SPORT:
        return "2배 빠르게 재생하는 중", BLUE
    return "정상: 사람이 할 수 있는 움직임", GREEN


def film_the_two_speeds(film: ExplainedVideo, painter: PainterOfTheTracking, dances: list[PlayedDance]) -> None:
    """오른쪽의 춤이 끝날 때까지 두 춤을 함께 보인다."""
    frames = min(len(dance.needed) for dance in dances)
    for number in range(int((frames - 1) / FRAMES_IN_A_SECOND * FRAMES_PER_SECOND)):
        seconds = number / FRAMES_PER_SECOND
        frame = round(seconds * FRAMES_IN_A_SECOND)
        panels = []
        for dance in dances:
            words, color = words_about_the_person(dance, frame)
            part = 100.0 * frame / (len(dance.needed) - 1)
            panels.append(Panel(f"{dance.name}, 춤의 {part:.0f}%", painter.person(dance.motion, frame), words, color))
        picture = empty_picture(
            "같은 춤을 두 빠르기로 재생", "볼 곳: 아래의 곡선이 빨간 점선(0.8)을 넘는가", f"{seconds:.1f}초"
        )
        put_the_panels(picture, panels)
        for index, dance in enumerate(dances):
            draw_the_chart(picture, index, dance.needed, frame, frames)
        film.add(numpy.asarray(picture))


def words_about_the_robot(dance: DanceOfTheRobot, frame: int) -> tuple[str, Color]:
    if 0 <= dance.frame_of_the_fall <= frame:
        return f"문제: {dance.frame_of_the_fall * SECONDS_OF_ONE_ACTION:.1f}초에 넘어짐", RED
    slid = dance.centimeters_slid_lately(frame)
    if slid > LONGEST_SLIDE_THAT_IS_FINE:
        return "문제: 디딘 발이 미끄러짐", RED
    if dance.frame_of_the_fall >= 0:
        return "춤을 따라 하는 중", BLUE
    return "정상: 디딘 발이 버티고, 서서 춤", GREEN


def draw_the_bar_of_the_slide(picture: Image.Image, index: int, centimeters: float) -> None:
    pen = ImageDraw.Draw(picture)
    left = left_edge_of(index)
    words = f"방금 0.5초 동안 디딘 발이 미끄러진 거리 {centimeters:.0f}cm"
    pen.text((left + 14, TOP_OF_THE_WORDS + 6), words, fill=WHITE, font=regular_font(23))
    start, end, top = left + 14, left + WIDTH_OF_A_PANEL - 14, TOP_OF_THE_WORDS + 52
    pen.rounded_rectangle((start, top, end, top + 34), radius=6, fill=(33, 36, 42))
    color = LIGHT_GREEN
    if centimeters > LONGEST_SLIDE_THAT_IS_FINE:
        color = LIGHT_RED
    length = min(centimeters / LONGEST_SLIDE_OF_THE_BAR, 1.0) * (end - start)
    pen.rounded_rectangle((start, top, start + max(length, 6.0), top + 34), radius=6, fill=color)


def draw_the_trails(painter: PainterOfTheTracking, dance: DanceOfTheRobot, moment: Moment) -> None:
    for slide in dance.slides:
        if moment.first_frame_of_the_trails < slide.frame <= moment.frame:
            start = numpy.array([slide.start[0], slide.start[1], HEIGHT_OF_A_TRAIL])
            end = numpy.array([slide.end[0], slide.end[1], HEIGHT_OF_A_TRAIL])
            painter.add_a_stick(start, end, COLOR_OF_A_TRAIL, RADIUS_OF_A_TRAIL)


def picture_of_the_robot(
    painter: PainterOfTheTracking, dance: DanceOfTheRobot, moment: Moment, looks_at: numpy.ndarray
) -> Image.Image:
    """로봇과, 발이 미끄러진 자국."""
    painter.look_at(looks_at, looks_at[2], looks_at[3])
    painter.start_with_the_robot(dance.poses[moment.frame])
    draw_the_trails(painter, dance, moment)
    return painter.finished_picture()


def film_two_robots(
    film: ExplainedVideo, painter: PainterOfTheTracking, words: WordsOfAScene, dances: list[DanceOfTheRobot]
) -> None:
    """두 로봇을 제 빠르기로 보인다. 짧은 쪽이 끝나면 멈춘다."""
    last_frame = min(len(dance.poses) for dance in dances) - 1
    for number in range(int(last_frame * SECONDS_OF_ONE_ACTION * FRAMES_PER_SECOND)):
        seconds = number / FRAMES_PER_SECOND
        frame = round(seconds / SECONDS_OF_ONE_ACTION)
        looks = []
        for dance in dances:
            place = dance.poses[frame]
            looks.append(numpy.array([place[0], place[1], HEIGHT_TO_LOOK_AT_ON_THE_ROBOT, DISTANCE_TO_THE_ROBOT]))
        first_frame_of_the_trails = frame - round(SECONDS_TO_LOOK_BACK_FOR_A_SLIDE / SECONDS_OF_ONE_ACTION)
        moment = Moment(frame, first_frame_of_the_trails, looks, f"{seconds:.1f}초")
        add_the_two_robots(film, painter, words, dances, moment)


def film_the_slide_again(
    film: ExplainedVideo, painter: PainterOfTheTracking, words: WordsOfAScene, dances: list[DanceOfTheRobot]
) -> None:
    """넘어지기 직전부터 4배 느리게. 카메라는 한곳에 두어, 발이 바닥에서 움직이는 것이 보이게 한다."""
    fall = max(dance.frame_of_the_fall for dance in dances)
    first = fall - round(SECONDS_BEFORE_THE_FALL_TO_REPEAT / SECONDS_OF_ONE_ACTION)
    last = min(fall + round(SECONDS_AFTER_THE_FALL_TO_REPEAT / SECONDS_OF_ONE_ACTION), len(dances[-1].poses) - 1)
    looks = []
    for dance in dances:
        middle = dance.poses[(first + fall) // 2]
        looks.append(
            numpy.array([middle[0], middle[1], HEIGHT_TO_LOOK_AT_IN_THE_REPETITION, DISTANCE_IN_THE_REPETITION])
        )
    elevation_before = painter.camera.elevation
    painter.camera.elevation = ELEVATION_IN_THE_REPETITION
    seconds_to_show = (last - first) * SECONDS_OF_ONE_ACTION * TIMES_SLOWER
    for number in range(int(seconds_to_show * FRAMES_PER_SECOND)):
        seconds = first * SECONDS_OF_ONE_ACTION + number / FRAMES_PER_SECOND / TIMES_SLOWER
        frame = round(seconds / SECONDS_OF_ONE_ACTION)
        moment = Moment(frame, first, looks, f"{TIMES_SLOWER}배 느리게  {seconds:.2f}초")
        add_the_two_robots(film, painter, words, dances, moment)
    painter.camera.elevation = elevation_before


def add_the_two_robots(
    film: ExplainedVideo,
    painter: PainterOfTheTracking,
    words: WordsOfAScene,
    dances: list[DanceOfTheRobot],
    moment: Moment,
) -> None:
    panels = []
    for dance, looks_at in zip(dances, moment.looks, strict=True):
        words_below, color = words_about_the_robot(dance, moment.frame)
        shown = picture_of_the_robot(painter, dance, moment, looks_at)
        panels.append(Panel(dance.name, shown, words_below, color))
    picture = empty_picture(words.heading, words.what_to_look_at, moment.words_on_the_right)
    put_the_panels(picture, panels)
    for index, dance in enumerate(dances):
        draw_the_bar_of_the_slide(picture, index, dance.centimeters_slid_lately(moment.frame))
    film.add(numpy.asarray(picture))


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇",
            LESS_DARK,
            "살사 춤을 배운 로봇이 왜 넘어졌는지 보입니다. 춤 파일에 빠르기가 2배로 잘못 적혀 있었습니다.",
        ),
        RowOfACard(
            "마찰", BLUE, "바닥이 발을 붙잡는 정도입니다. 춤에 드는 마찰이 바닥의 마찰보다 크면 발이 미끄러집니다."
        ),
        RowOfACard(
            "정상이면", GREEN, "춤에 드는 마찰이 0.8 아래이고(가장 힘찬 운동에도 0.8이면 됨), 로봇이 서서 춥니다."
        ),
        RowOfACard("문제이면", RED, "춤에 드는 마찰이 0.8을 넘고, 로봇의 발이 미끄러져 넘어집니다."),
    ]


def rows_of_the_second_card() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "2배 빠른 춤을 배운 로봇을 두 바닥에 세웁니다. 밀지 않습니다."),
        RowOfACard(
            "다른 점",
            BLUE,
            f"로봇도 정책도 같고 바닥만 다릅니다. 왼쪽은 보통 바닥(마찰 {FRICTION_OF_AN_ORDINARY_FLOOR}), "
            f"오른쪽은 미끄러운 바닥(마찰 {FRICTION_OF_A_SLIPPERY_FLOOR})입니다.",
        ),
        RowOfACard("볼 곳", YELLOW_OF_A_LABEL, "로봇의 발. 바닥의 빨간 줄이 디딘 발이 미끄러진 자국입니다."),
    ]


def rows_of_the_third_card() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "춤을 맞는 빠르기로 바로잡아, 같은 로봇에게 처음부터 다시 가르쳤습니다."),
        RowOfACard(
            "다른 점",
            BLUE,
            f"바닥은 둘 다 미끄러운 바닥(마찰 {FRICTION_OF_A_SLIPPERY_FLOOR})입니다. 왼쪽은 2배 빠른 춤을 배운 정책, "
            "오른쪽은 맞는 빠르기의 춤을 배운 정책입니다.",
        ),
        RowOfACard("볼 곳", YELLOW_OF_A_LABEL, "오른쪽 로봇이 미끄러운 바닥에서도 서서 추는가."),
    ]


def trials_of(table: Path, motion: str) -> dict[str, str]:
    """바닥과 몸을 바꾸고 밀면서 한 시험의 줄."""
    return rows_of_the_table(table, motion)[WHILE_PUSHED]


def row_about_the_new_policy(table: Path | None, motion: str) -> RowOfACard:
    if table is None:
        return RowOfACard("다음", BLUE, "바로잡은 춤을 처음부터 다시 가르치고, 같은 시험을 다시 합니다.")
    pushed = trials_of(table, motion)
    color = RED
    if pushed["passes"] == "통과":
        color = GREEN
    words = f"같은 시험에서 {pushed['trials']}번 가운데 {pushed['reached_the_end']}번 끝까지 췄습니다(기준 95번)."
    return RowOfACard("다시 배운 뒤", color, words)


def rows_of_the_last_card(dances: list[PlayedDance], arguments: argparse.Namespace) -> list[RowOfACard]:
    motion = arguments.motion.stem
    pushed = trials_of(arguments.table, motion)
    right_speed, wrong_speed = dances
    return [
        RowOfACard(
            "까닭",
            RED,
            f"2배 빠른 춤에는 마찰이 {wrong_speed.needed.max():.2f}까지 듭니다. "
            "사람도 출 수 없는 춤을 로봇에게 가르쳤습니다.",
        ),
        RowOfACard(
            "그 결과",
            RED,
            f"미끄러운 바닥에서 발이 미끄러졌습니다. 바닥을 바꾸고 밀면서 한 {pushed['trials']}번 가운데 "
            f"{pushed['reached_the_end']}번만 끝까지 했습니다(기준 95번).",
        ),
        RowOfACard(
            "고친 것",
            GREEN,
            f"실제로 찍은 빠르기(1초에 60장)로 바로잡으니, 드는 마찰이 {right_speed.needed.max():.2f}로 줄었습니다.",
        ),
        row_about_the_new_policy(arguments.table_at_the_right_speed, motion),
    ]


def dances_of_the_person(path: Path) -> list[PlayedDance]:
    person = read_the_motion(path)
    pictures_in_a_second = 1.0 / person.seconds_of_a_frame
    wrong = PICTURES_IN_A_SECOND_OF_THE_FILE
    return [
        dance_at(person, f"맞는 빠르기: 1초에 {pictures_in_a_second:.0f}장", pictures_in_a_second),
        dance_at(person, f"2배 빠름: 1초에 {wrong:.0f}장", wrong),
    ]


def film_the_two_floors(film: ExplainedVideo, painter: PainterOfTheTracking, motion: Path, policy: Path) -> None:
    """2부와 3부: 2배 빠른 춤을 배운 로봇을 두 바닥에서."""
    learned = load_the_policy(policy)
    ordinary, slippery = FRICTION_OF_AN_ORDINARY_FLOOR, FRICTION_OF_A_SLIPPERY_FLOOR
    robots = [
        dance_of_the_robot(motion, learned, ordinary, f"보통 바닥(마찰 {ordinary})"),
        dance_of_the_robot(motion, learned, slippery, f"미끄러운 바닥(마찰 {slippery})"),
    ]
    words = WordsOfAScene(
        "2배 빠른 춤을 배운 같은 로봇, 다른 바닥", "볼 곳: 오른쪽 로봇의 발. 빨간 줄이 발이 미끄러진 자국"
    )
    film.add(card("2배 빠른 춤을 배운 로봇", rows_of_the_second_card()), seconds=SECONDS_OF_A_MIDDLE_CARD)
    film_two_robots(film, painter, words, robots)
    film_the_slide_again(film, painter, words, robots)


def film_the_two_dances(film: ExplainedVideo, painter: PainterOfTheTracking, arguments: argparse.Namespace) -> None:
    """4부: 같은 미끄러운 바닥에서, 두 빠르기의 춤을 배운 두 정책을."""
    slippery = FRICTION_OF_A_SLIPPERY_FLOOR
    old = dance_of_the_robot(arguments.motion, load_the_policy(arguments.policy), slippery, "2배 빠른 춤을 배운 정책")
    policy = load_the_policy(arguments.policy_at_the_right_speed)
    new = dance_of_the_robot(arguments.motion_at_the_right_speed, policy, slippery, "맞는 빠르기의 춤을 배운 정책")
    words = WordsOfAScene(
        f"같은 미끄러운 바닥(마찰 {slippery}), 다른 춤", "볼 곳: 오른쪽 로봇이 미끄러운 바닥에서도 서서 추는가"
    )
    film.add(card("바로잡은 춤을 다시 배운 로봇", rows_of_the_third_card()), seconds=SECONDS_OF_A_MIDDLE_CARD)
    film_two_robots(film, painter, words, [stays_on_the_floor(old, len(new.poses)), new])


def stays_on_the_floor(dance: DanceOfTheRobot, frames: int) -> DanceOfTheRobot:
    """먼저 끝난 쪽은 마지막 자세로 두어, 다른 쪽의 춤을 더 볼 수 있게 한다."""
    missing = min(frames, FRAMES_OF_THE_LONGEST_COMPARISON) - len(dance.poses)
    if missing <= 0:
        return dance
    return replace(dance, poses=numpy.concatenate([dance.poses, dance.poses[-1:].repeat(missing, axis=0)]))


def read_the_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2배 빠른 춤이 왜 문제인지 보이는 영상을 만듭니다.")
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--motion-at-the-right-speed", type=Path)
    parser.add_argument("--policy-at-the-right-speed", type=Path)
    parser.add_argument("--table-at-the-right-speed", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = read_the_arguments()
    dances = dances_of_the_person(arguments.person)
    model = model_with_a_tiled_floor(WIDTH_OF_A_PANEL, HEIGHT_OF_A_PANEL)
    painter = PainterOfTheTracking(model, WIDTH_OF_A_PANEL, HEIGHT_OF_A_PANEL)
    film = ExplainedVideo(arguments.output)
    film.add(card("살사 춤을 배운 로봇은 왜 넘어졌나", rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    film_the_two_speeds(film, painter, dances)
    film_the_two_floors(film, painter, arguments.motion, arguments.policy)
    if arguments.policy_at_the_right_speed is not None:
        film_the_two_dances(film, painter, arguments)
    film.add(card("결과와 뜻", rows_of_the_last_card(dances, arguments)), seconds=SECONDS_OF_THE_LAST_CARD)
    painter.close()
    film.close()


if __name__ == "__main__":
    main()
