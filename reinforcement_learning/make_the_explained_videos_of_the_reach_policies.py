"""팔 뻗기의 정책을 다시 돌려, 설명이 들어간 영상을 만든다. 영상만 보고 정상과 문제를 알 수 있게 한다.

영상의 구성
  1. 첫 화면(6초): 무엇을 하는 영상인지, 정상이면, 문제이면, 볼 곳.
  2. 본 화면: 정책이 하나면 옆에서 본 장면과 위에서 본 장면, 여럿이면 정책마다 옆에서 본 장면.
     초록은 정상(목표에서 1.5cm 안), 빨강은 문제(목표 앞에서 멈춤), 파랑은 가는 중이다.
     목표 하나가 끝날 때마다 화면을 멈추고 결과를 보인다(닿으면 1초, 못 닿으면 3초).
  3. 마지막 화면(5초): 결과.
결과의 숫자는 적어 두지 않고 다시 돌린 값에서 쓴다.

실행: python make_the_explained_videos_of_the_reach_policies.py --list explained_videos_of_the_reach_policies.json
        --results ../results [--only <영상의 파일 이름의 일부>] [--output-folder <폴더>]
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy
from explained_video import (
    BLUE,
    DARK,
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
from PIL import Image, ImageDraw
from replay_of_a_reach_policy import (
    COLORS_OF_THE_STATES,
    HEIGHT_OF_A_VIEW,
    STATE_NORMAL,
    STATE_PROBLEM,
    WIDTH_OF_A_VIEW,
    ReplayOfAPolicy,
    ResultOfATarget,
    view_from_above,
    view_from_the_side,
)
from so101_reach_environment import CONTROL_STEPS_OF_ONE_EPISODE, NUMBER_OF_TARGETS_IN_ONE_EPISODE

HEIGHT_OF_THE_TOP_STRIP = 84
TOP_OF_THE_BOTTOM_STRIP = HEIGHT_OF_THE_TOP_STRIP + HEIGHT_OF_A_VIEW
SECONDS_TO_HOLD_A_SUCCESS = 1.0
SECONDS_TO_HOLD_A_MISS = 3.0
CRITERION_IN_CENTIMETERS = 1.5

BOX_OF_THE_STATE = (12, TOP_OF_THE_BOTTOM_STRIP + 10, 500, TOP_OF_THE_BOTTOM_STRIP + 80)
LEFT_EDGE_OF_THE_RESULTS = 520
WIDTH_OF_A_RESULT = 128
BOX_OF_THE_GRAPH = (960, TOP_OF_THE_BOTTOM_STRIP + 34, 1262, HEIGHT_OF_THE_VIDEO - 14)
LARGEST_DISTANCE_ON_THE_GRAPH = 30.0

COLUMNS_OF_THE_PANELS = 2
MOST_PANELS_IN_ONE_ROW = 2
WIDTH_OF_A_PANEL = WIDTH_OF_THE_VIDEO // COLUMNS_OF_THE_PANELS
HEIGHT_OF_THE_TITLE_OF_A_PANEL = 38
SIZE_OF_A_SMALL_VIEW = (373, 280)
# 위에서 본 장면에서 팔과 목표가 들어가는 가운데만 잘라 쓴다.
PART_OF_THE_VIEW_FROM_ABOVE = (80, 0, 560, 480)
SIZE_OF_THE_SMALL_PICTURE = (230, 230)


@dataclass(frozen=True)
class OnePolicy:
    """영상에 나오는 정책 하나: 화면에 적는 이름과, 정책이 있는 폴더(results 아래).

    motors를 적으면 정책이 배운 팔이 아니라, 그 파일(results 아래)의 모터를 단 팔에서 돌린다.
    """

    name: str
    folder: str
    motors: str = ""

    def replay(self, folder_of_the_results: Path) -> ReplayOfAPolicy:
        file_of_the_motors = None
        if self.motors:
            file_of_the_motors = folder_of_the_results / self.motors
        return ReplayOfAPolicy(folder_of_the_results / self.folder, file_of_the_motors)


@dataclass(frozen=True)
class VideoToMake:
    """목록 파일의 한 항목."""

    file: str
    heading: str
    what: str
    normal: str
    problem: str
    look_at: str
    conclusion: str
    episodes: list[int]
    policies: list[OnePolicy]


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기의 정책들로 설명이 들어간 영상을 만든다.")
    parser.add_argument("--list", type=Path, required=True, help="만들 영상의 목록(JSON)")
    parser.add_argument("--results", type=Path, required=True, help="저장소의 results 폴더(정책을 읽는 곳)")
    parser.add_argument("--only", default="", help="파일 이름에 이 글이 있는 영상만 만든다")
    parser.add_argument("--output-folder", type=Path, default=None, help="영상을 쓸 폴더. 없으면 results 폴더")
    return parser.parse_args()


def videos_in_the_list(file_of_the_list: Path) -> list[VideoToMake]:
    videos = []
    for item in json.loads(file_of_the_list.read_text(encoding="utf-8")):
        policies = [OnePolicy(**policy) for policy in item["policies"]]
        values = dict(item)
        values["policies"] = policies
        videos.append(VideoToMake(**values))
    return videos


def first_card(video: VideoToMake) -> numpy.ndarray:
    rows = [
        RowOfACard("무엇", LESS_DARK, video.what),
        RowOfACard("정상이면", GREEN, video.normal),
        RowOfACard("문제이면", RED, video.problem),
        RowOfACard("볼 곳", BLUE, video.look_at),
    ]
    return card(video.heading, rows)


def text_of_the_state(replay: ReplayOfAPolicy) -> str:
    distance = replay.distances[-1]
    if replay.state == STATE_NORMAL:
        return f"정상: 목표에 닿음 ({distance:.1f}cm)"
    if replay.state == STATE_PROBLEM:
        return f"문제: 멈춤, {distance:.1f}cm 남음"
    return f"가는 중: {distance:.1f}cm 남음"


def color_of_a_result(result: ResultOfATarget) -> tuple[int, int, int]:
    if result.is_success:
        return GREEN
    return RED


def text_of_a_result(result: ResultOfATarget) -> str:
    if result.is_success:
        return "닿음"
    return "못 닿음"


def draw_the_results(pen: ImageDraw.ImageDraw, replay: ReplayOfAPolicy) -> None:
    """이번 에피소드의 목표 셋의 결과를 상자 셋으로 보인다. 아직 하지 않은 목표는 회색이다."""
    top = TOP_OF_THE_BOTTOM_STRIP + 10
    for number in range(NUMBER_OF_TARGETS_IN_ONE_EPISODE):
        left = LEFT_EDGE_OF_THE_RESULTS + number * (WIDTH_OF_A_RESULT + 10)
        color = LESS_DARK
        text = "아직"
        distance = ""
        if number < len(replay.results):
            result = replay.results[number]
            color = color_of_a_result(result)
            text = text_of_a_result(result)
            distance = f"{result.distance_in_centimeters:.2f}cm"
        elif number == replay.number_of_the_target:
            color = BLUE
            text = "지금"
        pen.rounded_rectangle((left, top, left + WIDTH_OF_A_RESULT, HEIGHT_OF_THE_VIDEO - 12), radius=8, fill=color)
        middle = left + WIDTH_OF_A_RESULT / 2
        pen.text((middle, top + 24), f"목표 {number + 1}", fill=WHITE, font=regular_font(20), anchor="mm")
        pen.text((middle, top + 62), text, fill=WHITE, font=bold_font(27), anchor="mm")
        pen.text((middle, top + 102), distance, fill=WHITE, font=regular_font(22), anchor="mm")


def draw_the_graph_of_the_distance(pen: ImageDraw.ImageDraw, replay: ReplayOfAPolicy) -> None:
    """시간에 따른 목표까지의 거리. 초록 띠가 성공의 기준(1.5cm) 안이다."""
    left, top, right, bottom = BOX_OF_THE_GRAPH
    pen.text((left, top - 27), "목표까지의 거리 (초록 띠에 들어가면 정상)", fill=LIGHT_GRAY, font=regular_font(16))
    pen.rectangle(BOX_OF_THE_GRAPH, fill=LESS_DARK)
    height = bottom - top
    top_of_the_band = bottom - height * CRITERION_IN_CENTIMETERS / LARGEST_DISTANCE_ON_THE_GRAPH - 2
    pen.rectangle((left, top_of_the_band, right, bottom), fill=GREEN)
    points = []
    for step, distance in enumerate(replay.distances):
        across = left + (right - left) * step / CONTROL_STEPS_OF_ONE_EPISODE
        shown = min(distance, LARGEST_DISTANCE_ON_THE_GRAPH)
        points.append((across, bottom - 2 - (height - 4) * shown / LARGEST_DISTANCE_ON_THE_GRAPH))
    if len(points) > 1:
        pen.line(points, fill=YELLOW, width=3)
    pen.text((left + 4, top + 2), f"{LARGEST_DISTANCE_ON_THE_GRAPH:.0f}cm", fill=LIGHT_GRAY, font=regular_font(14))


def frame_with_the_top_strip(video: VideoToMake, episode_and_target: str) -> Image.Image:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), video.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + video.look_at, fill=YELLOW, font=regular_font(21))
    pen.text((WIDTH_OF_THE_VIDEO - 14, 12), episode_and_target, fill=LIGHT_GRAY, font=regular_font(20), anchor="ra")
    return picture


def line_of_the_time(video: VideoToMake, number_of_the_episode: int, replay: ReplayOfAPolicy) -> str:
    text = f"목표 {replay.number_of_the_target + 1}/{NUMBER_OF_TARGETS_IN_ONE_EPISODE}"
    if len(video.episodes) > 1:
        text = f"에피소드 {number_of_the_episode} · " + text
    return text


def frame_of_one_policy(video: VideoToMake, number_of_the_episode: int, replay: ReplayOfAPolicy) -> numpy.ndarray:
    """정책 하나의 화면: 왼쪽은 옆에서, 오른쪽은 위에서 본 장면이고, 아래에 판정, 결과, 거리의 그래프가 있다."""
    picture = frame_with_the_top_strip(video, line_of_the_time(video, number_of_the_episode, replay))
    picture.paste(replay.picture(view_from_the_side()), (0, HEIGHT_OF_THE_TOP_STRIP))
    picture.paste(replay.picture(view_from_above()), (WIDTH_OF_A_VIEW, HEIGHT_OF_THE_TOP_STRIP))
    pen = ImageDraw.Draw(picture)
    for left, text in ((8, "옆에서 봄"), (WIDTH_OF_A_VIEW + 8, "위에서 내려다봄")):
        box = (left, HEIGHT_OF_THE_TOP_STRIP + 8, left + 150, HEIGHT_OF_THE_TOP_STRIP + 38)
        draw_a_filled_label(pen, box, text, LESS_DARK, regular_font(18))
    color = COLORS_OF_THE_STATES[replay.state]
    draw_a_filled_label(pen, BOX_OF_THE_STATE, text_of_the_state(replay), color, bold_font(30))
    if replay.state == STATE_PROBLEM:
        reason = replay.what_is_seen()
        pen.text((16, TOP_OF_THE_BOTTOM_STRIP + 96), reason, fill=WHITE, font=bold_font(24))
    draw_the_results(pen, replay)
    draw_the_graph_of_the_distance(pen, replay)
    return numpy.asarray(picture)


def frame_of_several_policies(
    video: VideoToMake, number_of_the_episode: int, replays: list[ReplayOfAPolicy]
) -> numpy.ndarray:
    """정책 둘이나 넷의 화면: 정책마다 이름, 옆에서 본 장면, 지금의 판정, 목표마다의 결과."""
    picture = frame_with_the_top_strip(video, line_of_the_time(video, number_of_the_episode, replays[0]))
    pen = ImageDraw.Draw(picture)
    size = SIZE_OF_A_SMALL_VIEW
    if len(replays) <= MOST_PANELS_IN_ONE_ROW:
        size = (WIDTH_OF_A_VIEW - 8, HEIGHT_OF_A_VIEW - 6)
    width_of_the_view, height_of_the_view = size
    height_of_a_panel = (HEIGHT_OF_THE_VIDEO - HEIGHT_OF_THE_TOP_STRIP) // 2
    for index, replay in enumerate(replays):
        left = (index % COLUMNS_OF_THE_PANELS) * WIDTH_OF_A_PANEL + 4
        top = HEIGHT_OF_THE_TOP_STRIP + (index // COLUMNS_OF_THE_PANELS) * height_of_a_panel
        name = video.policies[index].name
        pen.text((left + 6, top + 4), name, fill=WHITE, font=bold_font(22))
        view = view_with_the_one_from_above(replay).resize((width_of_the_view, height_of_the_view))
        picture.paste(view, (left, top + HEIGHT_OF_THE_TITLE_OF_A_PANEL))
        if len(replays) <= MOST_PANELS_IN_ONE_ROW:
            draw_the_judgment_below(pen, replay, left, top + HEIGHT_OF_THE_TITLE_OF_A_PANEL + height_of_the_view + 8)
        else:
            draw_the_judgment_beside(pen, replay, left + width_of_the_view + 8, top + HEIGHT_OF_THE_TITLE_OF_A_PANEL)
    return numpy.asarray(picture)


def view_with_the_one_from_above(replay: ReplayOfAPolicy) -> Image.Image:
    """옆에서 본 장면의 오른쪽 아래에 위에서 본 장면을 작게 넣는다.

    옆에서만 보면 목표가 손끝의 앞이나 뒤로 떨어져 있어도 닿은 것처럼 보인다.
    """
    view = replay.picture(view_from_the_side())
    small = replay.picture(view_from_above()).crop(PART_OF_THE_VIEW_FROM_ABOVE).resize(SIZE_OF_THE_SMALL_PICTURE)
    left = WIDTH_OF_A_VIEW - SIZE_OF_THE_SMALL_PICTURE[0]
    top = HEIGHT_OF_A_VIEW - SIZE_OF_THE_SMALL_PICTURE[1]
    view.paste(small, (left, top))
    pen = ImageDraw.Draw(view)
    pen.rectangle((left, top, WIDTH_OF_A_VIEW - 1, HEIGHT_OF_A_VIEW - 1), outline=DARK, width=3)
    draw_a_filled_label(pen, (left, top, left + 78, top + 26), "위에서", LESS_DARK, regular_font(17))
    return view


def draw_the_judgment_below(pen: ImageDraw.ImageDraw, replay: ReplayOfAPolicy, left: int, top: int) -> None:
    color = COLORS_OF_THE_STATES[replay.state]
    draw_a_filled_label(pen, (left, top, left + 626, top + 48), text_of_the_state(replay), color, bold_font(27))
    for number, result in enumerate(replay.results):
        box = (left + number * 210, top + 54, left + number * 210 + 204, top + 92)
        text = f"목표 {number + 1} {text_of_a_result(result)} {result.distance_in_centimeters:.1f}cm"
        draw_a_filled_label(pen, box, text, color_of_a_result(result), bold_font(18))


def draw_the_judgment_beside(pen: ImageDraw.ImageDraw, replay: ReplayOfAPolicy, left: int, top: int) -> None:
    color = COLORS_OF_THE_STATES[replay.state]
    pen.rounded_rectangle((left, top, left + 244, top + 88), radius=8, fill=color)
    pen.text((left + 122, top + 28), replay.state, fill=WHITE, font=bold_font(28), anchor="mm")
    distance = f"{replay.distances[-1]:.1f}cm 남음"
    pen.text((left + 122, top + 65), distance, fill=WHITE, font=regular_font(22), anchor="mm")
    for number, result in enumerate(replay.results):
        box = (left, top + 98 + number * 48, left + 244, top + 138 + number * 48)
        text = f"목표 {number + 1} {text_of_a_result(result)} {result.distance_in_centimeters:.1f}cm"
        draw_a_filled_label(pen, box, text, color_of_a_result(result), bold_font(20))


def rows_of_the_last_card(video: VideoToMake, results: list[list[ResultOfATarget]]) -> list[RowOfACard]:
    """정책마다 닿은 목표의 수와 못 닿은 목표. 정책이 하나면 못 닿은 목표의 까닭도 적는다."""
    rows = []
    for policy, results_of_the_policy in zip(video.policies, results, strict=True):
        misses = []
        for number, result in enumerate(results_of_the_policy):
            if not result.is_success:
                number_in_the_episode = number % NUMBER_OF_TARGETS_IN_ONE_EPISODE + 1
                text = f"목표 {number_in_the_episode}: {result.distance_in_centimeters:.2f}cm 남음"
                if len(video.policies) == 1:
                    text += f"({result.what_was_seen})"
                misses.append(text)
        reached = len(results_of_the_policy) - len(misses)
        text = f"목표 {len(results_of_the_policy)}개 가운데 {reached}개에 닿음"
        if len(video.policies) > 1:
            text = f"{policy.name}: " + text
        if misses:
            rows.append(RowOfACard("문제", RED, text + ". " + ", ".join(misses) + "."))
        else:
            rows.append(RowOfACard("정상", GREEN, text + "."))
    rows.append(RowOfACard("뜻", BLUE, video.conclusion))
    return rows


def play_one_episode(
    film: ExplainedVideo, video: VideoToMake, number_of_the_episode: int, replays: list[ReplayOfAPolicy]
) -> None:
    for replay in replays:
        replay.start_the_episode(number_of_the_episode)
    while not replays[0].episode_is_over:
        for replay in replays:
            replay.step()
        if len(replays) == 1:
            picture = frame_of_one_policy(video, number_of_the_episode, replays[0])
        else:
            picture = frame_of_several_policies(video, number_of_the_episode, replays)
        film.add(picture)
        if replays[0].target_is_over:
            seconds = SECONDS_TO_HOLD_A_SUCCESS
            for replay in replays:
                if not replay.results[-1].is_success:
                    seconds = SECONDS_TO_HOLD_A_MISS
            film.add(picture, seconds)


def make_one_video(video: VideoToMake, folder_of_the_results: Path, folder_of_the_output: Path) -> None:
    file_of_the_video = folder_of_the_output / video.file
    file_of_the_video.parent.mkdir(parents=True, exist_ok=True)
    replays = [policy.replay(folder_of_the_results) for policy in video.policies]
    film = ExplainedVideo(file_of_the_video)
    film.add(first_card(video), SECONDS_OF_THE_FIRST_CARD)
    results: list[list[ResultOfATarget]] = [[] for _ in replays]
    for number_of_the_episode in video.episodes:
        play_one_episode(film, video, number_of_the_episode, replays)
        for index, replay in enumerate(replays):
            results[index].extend(replay.results)
    film.add(card("결과: " + video.heading, rows_of_the_last_card(video, results)), SECONDS_OF_THE_LAST_CARD)
    film.close()
    for policy, results_of_the_policy in zip(video.policies, results, strict=True):
        distances = [f"{result.distance_in_centimeters:.2f}" for result in results_of_the_policy]
        print(f"  {policy.name}: 끝의 거리(cm) " + " ".join(distances))
    for replay in replays:
        replay.close()


def main() -> None:
    arguments = parsed_arguments()
    folder_of_the_output = arguments.output_folder
    if folder_of_the_output is None:
        folder_of_the_output = arguments.results
    for video in videos_in_the_list(arguments.list):
        if arguments.only in video.file:
            make_one_video(video, arguments.results, folder_of_the_output)


if __name__ == "__main__":
    main()
