"""팔 뻗기 정책을 다시 실행해, 설명이 들어간 영상을 만든다. 영상만 보고도 정상과 문제를 구분할 수 있게 한다.

영상의 구성
  1. 첫 화면(6초): 무엇을 하는 영상인지, 정상이면 어떻게 보이는지, 문제이면 어떻게 보이는지, 어디를 봐야 하는지.
  2. 본 화면: 정책이 하나이면 옆에서 본 장면과 위에서 본 장면, 여러 개이면 정책마다 옆에서 본 장면.
     초록은 정상(목표에서 1.5cm 안), 빨강은 문제(목표 앞에서 멈춤), 파랑은 가는 중이다.
     목표 하나가 끝날 때마다 화면을 멈추고 결과를 보여 준다(닿으면 1초, 닿지 못하면 3초).
  3. 마지막 화면(5초): 결과.
결과의 숫자는 미리 적어 두지 않고, 다시 실행해서 나온 값을 쓴다.

실행: python render_reach_policy_videos.py --list explained_videos_of_the_reach_policies.json
        --results ../results [--only <영상의 파일 이름의 일부>] [--output-directory <폴더>]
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
from reach_policy_replay import (
    STATE_COLORS,
    STATE_NORMAL,
    STATE_PROBLEM,
    VIEW_HEIGHT_PX,
    VIEW_WIDTH_PX,
    PolicyReplay,
    ReplayTargetResult,
    make_side_view,
    make_top_view,
)
from so101_reach_environment import CONTROL_STEPS_PER_EPISODE, NUMBER_OF_TARGETS_IN_ONE_EPISODE

TOP_STRIP_HEIGHT_PX = 84
BOTTOM_STRIP_TOP_PX = TOP_STRIP_HEIGHT_PX + VIEW_HEIGHT_PX
SUCCESS_HOLD_DURATION_S = 1.0
MISS_HOLD_DURATION_S = 3.0
SUCCESS_THRESHOLD_CM = 1.5

STATE_BOX = (12, BOTTOM_STRIP_TOP_PX + 10, 500, BOTTOM_STRIP_TOP_PX + 80)
RESULTS_LEFT_PX = 520
RESULT_WIDTH_PX = 128
GRAPH_BOX = (960, BOTTOM_STRIP_TOP_PX + 34, 1262, HEIGHT_OF_THE_VIDEO - 14)
MAX_GRAPH_DISTANCE_CM = 30.0

PANEL_COLUMNS = 2
MAX_PANELS_PER_ROW = 2
PANEL_WIDTH_PX = WIDTH_OF_THE_VIDEO // PANEL_COLUMNS
PANEL_TITLE_HEIGHT_PX = 38
SMALL_VIEW_SIZE_PX = (373, 280)
# 위에서 본 장면에서 팔과 목표가 있는 가운데 부분만 잘라 쓴다.
TOP_VIEW_CROP_BOX = (80, 0, 560, 480)
SMALL_IMAGE_SIZE_PX = (230, 230)


@dataclass(frozen=True)
class PolicyEntry:
    """영상에 나오는 정책 하나: 화면에 적는 이름과, 정책이 있는 폴더(results 아래).

    motors를 적으면 정책을 학습한 팔이 아니라, 그 파일(results 아래)의 모터 값을 적용한 팔에서 실행한다.
    """

    name: str
    directory: str
    motors: str = ""

    def replay(self, results_directory: Path) -> PolicyReplay:
        motor_file = None
        if self.motors:
            motor_file = results_directory / self.motors
        return PolicyReplay(results_directory / self.directory, motor_file)


@dataclass(frozen=True)
class VideoDescription:
    """목록 파일의 한 항목."""

    file: str
    heading: str
    description: str
    normal: str
    problem: str
    focus: str
    conclusion: str
    episodes: list[int]
    policies: list[PolicyEntry]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="팔 뻗기의 정책들로 설명이 들어간 영상을 만든다.")
    parser.add_argument("--list", type=Path, required=True, help="만들 영상의 목록(JSON)")
    parser.add_argument("--results", type=Path, required=True, help="저장소의 results 폴더(정책을 읽는 곳)")
    parser.add_argument("--only", default="", help="파일 이름에 이 글이 있는 영상만 만든다")
    parser.add_argument("--output-directory", type=Path, default=None, help="영상을 쓸 폴더. 없으면 results 폴더")
    return parser.parse_args()


def read_video_list(video_list_file: Path) -> list[VideoDescription]:
    videos = []
    for item in json.loads(video_list_file.read_text(encoding="utf-8")):
        policies = [PolicyEntry(**policy) for policy in item["policies"]]
        values = dict(item)
        values["policies"] = policies
        videos.append(VideoDescription(**values))
    return videos


def make_first_card(video: VideoDescription) -> numpy.ndarray:
    rows = [
        RowOfACard("무엇", LESS_DARK, video.description),
        RowOfACard("정상이면", GREEN, video.normal),
        RowOfACard("문제이면", RED, video.problem),
        RowOfACard("볼 곳", BLUE, video.focus),
    ]
    return card(video.heading, rows)


def format_state(replay: PolicyReplay) -> str:
    distance = replay.distances[-1]
    if replay.state == STATE_NORMAL:
        return f"정상: 목표에 도착함 ({distance:.1f}cm)"
    if replay.state == STATE_PROBLEM:
        return f"문제: 멈춤, {distance:.1f}cm 떨어짐"
    return f"가는 중: {distance:.1f}cm 떨어짐"


def choose_result_color(result: ReplayTargetResult) -> tuple[int, int, int]:
    if result.is_success:
        return GREEN
    return RED


def format_result(result: ReplayTargetResult) -> str:
    if result.is_success:
        return "도착함"
    return "도착하지 못함"


def draw_results(pen: ImageDraw.ImageDraw, replay: PolicyReplay) -> None:
    """이번 에피소드의 목표 3개의 결과를 상자 3개로 보여 준다. 아직 시작하지 않은 목표는 회색이다."""
    top = BOTTOM_STRIP_TOP_PX + 10
    for target_index in range(NUMBER_OF_TARGETS_IN_ONE_EPISODE):
        left = RESULTS_LEFT_PX + target_index * (RESULT_WIDTH_PX + 10)
        color = LESS_DARK
        text = "대기"
        distance = ""
        if target_index < len(replay.results):
            result = replay.results[target_index]
            color = choose_result_color(result)
            text = format_result(result)
            distance = f"{result.distance_cm:.2f}cm"
        elif target_index == replay.target_index:
            color = BLUE
            text = "진행 중"
        pen.rounded_rectangle((left, top, left + RESULT_WIDTH_PX, HEIGHT_OF_THE_VIDEO - 12), radius=8, fill=color)
        center_px = left + RESULT_WIDTH_PX / 2
        pen.text((center_px, top + 24), f"목표 {target_index + 1}", fill=WHITE, font=regular_font(20), anchor="mm")
        pen.text((center_px, top + 62), text, fill=WHITE, font=bold_font(27), anchor="mm")
        pen.text((center_px, top + 102), distance, fill=WHITE, font=regular_font(22), anchor="mm")


def draw_distance_graph(pen: ImageDraw.ImageDraw, replay: PolicyReplay) -> None:
    """시간에 따른 목표까지의 거리. 초록 띠가 합격 기준(1.5cm) 안이다."""
    left, top, right, bottom = GRAPH_BOX
    pen.text((left, top - 27), "목표까지의 거리 (초록 띠에 들어가면 정상)", fill=LIGHT_GRAY, font=regular_font(16))
    pen.rectangle(GRAPH_BOX, fill=LESS_DARK)
    height = bottom - top
    band_top_px = bottom - height * SUCCESS_THRESHOLD_CM / MAX_GRAPH_DISTANCE_CM - 2
    pen.rectangle((left, band_top_px, right, bottom), fill=GREEN)
    points = []
    for step, distance in enumerate(replay.distances):
        across = left + (right - left) * step / CONTROL_STEPS_PER_EPISODE
        shown = min(distance, MAX_GRAPH_DISTANCE_CM)
        points.append((across, bottom - 2 - (height - 4) * shown / MAX_GRAPH_DISTANCE_CM))
    if len(points) > 1:
        pen.line(points, fill=YELLOW, width=3)
    pen.text((left + 4, top + 2), f"{MAX_GRAPH_DISTANCE_CM:.0f}cm", fill=LIGHT_GRAY, font=regular_font(14))


def make_frame_with_top_strip(video: VideoDescription, episode_and_target: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(image)
    pen.text((14, 8), video.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + video.focus, fill=YELLOW, font=regular_font(21))
    pen.text((WIDTH_OF_THE_VIDEO - 14, 12), episode_and_target, fill=LIGHT_GRAY, font=regular_font(20), anchor="ra")
    return image


def format_time_line(video: VideoDescription, episode_index: int, replay: PolicyReplay) -> str:
    text = f"목표 {replay.target_index + 1}/{NUMBER_OF_TARGETS_IN_ONE_EPISODE}"
    if len(video.episodes) > 1:
        text = f"에피소드 {episode_index} · " + text
    return text


def draw_single_policy_frame(video: VideoDescription, episode_index: int, replay: PolicyReplay) -> numpy.ndarray:
    """정책 하나의 화면: 왼쪽은 옆에서, 오른쪽은 위에서 본 장면이고, 아래에 판정, 결과, 거리의 그래프가 있다."""
    image = make_frame_with_top_strip(video, format_time_line(video, episode_index, replay))
    image.paste(replay.render_image(make_side_view()), (0, TOP_STRIP_HEIGHT_PX))
    image.paste(replay.render_image(make_top_view()), (VIEW_WIDTH_PX, TOP_STRIP_HEIGHT_PX))
    pen = ImageDraw.Draw(image)
    for left, text in ((8, "옆에서 본 화면"), (VIEW_WIDTH_PX + 8, "위에서 본 화면")):
        box = (left, TOP_STRIP_HEIGHT_PX + 8, left + 150, TOP_STRIP_HEIGHT_PX + 38)
        draw_a_filled_label(pen, box, text, LESS_DARK, regular_font(18))
    color = STATE_COLORS[replay.state]
    draw_a_filled_label(pen, STATE_BOX, format_state(replay), color, bold_font(30))
    if replay.state == STATE_PROBLEM:
        reason = replay.get_view_state()
        pen.text((16, BOTTOM_STRIP_TOP_PX + 96), reason, fill=WHITE, font=bold_font(24))
    draw_results(pen, replay)
    draw_distance_graph(pen, replay)
    return numpy.asarray(image)


def draw_multiple_policy_frame(
    video: VideoDescription, episode_index: int, replays: list[PolicyReplay]
) -> numpy.ndarray:
    """정책이 2개나 4개일 때의 화면: 정책마다 이름, 옆에서 본 장면, 지금의 판정, 목표마다의 결과."""
    image = make_frame_with_top_strip(video, format_time_line(video, episode_index, replays[0]))
    pen = ImageDraw.Draw(image)
    size = SMALL_VIEW_SIZE_PX
    if len(replays) <= MAX_PANELS_PER_ROW:
        size = (VIEW_WIDTH_PX - 8, VIEW_HEIGHT_PX - 6)
    view_width_px, view_height_px = size
    panel_height_px = (HEIGHT_OF_THE_VIDEO - TOP_STRIP_HEIGHT_PX) // 2
    for index, replay in enumerate(replays):
        left = (index % PANEL_COLUMNS) * PANEL_WIDTH_PX + 4
        top = TOP_STRIP_HEIGHT_PX + (index // PANEL_COLUMNS) * panel_height_px
        name = video.policies[index].name
        pen.text((left + 6, top + 4), name, fill=WHITE, font=bold_font(22))
        view = combine_views(replay).resize((view_width_px, view_height_px))
        image.paste(view, (left, top + PANEL_TITLE_HEIGHT_PX))
        if len(replays) <= MAX_PANELS_PER_ROW:
            draw_verdict_below(pen, replay, left, top + PANEL_TITLE_HEIGHT_PX + view_height_px + 8)
        else:
            draw_verdict_beside(pen, replay, left + view_width_px + 8, top + PANEL_TITLE_HEIGHT_PX)
    return numpy.asarray(image)


def combine_views(replay: PolicyReplay) -> Image.Image:
    """옆에서 본 장면의 오른쪽 아래에 위에서 본 장면을 작게 넣는다.

    옆에서만 보면 목표가 손끝의 앞이나 뒤로 떨어져 있어도 닿은 것처럼 보이기 때문이다.
    """
    view = replay.render_image(make_side_view())
    small = replay.render_image(make_top_view()).crop(TOP_VIEW_CROP_BOX).resize(SMALL_IMAGE_SIZE_PX)
    left = VIEW_WIDTH_PX - SMALL_IMAGE_SIZE_PX[0]
    top = VIEW_HEIGHT_PX - SMALL_IMAGE_SIZE_PX[1]
    view.paste(small, (left, top))
    pen = ImageDraw.Draw(view)
    pen.rectangle((left, top, VIEW_WIDTH_PX - 1, VIEW_HEIGHT_PX - 1), outline=DARK, width=3)
    draw_a_filled_label(pen, (left, top, left + 78, top + 26), "위에서", LESS_DARK, regular_font(17))
    return view


def draw_verdict_below(pen: ImageDraw.ImageDraw, replay: PolicyReplay, left: int, top: int) -> None:
    color = STATE_COLORS[replay.state]
    draw_a_filled_label(pen, (left, top, left + 626, top + 48), format_state(replay), color, bold_font(27))
    for target_index, result in enumerate(replay.results):
        box = (left + target_index * 210, top + 54, left + target_index * 210 + 204, top + 92)
        text = f"목표 {target_index + 1}: {result.distance_cm:.1f}cm 떨어짐"
        draw_a_filled_label(pen, box, text, choose_result_color(result), bold_font(18))


def draw_verdict_beside(pen: ImageDraw.ImageDraw, replay: PolicyReplay, left: int, top: int) -> None:
    color = STATE_COLORS[replay.state]
    pen.rounded_rectangle((left, top, left + 244, top + 88), radius=8, fill=color)
    pen.text((left + 122, top + 28), replay.state, fill=WHITE, font=bold_font(28), anchor="mm")
    distance = f"{replay.distances[-1]:.1f}cm 떨어짐"
    pen.text((left + 122, top + 65), distance, fill=WHITE, font=regular_font(22), anchor="mm")
    for target_index, result in enumerate(replay.results):
        box = (left, top + 98 + target_index * 48, left + 244, top + 138 + target_index * 48)
        text = f"목표 {target_index + 1}: {result.distance_cm:.1f}cm 떨어짐"
        draw_a_filled_label(pen, box, text, choose_result_color(result), bold_font(20))


def make_last_card_rows(video: VideoDescription, results: list[list[ReplayTargetResult]]) -> list[RowOfACard]:
    """정책마다 도착한 목표의 수와 도착하지 못한 목표. 정책이 하나이면 도착하지 못한 이유도 적는다."""
    rows = []
    for policy, policy_results in zip(video.policies, results, strict=True):
        large_misses = []
        for target_index, result in enumerate(policy_results):
            if not result.is_success:
                target_number = target_index % NUMBER_OF_TARGETS_IN_ONE_EPISODE + 1
                text = f"목표 {target_number}: {result.distance_cm:.2f}cm 떨어짐"
                if len(video.policies) == 1:
                    text += f"({result.previous_view_states})"
                large_misses.append(text)
        reached = len(policy_results) - len(large_misses)
        text = f"목표 {len(policy_results)}개 가운데 {reached}개에 도착함"
        if len(video.policies) > 1:
            text = f"{policy.name}: " + text
        if large_misses:
            rows.append(RowOfACard("문제", RED, text + ". " + ", ".join(large_misses) + "."))
        else:
            rows.append(RowOfACard("정상", GREEN, text + "."))
    rows.append(RowOfACard("뜻", BLUE, video.conclusion))
    return rows


def play_episode(
    video_writer: ExplainedVideo, video: VideoDescription, episode_index: int, replays: list[PolicyReplay]
) -> None:
    for replay in replays:
        replay.start_episode(episode_index)
    while not replays[0].episode_is_over:
        for replay in replays:
            replay.step()
        if len(replays) == 1:
            image = draw_single_policy_frame(video, episode_index, replays[0])
        else:
            image = draw_multiple_policy_frame(video, episode_index, replays)
        video_writer.add(image)
        if replays[0].target_is_over:
            duration_s = SUCCESS_HOLD_DURATION_S
            for replay in replays:
                if not replay.results[-1].is_success:
                    duration_s = MISS_HOLD_DURATION_S
            video_writer.add(image, duration_s)


def render_video(video: VideoDescription, results_directory: Path, output_directory: Path) -> None:
    video_file = output_directory / video.file
    video_file.parent.mkdir(parents=True, exist_ok=True)
    replays = [policy.replay(results_directory) for policy in video.policies]
    video_writer = ExplainedVideo(video_file)
    video_writer.add(make_first_card(video), SECONDS_OF_THE_FIRST_CARD)
    results: list[list[ReplayTargetResult]] = [[] for _ in replays]
    for episode_index in video.episodes:
        play_episode(video_writer, video, episode_index, replays)
        for index, replay in enumerate(replays):
            results[index].extend(replay.results)
    video_writer.add(card("결과: " + video.heading, make_last_card_rows(video, results)), SECONDS_OF_THE_LAST_CARD)
    video_writer.close()
    for policy, policy_results in zip(video.policies, results, strict=True):
        distances = [f"{result.distance_cm:.2f}" for result in policy_results]
        print(f"  {policy.name}: 마지막 거리(cm) " + " ".join(distances))
    for replay in replays:
        replay.close()


def main() -> None:
    arguments = parse_arguments()
    output_directory = arguments.output_directory
    if output_directory is None:
        output_directory = arguments.results
    for video in read_video_list(arguments.list):
        if arguments.only in video.file:
            render_video(video, arguments.results, output_directory)


if __name__ == "__main__":
    main()
