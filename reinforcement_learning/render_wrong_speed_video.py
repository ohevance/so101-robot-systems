"""살사 춤을 학습한 로봇이 왜 넘어졌는지 보여 주는 영상을 만든다.

1부: 같은 춤을 두 속도로 재생한다. 왼쪽은 실제로 찍은 속도(1초에 60프레임), 오른쪽은 파일에 적혀 있던 속도(1초에
120프레임)다.
     아래의 곡선은 사람의 무게중심이 그렇게 움직이는 데 필요한 마찰 계수다.
2부: 2배 빠른 춤을 학습한 로봇을 보통 바닥과 미끄러운 바닥에 세운다. 밀지 않는다. 로봇과 정책은 같고 바닥만 다르다.
3부: 발이 미끄러지는 순간을 4배 느리게 다시 보여 준다. 카메라는 움직이지 않는다.
4부: 맞는 속도의 춤을 학습한 정책(--right-speed-policy)을 주면, 같은 미끄러운 바닥에서 두 로봇을 비교한다.

실행: python render_wrong_speed_video.py --human-motion 61_01.bvh --motion <2배 빠른 동작.npz> --policy <그 정책.npz>
      --results-table <tracking_of_the_motions.csv> --output <영상.mp4> [--right-speed-motion <속도를 바로잡은
      동작.npz> --right-speed-policy <그 정책.npz> --right-speed-results-table <tracking_of_the_motions.csv>]
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from check_recording_frame_rate import HARDEST_SPORT_FRICTION, compute_human_center_of_mass_m
from evaluate_tracking_policies import DISTURBED_CONDITION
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
from foot_slip import FootSlip, compute_foot_slips, find_stance_feet, set_sole_friction
from footstep_retargeting import FRAME_RATE_HZ, resample_motion
from g1_tracking_policy import TrackingPolicy, load_policy
from g1_tracking_simulation import CONTROL_PERIOD_S, G1TrackingSimulation, load_reference_motion
from motion_capture_file import HumanMotion, read_motion_file
from PIL import Image, ImageDraw
from render_tracking_video import (
    TrackingRenderer,
    load_summary_rows,
    make_model_with_tiled_floor,
)
from required_friction import compute_required_friction

VIDEO_HEIGHT = 720
PANEL_WIDTH = 639
PANEL_HEIGHT = 400
PANEL_TOP = 92
LABEL_TOP = 502
LABEL_HEIGHT = 46
TEXT_TOP = 556
CHART_TOP = 590
CHART_BOTTOM = 706
CHART_LEFT = 64
CHART_RIGHT = 624
CHART_MAX_FRICTION = 1.6
SLIP_BAR_MAX_CM = 50.0

FILE_FRAME_RATE_HZ = 120.0
ORDINARY_FLOOR_FRICTION = 0.6
SLIPPERY_FLOOR_FRICTION = 0.35
FALL_RECORDING_DURATION_S = 1.6
MAX_COMPARISON_FRAME_COUNT = 750
SLIP_WINDOW_S = 0.5
# 0.5초 동안 이 거리(cm)보다 많이 미끄러지면 문제로 표시한다. 보통 바닥에서는 0.5초에 7cm를 넘지 않았다.
MAX_ALLOWED_SLIP_CM = 15.0
REPLAY_START_BEFORE_FALL_S = 1.2
REPLAY_END_AFTER_FALL_S = 0.4
SLOW_MOTION_FACTOR = 4

HUMAN_LOOK_AT_HEIGHT_M = 0.9
HUMAN_CAMERA_DISTANCE_M = 2.9
ROBOT_LOOK_AT_HEIGHT_M = 0.66
ROBOT_CAMERA_DISTANCE_M = 2.6
REPLAY_LOOK_AT_HEIGHT_M = 0.45
REPLAY_CAMERA_DISTANCE_M = 2.4
REPLAY_CAMERA_ELEVATION_DEG = -32.0
TRAIL_COLOR = (0.86, 0.12, 0.12, 1.0)
TRAIL_RADIUS_M = 0.012
TRAIL_HEIGHT_M = 0.012
FIRST_CARD_DURATION_S = 9.0
MIDDLE_CARD_DURATION_S = 7.0
LAST_CARD_DURATION_S = 10.0

LABEL_YELLOW = (150, 115, 20)

Color = tuple[int, int, int]


@dataclass(frozen=True)
class HumanDance:
    """사람의 춤을 한 속도로 재생한 것. required_friction은 0.02초마다 필요한 마찰 계수다."""

    name: str
    motion: HumanMotion
    required_friction: numpy.ndarray


@dataclass(frozen=True)
class RobotDance:
    """한 바닥에서 로봇이 춘 춤의 기록. 넘어지지 않았으면 fall_frame은 -1이다."""

    name: str
    poses: numpy.ndarray
    slips: list[FootSlip]
    fall_frame: int

    def compute_recent_slip_cm(self, frame: int) -> float:
        """지난 0.5초 동안 바닥을 딛고 있는 발이 미끄러진 거리를 계산한다."""
        first_frame = frame - SLIP_WINDOW_S / CONTROL_PERIOD_S
        return 100.0 * sum(slip.compute_distance_m() for slip in self.slips if first_frame < slip.frame <= frame)


@dataclass(frozen=True)
class VideoMoment:
    """두 로봇을 그리는 한 순간. camera_targets는 로봇마다 카메라가 보는 위치(x, y, 높이)와 거리다."""

    frame: int
    first_trail_frame: int
    camera_targets: list[numpy.ndarray]
    right_text: str


@dataclass(frozen=True)
class SceneTexts:
    heading: str
    focus_text: str


@dataclass(frozen=True)
class Panel:
    """영상의 반쪽 하나."""

    name: str
    image: Image.Image
    text: str
    color: Color


def play_dance_at(motion: HumanMotion, name: str, frame_rate_hz: float) -> HumanDance:
    resampled_motion = resample_motion(replace(motion, frame_period_s=1.0 / frame_rate_hz), FRAME_RATE_HZ)
    required_friction = compute_required_friction(
        compute_human_center_of_mass_m(resampled_motion), resampled_motion.frame_period_s
    )
    return HumanDance(name, resampled_motion, required_friction)


def record_robot_dance(reference_file: Path, policy: TrackingPolicy, friction: float, name: str) -> RobotDance:
    """밀지 않고 춤을 추게 해서 기록한다. 넘어지면 조금 더 실행해서, 쓰러지는 모습까지 남긴다."""
    reference = load_reference_motion(reference_file)
    simulation = G1TrackingSimulation(reference)
    set_sole_friction(simulation.model, friction)
    simulation.reset_to_frame(0)
    poses = [simulation.data.qpos.copy()]
    slips = []
    fall_frame = -1
    last_frame = reference.frame_count - 1
    while simulation.frame < last_frame:
        stance_feet = find_stance_feet(simulation)
        simulation.apply_action(policy.compute_action(simulation.build_observation()))
        poses.append(simulation.data.qpos.copy())
        slips += compute_foot_slips(stance_feet, simulation)
        if fall_frame < 0 and simulation.has_fallen():
            fall_frame = simulation.frame
            last_frame = min(last_frame, simulation.frame + round(FALL_RECORDING_DURATION_S / CONTROL_PERIOD_S))
    return RobotDance(name, numpy.array(poses), slips, fall_frame)


def make_background_image(heading: str, focus_text: str, right_text: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, VIDEO_HEIGHT), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((14, 10), heading, fill=WHITE, font=bold_font(28))
    draw.text((14, 52), focus_text, fill=YELLOW, font=regular_font(22))
    draw.text((WIDTH_OF_THE_VIDEO - 14, 12), right_text, fill=LIGHT_GRAY, font=bold_font(28), anchor="ra")
    return image


def get_panel_left(index: int) -> int:
    return index * (PANEL_WIDTH + 2)


def paste_panels(image: Image.Image, panels: list[Panel]) -> None:
    draw = ImageDraw.Draw(image)
    for index, panel in enumerate(panels):
        panel_left = get_panel_left(index)
        image.paste(panel.image, (panel_left, PANEL_TOP))
        top = PANEL_TOP + 8
        draw_a_filled_label(
            draw, (panel_left + 8, top, panel_left + 420, top + 36), panel.name, LESS_DARK, bold_font(22)
        )
        box = (panel_left + 8, LABEL_TOP, panel_left + PANEL_WIDTH - 8, LABEL_TOP + LABEL_HEIGHT)
        draw_a_filled_label(draw, box, panel.text, panel.color, bold_font(25))


def compute_chart_y(friction: float) -> float:
    height_ratio = min(friction / CHART_MAX_FRICTION, 1.0)
    return CHART_BOTTOM - height_ratio * (CHART_BOTTOM - CHART_TOP)


def draw_friction_chart(
    image: Image.Image, index: int, required_friction: numpy.ndarray, frame: int, chart_frame_count: int
) -> None:
    """처음부터 지금까지 필요한 마찰 계수를 곡선으로 그린다. 0.8을 넘은 부분은 빨간색이다."""
    draw = ImageDraw.Draw(image)
    chart_left, chart_right = get_panel_left(index) + CHART_LEFT, get_panel_left(index) + CHART_RIGHT
    draw.rectangle((chart_left, CHART_TOP, chart_right, CHART_BOTTOM), fill=(33, 36, 42))
    limit_y = compute_chart_y(HARDEST_SPORT_FRICTION)
    for dash in range(chart_left, chart_right, 14):
        draw.line((dash, limit_y, dash + 7, limit_y), fill=LIGHT_RED, width=2)
    draw.text((chart_left - 8, limit_y), "0.8", fill=LIGHT_RED, font=bold_font(18), anchor="rm")
    draw.text((chart_left - 8, CHART_BOTTOM - 8), "0", fill=LIGHT_GRAY, font=regular_font(18), anchor="rm")
    frame_width_px = (chart_right - chart_left) / chart_frame_count
    for frame_index in range(1, frame + 1):
        color = LIGHT_GREEN
        if required_friction[frame_index] > HARDEST_SPORT_FRICTION:
            color = LIGHT_RED
        start = (chart_left + (frame_index - 1) * frame_width_px, compute_chart_y(required_friction[frame_index - 1]))
        end = (chart_left + frame_index * frame_width_px, compute_chart_y(required_friction[frame_index]))
        draw.line((start, end), fill=color, width=3)
    max_friction = required_friction[: frame + 1].max()
    friction_text = f"춤에 필요한 마찰 계수   지금까지의 최댓값 {max_friction:.2f}"
    draw.text((get_panel_left(index) + 14, TEXT_TOP), friction_text, fill=WHITE, font=regular_font(21))


def describe_human_dance(dance: HumanDance, frame: int) -> tuple[str, Color]:
    if dance.required_friction[: frame + 1].max() > HARDEST_SPORT_FRICTION:
        return "문제: 사람이 할 수 없는 움직임", RED
    if dance.required_friction.max() > HARDEST_SPORT_FRICTION:
        return "2배 빠르게 재생하는 중", BLUE
    return "정상: 사람이 할 수 있는 움직임", GREEN


def render_two_speeds(video: ExplainedVideo, renderer: TrackingRenderer, dances: list[HumanDance]) -> None:
    """두 춤을 함께 보여 준다. 먼저 끝나는 춤에 맞춰서 끝낸다."""
    shown_frame_count = min(len(dance.required_friction) for dance in dances)
    for video_frame_index in range(int((shown_frame_count - 1) / FRAME_RATE_HZ * FRAMES_PER_SECOND)):
        time_s = video_frame_index / FRAMES_PER_SECOND
        frame = round(time_s * FRAME_RATE_HZ)
        panels = []
        for dance in dances:
            state_text, color = describe_human_dance(dance, frame)
            progress_percent = 100.0 * frame / (len(dance.required_friction) - 1)
            panels.append(
                Panel(
                    f"{dance.name}, 춤의 {progress_percent:.0f}%",
                    renderer.render_human(dance.motion, frame),
                    state_text,
                    color,
                )
            )
        image = make_background_image(
            "같은 춤을 두 속도로 재생", "볼 곳: 아래의 곡선이 빨간 점선(0.8)을 넘는지", f"{time_s:.1f}초"
        )
        paste_panels(image, panels)
        for index, dance in enumerate(dances):
            draw_friction_chart(image, index, dance.required_friction, frame, shown_frame_count)
        video.add(numpy.asarray(image))


def describe_robot_dance(dance: RobotDance, frame: int) -> tuple[str, Color]:
    if 0 <= dance.fall_frame <= frame:
        return f"문제: {dance.fall_frame * CONTROL_PERIOD_S:.1f}초에 넘어짐", RED
    recent_slip_cm = dance.compute_recent_slip_cm(frame)
    if recent_slip_cm > MAX_ALLOWED_SLIP_CM:
        return "문제: 바닥을 딛고 있는 발이 미끄러짐", RED
    if dance.fall_frame >= 0:
        return "춤을 따라 하는 중", BLUE
    return "정상: 발이 미끄러지지 않고, 서서 춤", GREEN


def draw_slip_bar(image: Image.Image, index: int, slip_cm: float) -> None:
    draw = ImageDraw.Draw(image)
    panel_left = get_panel_left(index)
    slip_text = f"지난 0.5초 동안 바닥을 딛고 있는 발이 미끄러진 거리 {slip_cm:.0f}cm"
    draw.text((panel_left + 14, TEXT_TOP + 6), slip_text, fill=WHITE, font=regular_font(23))
    bar_left, bar_right, bar_top = panel_left + 14, panel_left + PANEL_WIDTH - 14, TEXT_TOP + 52
    draw.rounded_rectangle((bar_left, bar_top, bar_right, bar_top + 34), radius=6, fill=(33, 36, 42))
    color = LIGHT_GREEN
    if slip_cm > MAX_ALLOWED_SLIP_CM:
        color = LIGHT_RED
    bar_length_px = min(slip_cm / SLIP_BAR_MAX_CM, 1.0) * (bar_right - bar_left)
    draw.rounded_rectangle((bar_left, bar_top, bar_left + max(bar_length_px, 6.0), bar_top + 34), radius=6, fill=color)


def draw_slip_trails(renderer: TrackingRenderer, dance: RobotDance, moment: VideoMoment) -> None:
    for slip in dance.slips:
        if moment.first_trail_frame < slip.frame <= moment.frame:
            start = numpy.array([slip.start_m[0], slip.start_m[1], TRAIL_HEIGHT_M])
            end = numpy.array([slip.end_m[0], slip.end_m[1], TRAIL_HEIGHT_M])
            renderer.add_capsule(start, end, TRAIL_COLOR, TRAIL_RADIUS_M)


def render_robot_with_trails(
    renderer: TrackingRenderer, dance: RobotDance, moment: VideoMoment, camera_target: numpy.ndarray
) -> Image.Image:
    """로봇과, 발이 미끄러진 자국을 그린다."""
    renderer.point_camera_at(camera_target, camera_target[2], camera_target[3])
    renderer.place_robot_in_scene(dance.poses[moment.frame])
    draw_slip_trails(renderer, dance, moment)
    return renderer.render_image()


def render_two_robots(
    video: ExplainedVideo, renderer: TrackingRenderer, texts: SceneTexts, dances: list[RobotDance]
) -> None:
    """두 로봇을 실제 속도로 보여 준다. 한쪽의 기록이 끝나면 멈춘다."""
    last_frame = min(len(dance.poses) for dance in dances) - 1
    for video_frame_index in range(int(last_frame * CONTROL_PERIOD_S * FRAMES_PER_SECOND)):
        time_s = video_frame_index / FRAMES_PER_SECOND
        frame = round(time_s / CONTROL_PERIOD_S)
        camera_targets = []
        for dance in dances:
            pose = dance.poses[frame]
            camera_targets.append(numpy.array([pose[0], pose[1], ROBOT_LOOK_AT_HEIGHT_M, ROBOT_CAMERA_DISTANCE_M]))
        first_trail_frame = frame - round(SLIP_WINDOW_S / CONTROL_PERIOD_S)
        moment = VideoMoment(frame, first_trail_frame, camera_targets, f"{time_s:.1f}초")
        add_two_robot_frame(video, renderer, texts, dances, moment)


def render_slow_motion_replay(
    video: ExplainedVideo, renderer: TrackingRenderer, texts: SceneTexts, dances: list[RobotDance]
) -> None:
    """넘어지기 직전부터 4배 느리게 보여 준다. 카메라를 움직이지 않아서, 발이 바닥 위에서 움직이는 것이 보인다."""
    last_fall_frame = max(dance.fall_frame for dance in dances)
    first_frame = last_fall_frame - round(REPLAY_START_BEFORE_FALL_S / CONTROL_PERIOD_S)
    last_frame = min(last_fall_frame + round(REPLAY_END_AFTER_FALL_S / CONTROL_PERIOD_S), len(dances[-1].poses) - 1)
    camera_targets = []
    for dance in dances:
        middle_pose = dance.poses[(first_frame + last_fall_frame) // 2]
        camera_targets.append(
            numpy.array([middle_pose[0], middle_pose[1], REPLAY_LOOK_AT_HEIGHT_M, REPLAY_CAMERA_DISTANCE_M])
        )
    previous_elevation_deg = renderer.camera.elevation
    renderer.camera.elevation = REPLAY_CAMERA_ELEVATION_DEG
    shown_duration_s = (last_frame - first_frame) * CONTROL_PERIOD_S * SLOW_MOTION_FACTOR
    for video_frame_index in range(int(shown_duration_s * FRAMES_PER_SECOND)):
        time_s = first_frame * CONTROL_PERIOD_S + video_frame_index / FRAMES_PER_SECOND / SLOW_MOTION_FACTOR
        frame = round(time_s / CONTROL_PERIOD_S)
        moment = VideoMoment(frame, first_frame, camera_targets, f"{SLOW_MOTION_FACTOR}배 느리게  {time_s:.2f}초")
        add_two_robot_frame(video, renderer, texts, dances, moment)
    renderer.camera.elevation = previous_elevation_deg


def add_two_robot_frame(
    video: ExplainedVideo,
    renderer: TrackingRenderer,
    texts: SceneTexts,
    dances: list[RobotDance],
    moment: VideoMoment,
) -> None:
    panels = []
    for dance, camera_target in zip(dances, moment.camera_targets, strict=True):
        state_text, color = describe_robot_dance(dance, moment.frame)
        robot_image = render_robot_with_trails(renderer, dance, moment, camera_target)
        panels.append(Panel(dance.name, robot_image, state_text, color))
    image = make_background_image(texts.heading, texts.focus_text, moment.right_text)
    paste_panels(image, panels)
    for index, dance in enumerate(dances):
        draw_slip_bar(image, index, dance.compute_recent_slip_cm(moment.frame))
    video.add(numpy.asarray(image))


def make_first_card_rows() -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇",
            LESS_DARK,
            "살사 춤을 학습한 로봇이 왜 넘어졌는지 보여 줍니다. 춤 파일에 속도가 2배로 잘못 적혀 있었습니다.",
        ),
        RowOfACard(
            "마찰", BLUE, "바닥이 발을 붙잡는 정도입니다. 춤에 필요한 마찰이 바닥의 마찰보다 크면 발이 미끄러집니다."
        ),
        RowOfACard(
            "정상이면", GREEN, "필요한 마찰이 0.8 아래입니다(가장 격렬한 운동에도 0.8이면 충분). 로봇이 서서 춥니다."
        ),
        RowOfACard("문제이면", RED, "필요한 마찰이 0.8을 넘습니다. 로봇의 발이 미끄러져서 넘어집니다."),
    ]


def make_second_card_rows() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "2배 빠른 춤을 학습한 로봇을 두 바닥에 세웁니다. 밀지 않습니다."),
        RowOfACard(
            "다른 점",
            BLUE,
            f"로봇과 정책은 같고 바닥만 다릅니다. 왼쪽은 보통 바닥(마찰 {ORDINARY_FLOOR_FRICTION}), "
            f"오른쪽은 미끄러운 바닥(마찰 {SLIPPERY_FLOOR_FRICTION})입니다.",
        ),
        RowOfACard("볼 곳", LABEL_YELLOW, "로봇의 발. 바닥의 빨간 줄이 발이 미끄러진 자국입니다."),
    ]


def make_third_card_rows() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "춤의 속도를 바로잡고, 같은 로봇을 처음부터 다시 학습시켰습니다."),
        RowOfACard(
            "다른 점",
            BLUE,
            f"둘 다 미끄러운 바닥(마찰 {SLIPPERY_FLOOR_FRICTION})입니다. 왼쪽은 2배 빠른 춤을 학습한 정책, "
            "오른쪽은 맞는 속도의 춤을 학습한 정책입니다.",
        ),
        RowOfACard("볼 곳", LABEL_YELLOW, "오른쪽 로봇이 미끄러운 바닥에서도 넘어지지 않고 추는지 보세요."),
    ]


def load_disturbed_row(table: Path, motion: str) -> dict[str, str]:
    """바닥과 몸의 값을 바꾸고 밀면서 평가한 결과의 행을 읽는다."""
    return load_summary_rows(table, motion)[DISTURBED_CONDITION]


def make_retrained_policy_row(table: Path | None, motion: str) -> RowOfACard:
    if table is None:
        return RowOfACard("다음", BLUE, "속도를 바로잡은 춤을 처음부터 다시 학습시키고, 똑같이 평가합니다.")
    disturbed_row = load_disturbed_row(table, motion)
    color = RED
    if disturbed_row["verdict"] == "통과":
        color = GREEN
    result_text = (
        f"똑같이 평가했을 때 에피소드 {disturbed_row['episode_count']}개 가운데 "
        f"{disturbed_row['completed_count']}개를 끝까지 췄습니다(기준 95개)."
    )
    return RowOfACard("다시 학습한 뒤", color, result_text)


def make_last_card_rows(dances: list[HumanDance], arguments: argparse.Namespace) -> list[RowOfACard]:
    motion = arguments.motion.stem
    disturbed_row = load_disturbed_row(arguments.results_table, motion)
    right_speed, wrong_speed = dances
    return [
        RowOfACard(
            "원인",
            RED,
            f"2배 빠른 춤에는 마찰 계수가 {wrong_speed.required_friction.max():.2f}까지 필요합니다. "
            "사람도 출 수 없는 춤을 로봇에게 학습시켰습니다.",
        ),
        RowOfACard(
            "그 결과",
            RED,
            "미끄러운 바닥에서 발이 미끄러졌습니다. "
            f"바닥을 바꾸고 밀면서 실행한 에피소드 {disturbed_row['episode_count']}개 가운데 "
            f"{disturbed_row['completed_count']}개만 끝까지 췄습니다(기준 95개).",
        ),
        RowOfACard(
            "고친 것",
            GREEN,
            "실제로 찍은 속도(1초에 60프레임)로 바로잡았습니다. "
            f"필요한 마찰 계수가 {right_speed.required_friction.max():.2f}로 줄었습니다.",
        ),
        make_retrained_policy_row(arguments.right_speed_results_table, motion),
    ]


def make_human_dances(path: Path) -> list[HumanDance]:
    human_motion = read_motion_file(path)
    frame_rate_hz = 1.0 / human_motion.frame_period_s
    file_frame_rate_hz = FILE_FRAME_RATE_HZ
    return [
        play_dance_at(human_motion, f"맞는 속도: 1초에 {frame_rate_hz:.0f}프레임", frame_rate_hz),
        play_dance_at(human_motion, f"2배 빠름: 1초에 {file_frame_rate_hz:.0f}프레임", file_frame_rate_hz),
    ]


def render_two_floors(video: ExplainedVideo, renderer: TrackingRenderer, motion: Path, policy: Path) -> None:
    """2부와 3부: 2배 빠른 춤을 학습한 로봇을 두 바닥에서 보여 준다."""
    policy_of_fast_dance = load_policy(policy)
    ordinary_friction, slippery_friction = ORDINARY_FLOOR_FRICTION, SLIPPERY_FLOOR_FRICTION
    robot_dances = [
        record_robot_dance(motion, policy_of_fast_dance, ordinary_friction, f"보통 바닥(마찰 {ordinary_friction})"),
        record_robot_dance(motion, policy_of_fast_dance, slippery_friction, f"미끄러운 바닥(마찰 {slippery_friction})"),
    ]
    texts = SceneTexts(
        "2배 빠른 춤을 학습한 같은 로봇, 다른 바닥", "볼 곳: 오른쪽 로봇의 발. 빨간 줄이 발이 미끄러진 자국"
    )
    video.add(card("2배 빠른 춤을 학습한 로봇", make_second_card_rows()), duration_s=MIDDLE_CARD_DURATION_S)
    render_two_robots(video, renderer, texts, robot_dances)
    render_slow_motion_replay(video, renderer, texts, robot_dances)


def render_two_policies(video: ExplainedVideo, renderer: TrackingRenderer, arguments: argparse.Namespace) -> None:
    """4부: 같은 미끄러운 바닥에서, 서로 다른 속도의 춤을 학습한 두 정책을 비교한다."""
    slippery_friction = SLIPPERY_FLOOR_FRICTION
    fast_dance_result = record_robot_dance(
        arguments.motion, load_policy(arguments.policy), slippery_friction, "2배 빠른 춤을 학습한 정책"
    )
    policy = load_policy(arguments.right_speed_policy)
    right_speed_result = record_robot_dance(
        arguments.right_speed_motion, policy, slippery_friction, "맞는 속도의 춤을 학습한 정책"
    )
    texts = SceneTexts(
        f"같은 미끄러운 바닥(마찰 {slippery_friction}), 다른 춤",
        "볼 곳: 오른쪽 로봇이 미끄러운 바닥에서도 넘어지지 않는지",
    )
    video.add(card("속도를 바로잡은 춤을 학습한 로봇", make_third_card_rows()), duration_s=MIDDLE_CARD_DURATION_S)
    render_two_robots(
        video, renderer, texts, [hold_last_pose(fast_dance_result, len(right_speed_result.poses)), right_speed_result]
    )


def hold_last_pose(dance: RobotDance, shown_frame_count: int) -> RobotDance:
    """먼저 끝난 쪽을 마지막 자세로 멈춰 두어서, 다른 쪽의 춤을 더 볼 수 있게 한다."""
    missing_frame_count = min(shown_frame_count, MAX_COMPARISON_FRAME_COUNT) - len(dance.poses)
    if missing_frame_count <= 0:
        return dance
    return replace(dance, poses=numpy.concatenate([dance.poses, dance.poses[-1:].repeat(missing_frame_count, axis=0)]))


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2배 빠른 춤이 왜 문제인지 보여 주는 영상을 만든다.")
    parser.add_argument("--human-motion", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--results-table", type=Path, required=True)
    parser.add_argument("--right-speed-motion", type=Path)
    parser.add_argument("--right-speed-policy", type=Path)
    parser.add_argument("--right-speed-results-table", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = read_arguments()
    dances = make_human_dances(arguments.human_motion)
    model = make_model_with_tiled_floor(PANEL_WIDTH, PANEL_HEIGHT)
    renderer = TrackingRenderer(model, PANEL_WIDTH, PANEL_HEIGHT)
    video = ExplainedVideo(arguments.output)
    video.add(card("살사 춤을 학습한 로봇은 왜 넘어졌나", make_first_card_rows()), duration_s=FIRST_CARD_DURATION_S)
    render_two_speeds(video, renderer, dances)
    render_two_floors(video, renderer, arguments.motion, arguments.policy)
    if arguments.right_speed_policy is not None:
        render_two_policies(video, renderer, arguments)
    video.add(card("결과와 뜻", make_last_card_rows(dances, arguments)), duration_s=LAST_CARD_DURATION_S)
    renderer.close()
    video.close()


if __name__ == "__main__":
    main()
