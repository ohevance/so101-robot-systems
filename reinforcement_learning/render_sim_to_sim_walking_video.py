"""Isaac Lab에서 학습한 보행 정책을 MuJoCo에서 실행한 모습을, 설명이 들어간 영상으로 만든다.

영상의 순서
  1. 무엇을 하는 영상인지, 정상이면 어떻게 보이고 문제가 있으면 어떻게 보이는지.
  2. 휴머노이드 H1과 G1: 왼쪽은 학습한 시뮬레이터(Isaac Lab), 오른쪽은 옮긴 시뮬레이터(MuJoCo). 정책은 같은 파일이다.
  3. 네 발 로봇 Go2: 왼쪽은 MuJoCo 모델에 적힌 그대로(넘어진다),
     오른쪽은 관절의 움직임을 늦추는 힘(감쇠)만 로봇을 만든 회사의 값으로 바꾼 것.
  4. 걷고 있는 H1과 G1을 최대 1m/s의 속도로 갑자기 민다.
  5. 결과 표(walk_in_mujoco.csv)에서 읽은 숫자.

실행: python render_sim_to_sim_walking_video.py --table <walk_in_mujoco.csv> --output <영상.mp4>
"""

import argparse
import csv
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from evaluate_walking_in_mujoco import (
    DEFAULT_MODEL_CONDITION,
    GO2_MANUFACTURER_JOINT_DAMPING,
    MANUFACTURER_DAMPING_CONDITION,
    STIFF_CONTACT_CONDITION,
)
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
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
from locomotion_runs import MAX_FALL_RATE_PERCENT
from mujoco_walking_simulation import (
    CONTROL_TIMESTEP_S,
    DEFAULT_SETTINGS,
    EpisodeFrame,
    EpisodeResult,
    SimulationSettings,
    WalkingSimulation,
    load_policy,
    run_episode,
)
from PIL import Image, ImageDraw
from walking_robots import LOCOMOTION_RUNS_DIRECTORY, UNITREE_G1, UNITREE_GO2, UNITREE_H1, WalkingRobot

PANEL_WIDTH, PANEL_HEIGHT = 616, 462
PANEL_LEFT_EDGES = (16, 648)
PANEL_TOP = 128
LABEL_HEIGHT = 46
SHOWN_EPISODE_DURATION_S = 8.0
SHOWN_BEFORE_PUSH_S, SHOWN_AFTER_PUSH_S = 1.5, 4.5
PUSH_NOTICE_DURATION_S = 1.0
END_HOLD_DURATION_S = 1.5
SHOWN_PUSH_VELOCITY_MPS = 1.0
FIRST_SEARCH_SEED = 100
MAX_SEARCH_SEEDS = 40
MIN_SHOWN_COMMAND_SPEED_MPS = 0.6

CAMERA_DISTANCES_M = {UNITREE_H1.name: 4.2, UNITREE_G1.name: 3.2, UNITREE_GO2.name: 2.2}
ARROW_HEIGHTS_ABOVE_BASE_M = {UNITREE_H1.name: 1.0, UNITREE_G1.name: 0.75, UNITREE_GO2.name: 0.35}
CAMERA_AZIMUTH_DEG, CAMERA_ELEVATION_DEG = 130.0, -16.0
ARROW_RADIUS_M = 0.025
COMMAND_ARROW_COLOR, VELOCITY_ARROW_COLOR = (0.10, 0.80, 0.25, 1.0), (0.15, 0.35, 1.0, 1.0)
ISAAC_LAB_CLIPS = {
    UNITREE_H1.name: LOCOMOTION_RUNS_DIRECTORY / "h1_video" / "clip_model_499_0000.mp4",
    UNITREE_G1.name: LOCOMOTION_RUNS_DIRECTORY / "g1_video" / "clip_model_1499_0000.mp4",
}
ROBOT_DISPLAY_NAMES = {
    UNITREE_H1.name: "휴머노이드 H1",
    UNITREE_G1.name: "휴머노이드 G1",
    UNITREE_GO2.name: "네 발 로봇 Go2",
}


@dataclass(frozen=True)
class RecordedEpisode:
    robot: WalkingRobot
    settings: SimulationSettings
    frames: list[EpisodeFrame]
    result: EpisodeResult

    def get_frame_at(self, time_s: float) -> EpisodeFrame:
        return self.frames[min(round(time_s / CONTROL_TIMESTEP_S), len(self.frames) - 1)]

    def push_time_s(self) -> float:
        for index, frame in enumerate(self.frames):
            if frame.was_just_pushed:
                return index * CONTROL_TIMESTEP_S
        message = "로봇을 민 순간이 없는 기록입니다."
        raise ValueError(message)


@dataclass(frozen=True)
class VideoPanel:
    """화면의 칸 하나: 그림, 그림 위의 설명, 그림 아래의 상태 표시."""

    image: Image.Image
    caption: str
    label: str
    label_color: tuple[int, int, int]


def record_episode(
    robot: WalkingRobot, settings: SimulationSettings, seed: int, policy_path: Path | None = None
) -> RecordedEpisode:
    frames: list[EpisodeFrame] = []
    policy = load_policy(robot, policy_path)
    result = run_episode(WalkingSimulation(robot, settings), policy, seed, on_step=frames.append)
    return RecordedEpisode(robot, settings, frames, result)


def find_first_moving_episode(robot: WalkingRobot, settings: SimulationSettings) -> RecordedEpisode:
    """시드를 차례로 실행해 보고, 걸으라고 준 속도가 충분히 빠른(0.6m/s 이상) 첫 에피소드를 고른다.

    넘어지는지는 고르는 기준에 넣지 않는다.
    """
    for seed in range(FIRST_SEARCH_SEED, FIRST_SEARCH_SEED + MAX_SEARCH_SEEDS):
        episode = record_episode(robot, settings, seed)
        if numpy.linalg.norm(episode.frames[0].target_velocity[:2]) >= MIN_SHOWN_COMMAND_SPEED_MPS:
            return episode
    message = "걸으라고 준 속도가 충분히 빠른 에피소드를 찾지 못했습니다."
    raise ValueError(message)


class EpisodeRenderer:
    """걷는 로봇을 카메라가 따라가며 그린다. 머리 위의 초록 화살표는 명령한 속도, 파란 화살표는 몸통의 실제 속도다."""

    def __init__(self, robot: WalkingRobot, settings: SimulationSettings = DEFAULT_SETTINGS) -> None:
        self.robot = robot
        self.simulation = WalkingSimulation(robot, settings)
        model = self.simulation.model
        model.vis.global_.offwidth = max(PANEL_WIDTH, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(PANEL_HEIGHT, model.vis.global_.offheight)
        self.mujoco_renderer = mujoco.Renderer(model, height=PANEL_HEIGHT, width=PANEL_WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.distance = CAMERA_DISTANCES_M[robot.name]
        self.camera.azimuth, self.camera.elevation = CAMERA_AZIMUTH_DEG, CAMERA_ELEVATION_DEG

    def close(self) -> None:
        self.mujoco_renderer.close()

    def render(self, frame: EpisodeFrame) -> Image.Image:
        data = self.simulation.data
        data.qpos[:] = frame.qpos
        mujoco.mj_forward(self.simulation.model, data)
        self.camera.lookat[:] = (frame.qpos[0], frame.qpos[1], 0.75 * self.robot.initial_base_height_m)
        self.mujoco_renderer.update_scene(data, camera=self.camera)
        arrow_start = data.xpos[self.simulation.base_body_id] + (0.0, 0.0, ARROW_HEIGHTS_ABOVE_BASE_M[self.robot.name])
        rotation = self.simulation.get_base_rotation()
        self.add_arrow(arrow_start, rotation[:, :2] @ frame.target_velocity[:2], COMMAND_ARROW_COLOR)
        lower_start = arrow_start - (0.0, 0.0, 3.0 * ARROW_RADIUS_M)
        self.add_arrow(lower_start, rotation[:, :2] @ frame.base_velocity[:2], VELOCITY_ARROW_COLOR)
        return Image.fromarray(self.mujoco_renderer.render())

    def add_arrow(self, start: numpy.ndarray, velocity: numpy.ndarray, color: tuple[float, ...]) -> None:
        scene = self.mujoco_renderer.scene
        arrow = scene.geoms[scene.ngeom]
        arrow_type = mujoco.mjtGeom.mjGEOM_ARROW
        rgba = numpy.array(color, dtype=numpy.float32)
        mujoco.mjv_initGeom(arrow, arrow_type, numpy.zeros(3), numpy.zeros(3), numpy.eye(3).ravel(), rgba)
        mujoco.mjv_connector(arrow, arrow_type, ARROW_RADIUS_M, start, start + (velocity[0], velocity[1], 0.0))
        scene.ngeom += 1


def read_clip_frames(clip_path: Path, duration_s: float) -> Iterator[Image.Image]:
    """Isaac Lab에서 녹화해 둔 영상을 한 장씩 읽는다.

    칸의 크기에 맞춰 가운데를 잘라 내고, 만드는 영상의 초당 장수에 맞춘다.
    """
    video_filter = f"scale=-2:{PANEL_HEIGHT},crop={PANEL_WIDTH}:{PANEL_HEIGHT}"
    ffmpeg_command = ["ffmpeg", "-loglevel", "error", "-t", str(duration_s), "-i", str(clip_path), "-vf", video_filter]
    ffmpeg_command += ["-r", str(FRAMES_PER_SECOND)]
    ffmpeg_command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_byte_count = PANEL_WIDTH * PANEL_HEIGHT * 3
    with subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE) as process:
        while True:
            frame_data = process.stdout.read(frame_byte_count)
            if len(frame_data) < frame_byte_count:
                return
            yield Image.frombytes("RGB", (PANEL_WIDTH, PANEL_HEIGHT), frame_data)


def compose_frame(title: str, subtitle: str, panels: list[VideoPanel]) -> numpy.ndarray:
    canvas = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), title, fill=WHITE, font=bold_font(30))
    draw.text((16, 58), subtitle, fill=YELLOW, font=regular_font(21))
    for left_edge, panel in zip(PANEL_LEFT_EDGES, panels, strict=False):
        draw.text((left_edge, PANEL_TOP - 32), panel.caption, fill=LIGHT_GRAY, font=regular_font(21))
        canvas.paste(panel.image, (left_edge, PANEL_TOP))
        bottom = PANEL_TOP + PANEL_HEIGHT
        label_box = (left_edge, bottom + 6, left_edge + PANEL_WIDTH, bottom + 6 + LABEL_HEIGHT)
        draw_a_filled_label(draw, label_box, panel.label, panel.label_color, bold_font(24))
    arrow_legend = "초록 화살표: 로봇에게 걸으라고 준 속도   파란 화살표: 몸통이 실제로 움직이는 속도"
    draw.text((16, HEIGHT_OF_THE_VIDEO - 50), arrow_legend, fill=LIGHT_GRAY, font=regular_font(21))
    return numpy.asarray(canvas)


def get_status_label(episode: RecordedEpisode, time_s: float, end_time_s: float) -> tuple[str, tuple[int, int, int]]:
    if episode.result.has_fallen and time_s >= episode.result.duration_s - CONTROL_TIMESTEP_S:
        return f"문제: {episode.result.duration_s:.1f}초에 넘어짐", RED
    if time_s >= end_time_s:
        return "정상: 넘어지지 않고 명령한 속도대로 걸음", GREEN
    return "걷는 중", BLUE


def add_simulator_comparison(video: ExplainedVideo, robot: WalkingRobot) -> None:
    episode = find_first_moving_episode(robot, SimulationSettings())
    renderer = EpisodeRenderer(robot)
    title = f"{ROBOT_DISPLAY_NAMES[robot.name]}: 같은 정책을 두 시뮬레이터에서 실행"
    subtitle = "정책은 다시 학습시키지 않았습니다. 오른쪽은 로봇 모델도 다른 곳에서 만든 것입니다."
    video_frame = numpy.zeros(0)
    end_time_s = SHOWN_EPISODE_DURATION_S - 1.0 / FRAMES_PER_SECOND
    clip_frames = read_clip_frames(ISAAC_LAB_CLIPS[robot.name], SHOWN_EPISODE_DURATION_S)
    for index, clip_frame in enumerate(clip_frames):
        time_s = index / FRAMES_PER_SECOND
        label, color = get_status_label(episode, time_s, end_time_s)
        left_panel = VideoPanel(
            clip_frame, "학습한 시뮬레이터: Isaac Lab(여러 대를 동시에)", "학습한 시뮬레이터에서 걷는 모습", BLUE
        )
        right_panel = VideoPanel(renderer.render(episode.get_frame_at(time_s)), "옮긴 시뮬레이터: MuJoCo", label, color)
        video_frame = compose_frame(title, subtitle, [left_panel, right_panel])
        video.add(video_frame)
    video.add(video_frame, END_HOLD_DURATION_S)
    renderer.close()


def add_damping_comparison(video: ExplainedVideo) -> None:
    """두 에피소드는 시드가 같아서 걸으라고 준 속도도 같다. 다른 것은 관절의 움직임을 늦추는 힘(감쇠) 하나뿐이다."""
    fixed_episode = find_first_moving_episode(
        UNITREE_GO2, SimulationSettings(joint_damping=GO2_MANUFACTURER_JOINT_DAMPING)
    )
    default_episode = find_first_moving_episode(UNITREE_GO2, SimulationSettings())
    renderer = EpisodeRenderer(UNITREE_GO2)
    title = "네 발 로봇 Go2: 관절의 움직임을 늦추는 힘(감쇠)이 다른 두 모델"
    subtitle = "왼쪽 모델에는 이 값이 로봇을 만든 회사의 값보다 20배 크게 적혀 있습니다. 이 값 하나만 바꾸면 걷습니다."
    duration_s = max(default_episode.result.duration_s + END_HOLD_DURATION_S, SHOWN_EPISODE_DURATION_S)
    video_frame = numpy.zeros(0)
    for index in range(round(duration_s * FRAMES_PER_SECOND)):
        time_s = index / FRAMES_PER_SECOND
        panels = []
        for episode, caption in (
            (default_episode, "모델에 적힌 그대로: 2N·m·s/rad"),
            (fixed_episode, "로봇을 만든 회사의 값: 0.1N·m·s/rad"),
        ):
            label, color = get_status_label(episode, time_s, duration_s - 1.0 / FRAMES_PER_SECOND)
            panels.append(VideoPanel(renderer.render(episode.get_frame_at(time_s)), caption, label, color))
        video_frame = compose_frame(title, subtitle, panels)
        video.add(video_frame)
    video.add(video_frame, END_HOLD_DURATION_S)
    renderer.close()


def add_push_scene(video: ExplainedVideo, robots: list[WalkingRobot]) -> None:
    """로봇 두 대를 나란히 놓고, 미는 순간의 조금 전부터 조금 뒤까지를 보인다."""
    episodes, renderers = [], []
    settings = SimulationSettings(push_velocity_mps=SHOWN_PUSH_VELOCITY_MPS, uses_stiff_contact=True)
    for robot in robots:
        episodes.append(find_first_moving_episode(robot, settings))
        renderers.append(EpisodeRenderer(robot))
    title = f"걷고 있는 로봇을 갑자기 밀기(앞뒤와 좌우로 최대 {SHOWN_PUSH_VELOCITY_MPS:.0f}m/s)"
    subtitle = "학습할 때 밀었던 것(최대 0.5m/s)보다 두 배 세게 밉니다."
    duration_s = SHOWN_BEFORE_PUSH_S + SHOWN_AFTER_PUSH_S
    video_frame = numpy.zeros(0)
    for index in range(round(duration_s * FRAMES_PER_SECOND)):
        time_since_push_s = index / FRAMES_PER_SECOND - SHOWN_BEFORE_PUSH_S
        panels = []
        for episode, renderer in zip(episodes, renderers, strict=True):
            time_s = episode.push_time_s() + time_since_push_s
            end_time_s = episode.push_time_s() + SHOWN_AFTER_PUSH_S - 1.0 / FRAMES_PER_SECOND
            label, color = get_status_label(episode, time_s, end_time_s)
            if 0.0 <= time_since_push_s < PUSH_NOTICE_DURATION_S and color == BLUE:
                label = "지금 밀었습니다"
            panels.append(
                VideoPanel(
                    renderer.render(episode.get_frame_at(time_s)), ROBOT_DISPLAY_NAMES[episode.robot.name], label, color
                )
            )
        video_frame = compose_frame(title, subtitle, panels)
        video.add(video_frame)
    video.add(video_frame, END_HOLD_DURATION_S)
    for renderer in renderers:
        renderer.close()


def make_fall_count_row(
    rows: dict[tuple[str, str], dict[str, str]], robot_name: str, condition: str, label: str
) -> RowOfACard:
    row = rows[(robot_name, condition)]
    color = RED
    if float(row["fall_rate_percent"]) <= MAX_FALL_RATE_PERCENT:
        color = GREEN
    return RowOfACard(label, color, f"{row['episodes']}번 가운데 {row['falls']}번 넘어짐")


def make_cards(table_path: Path) -> tuple[numpy.ndarray, numpy.ndarray]:
    with table_path.open(encoding="utf-8") as file:
        rows = {(row["robot"], row["condition"]): row for row in csv.DictReader(file)}
    first_card = card(
        "Isaac Lab에서 학습한 보행 정책을 MuJoCo에서 실행하기",
        [
            RowOfACard(
                "무엇",
                BLUE,
                "한 시뮬레이터에서 학습한 보행 정책을, 다시 학습시키지 않고 다른 시뮬레이터에서 실행합니다.",
            ),
            RowOfACard(
                "정상이면", GREEN, "넘어지지 않고, 파란 화살표(실제 속도)가 초록 화살표(명령한 속도)를 따라갑니다."
            ),
            RowOfACard("문제이면", RED, "몸통이 바닥에 닿습니다. 학습한 시뮬레이터에서만 걷는 정책이라는 뜻입니다."),
            RowOfACard("볼 곳", BLUE, "로봇 머리 위의 두 화살표와, 그림 아래의 상태 표시입니다."),
        ],
    )
    last_card = card(
        "결과와 뜻",
        [
            make_fall_count_row(rows, UNITREE_G1.name, DEFAULT_MODEL_CONDITION, "G1, 모델 그대로"),
            make_fall_count_row(rows, UNITREE_H1.name, DEFAULT_MODEL_CONDITION, "H1, 모델 그대로"),
            make_fall_count_row(rows, UNITREE_H1.name, STIFF_CONTACT_CONDITION, "H1, 고친 뒤"),
            make_fall_count_row(rows, UNITREE_GO2.name, DEFAULT_MODEL_CONDITION, "Go2, 모델 그대로"),
            make_fall_count_row(rows, UNITREE_GO2.name, MANUFACTURER_DAMPING_CONDITION, "Go2, 고친 뒤"),
            RowOfACard(
                "뜻",
                BLUE,
                "넘어진 원인은 정책이 아니라 두 모델의 차이였습니다. H1은 발이 닿을 때 바닥이 눌리는 정도가 달랐고, "
                "Go2는 관절의 움직임을 늦추는 힘(감쇠)이 달랐습니다.",
            ),
        ],
    )
    return first_card, last_card


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo에서 실행한 보행 정책의 영상을 만든다.")
    parser.add_argument(
        "--table", type=Path, required=True, help="evaluate_walking_in_mujoco.py가 만든 walk_in_mujoco.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    first_card, last_card = make_cards(arguments.table)
    video = ExplainedVideo(arguments.output)
    video.add(first_card, SECONDS_OF_THE_FIRST_CARD)
    for robot in (UNITREE_H1, UNITREE_G1):
        add_simulator_comparison(video, robot)
    add_damping_comparison(video)
    add_push_scene(video, [UNITREE_H1, UNITREE_G1])
    video.add(last_card, SECONDS_OF_THE_LAST_CARD)
    video.close()
    print(f"[영상] 저장: {arguments.output} ({video.frame_count / FRAMES_PER_SECOND:.1f}초)")


if __name__ == "__main__":
    main()
