"""Isaac Lab에서 배운 걷기를 MuJoCo로 옮긴 것을, 설명이 들어간 영상으로 만든다.

차례
  1. 무엇을 하는 영상인지, 정상이면 어떻게 보이고 문제이면 어떻게 보이는지.
  2. 휴머노이드 H1과 G1: 왼쪽은 배운 곳(Isaac Lab), 오른쪽은 옮긴 곳(MuJoCo). 정책은 같은 파일이다.
  3. 네 발 로봇 Go2: 왼쪽은 MuJoCo의 모델에 적힌 대로(넘어진다), 오른쪽은 관절을 늦추는 힘만 만든 회사의 값으로 바꾼 것.
  4. 걷는 로봇 셋을 1m/s의 빠르기로 갑자기 민다.
  5. 결과의 표(walk_in_mujoco.csv)에서 읽은 숫자.

실행: python make_the_video_of_the_walk_in_mujoco.py --table <walk_in_mujoco.csv> --output <영상.mp4>
"""

import argparse
import csv
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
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
from locomotion_runs import MOST_PERCENT_OF_FALLS
from PIL import Image, ImageDraw
from try_the_walk_in_mujoco import (
    AS_IT_IS,
    DAMPING_OF_THE_MAKER_OF_GO2,
    ON_A_FIRM_FLOOR,
    WITH_THE_DAMPING_OF_THE_MAKER,
)
from walk_in_mujoco import (
    SECONDS_OF_A_CONTROL_STEP,
    EndOfAWalk,
    MomentOfAWalk,
    RobotInMujoco,
    ThingsThatAreChanged,
    load_the_policy_of,
    walk_once,
)
from walking_robots import FIRST_RUNS, UNITREE_G1, UNITREE_GO2, UNITREE_H1, WalkingRobot

WIDTH_OF_A_PANEL, HEIGHT_OF_A_PANEL = 616, 462
LEFT_OF_THE_PANELS = (16, 648)
TOP_OF_THE_PANELS = 128
HEIGHT_OF_A_LABEL = 46
SECONDS_OF_A_WALK_TO_SHOW = 8.0
SECONDS_BEFORE_A_PUSH, SECONDS_AFTER_A_PUSH = 1.5, 4.5
SECONDS_TO_SAY_THAT_IT_WAS_PUSHED = 1.0
SECONDS_TO_HOLD_THE_END = 1.5
SPEED_OF_THE_PUSH_TO_SHOW = 1.0
FIRST_SEED_TO_LOOK_AT = 100
SEEDS_TO_LOOK_AT = 40
SLOWEST_COMMAND_TO_SHOW = 0.6

DISTANCES_OF_THE_VIEW = {UNITREE_H1.name: 4.2, UNITREE_G1.name: 3.2, UNITREE_GO2.name: 2.2}
HEIGHT_OF_THE_ARROWS_OVER_THE_BASE = {UNITREE_H1.name: 1.0, UNITREE_G1.name: 0.75, UNITREE_GO2.name: 0.35}
ANGLE_OF_THE_VIEW, ELEVATION_OF_THE_VIEW = 130.0, -16.0
RADIUS_OF_AN_ARROW = 0.025
COLOR_OF_THE_COMMAND, COLOR_OF_THE_SPEED = (0.10, 0.80, 0.25, 1.0), (0.15, 0.35, 1.0, 1.0)
CLIPS_FROM_ISAAC_LAB = {
    UNITREE_H1.name: FIRST_RUNS / "h1_video" / "clip_model_499_0000.mp4",
    UNITREE_G1.name: FIRST_RUNS / "g1_video" / "clip_model_1499_0000.mp4",
}
NAMES_TO_SAY = {
    UNITREE_H1.name: "휴머노이드 H1",
    UNITREE_G1.name: "휴머노이드 G1",
    UNITREE_GO2.name: "네 발 로봇 Go2",
}


@dataclass(frozen=True)
class RecordedWalk:
    robot: WalkingRobot
    changes: ThingsThatAreChanged
    moments: list[MomentOfAWalk]
    end: EndOfAWalk

    def moment_after(self, seconds: float) -> MomentOfAWalk:
        return self.moments[min(round(seconds / SECONDS_OF_A_CONTROL_STEP), len(self.moments) - 1)]

    def second_of_the_push(self) -> float:
        for number, moment in enumerate(self.moments):
            if moment.was_just_pushed:
                return number * SECONDS_OF_A_CONTROL_STEP
        message = "밀린 순간이 없는 기록입니다."
        raise ValueError(message)


@dataclass(frozen=True)
class PanelOfAFrame:
    """화면의 한 칸: 그림, 위의 글, 아래의 이름표."""

    picture: Image.Image
    heading: str
    label: str
    color_of_the_label: tuple[int, int, int]


def record_a_walk(robot: WalkingRobot, changes: ThingsThatAreChanged, seed: int) -> RecordedWalk:
    moments: list[MomentOfAWalk] = []
    end = walk_once(RobotInMujoco(robot, changes), load_the_policy_of(robot), seed, look_at=moments.append)
    return RecordedWalk(robot, changes, moments, end)


def first_walk_that_moves(robot: WalkingRobot, changes: ThingsThatAreChanged) -> RecordedWalk:
    """시드를 차례로 보며, 서 있으라는 명령이 아닌 첫 기록을 고른다. 넘어지는지는 보고 고르지 않는다."""
    for seed in range(FIRST_SEED_TO_LOOK_AT, FIRST_SEED_TO_LOOK_AT + SEEDS_TO_LOOK_AT):
        walk = record_a_walk(robot, changes, seed)
        if numpy.linalg.norm(walk.moments[0].command[:2]) >= SLOWEST_COMMAND_TO_SHOW:
            return walk
    message = "빠르게 걸으라는 명령을 받은 기록이 없습니다."
    raise ValueError(message)


class PainterOfAWalk:
    """걷는 로봇을 따라가며 그린다. 머리 위의 초록 화살표는 명령한 빠르기, 파란 화살표는 몸통의 빠르기다."""

    def __init__(self, robot: WalkingRobot) -> None:
        self.robot = robot
        self.body = RobotInMujoco(robot, ThingsThatAreChanged())
        model = self.body.model
        model.vis.global_.offwidth = max(WIDTH_OF_A_PANEL, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(HEIGHT_OF_A_PANEL, model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(model, height=HEIGHT_OF_A_PANEL, width=WIDTH_OF_A_PANEL)
        self.camera = mujoco.MjvCamera()
        self.camera.distance = DISTANCES_OF_THE_VIEW[robot.name]
        self.camera.azimuth, self.camera.elevation = ANGLE_OF_THE_VIEW, ELEVATION_OF_THE_VIEW

    def close(self) -> None:
        self.renderer.close()

    def picture(self, moment: MomentOfAWalk) -> Image.Image:
        data = self.body.data
        data.qpos[:] = moment.positions
        mujoco.mj_forward(self.body.model, data)
        self.camera.lookat[:] = (moment.positions[0], moment.positions[1], 0.75 * self.robot.height_at_the_start)
        self.renderer.update_scene(data, camera=self.camera)
        start = data.xpos[self.body.base] + (0.0, 0.0, HEIGHT_OF_THE_ARROWS_OVER_THE_BASE[self.robot.name])
        axes = self.body.axes_of_the_base()
        self.add_an_arrow(start, axes[:, :2] @ moment.command[:2], COLOR_OF_THE_COMMAND)
        lower = start - (0.0, 0.0, 3.0 * RADIUS_OF_AN_ARROW)
        self.add_an_arrow(lower, axes[:, :2] @ moment.speed[:2], COLOR_OF_THE_SPEED)
        return Image.fromarray(self.renderer.render())

    def add_an_arrow(self, start: numpy.ndarray, speed: numpy.ndarray, color: tuple[float, ...]) -> None:
        scene = self.renderer.scene
        arrow = scene.geoms[scene.ngeom]
        kind = mujoco.mjtGeom.mjGEOM_ARROW
        paint = numpy.array(color, dtype=numpy.float32)
        mujoco.mjv_initGeom(arrow, kind, numpy.zeros(3), numpy.zeros(3), numpy.eye(3).ravel(), paint)
        mujoco.mjv_connector(arrow, kind, RADIUS_OF_AN_ARROW, start, start + (speed[0], speed[1], 0.0))
        scene.ngeom += 1


def pictures_of_the_clip(clip: Path, seconds: float) -> Iterator[Image.Image]:
    """Isaac Lab에서 찍어 둔 영상의 그림들. 칸의 크기에 맞춰 가운데를 자르고, 이 영상의 빠르기로 뽑는다."""
    size = f"scale=-2:{HEIGHT_OF_A_PANEL},crop={WIDTH_OF_A_PANEL}:{HEIGHT_OF_A_PANEL}"
    command = ["ffmpeg", "-loglevel", "error", "-t", str(seconds), "-i", str(clip), "-vf", size]
    command += ["-r", str(FRAMES_PER_SECOND)]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    bytes_of_a_picture = WIDTH_OF_A_PANEL * HEIGHT_OF_A_PANEL * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as reader:
        while True:
            contents = reader.stdout.read(bytes_of_a_picture)
            if len(contents) < bytes_of_a_picture:
                return
            yield Image.frombytes("RGB", (WIDTH_OF_A_PANEL, HEIGHT_OF_A_PANEL), contents)


def frame_of(title: str, words: str, panels: list[PanelOfAFrame]) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((16, 14), title, fill=WHITE, font=bold_font(30))
    pen.text((16, 58), words, fill=YELLOW, font=regular_font(21))
    for left, panel in zip(LEFT_OF_THE_PANELS, panels, strict=False):
        pen.text((left, TOP_OF_THE_PANELS - 32), panel.heading, fill=LIGHT_GRAY, font=regular_font(21))
        picture.paste(panel.picture, (left, TOP_OF_THE_PANELS))
        bottom = TOP_OF_THE_PANELS + HEIGHT_OF_A_PANEL
        box = (left, bottom + 6, left + WIDTH_OF_A_PANEL, bottom + 6 + HEIGHT_OF_A_LABEL)
        draw_a_filled_label(pen, box, panel.label, panel.color_of_the_label, bold_font(24))
    words_of_the_arrows = "초록 화살표: 가라고 명령한 빠르기   파란 화살표: 몸통이 실제로 가는 빠르기"
    pen.text((16, HEIGHT_OF_THE_VIDEO - 50), words_of_the_arrows, fill=LIGHT_GRAY, font=regular_font(21))
    return numpy.asarray(picture)


def label_of(walk: RecordedWalk, seconds: float, last_second: float) -> tuple[str, tuple[int, int, int]]:
    if walk.end.has_fallen and seconds >= walk.end.seconds - SECONDS_OF_A_CONTROL_STEP:
        return f"문제: {walk.end.seconds:.1f}초에 넘어짐", RED
    if seconds >= last_second:
        return "정상: 넘어지지 않고 명령대로 걸음", GREEN
    return "하는 중: 걷기", BLUE


def add_the_two_simulators(video: ExplainedVideo, robot: WalkingRobot) -> None:
    walk = first_walk_that_moves(robot, ThingsThatAreChanged())
    painter = PainterOfAWalk(robot)
    title = f"{NAMES_TO_SAY[robot.name]}: 같은 정책을 두 시뮬레이터에서"
    words = "정책은 다시 배우지 않았습니다. 오른쪽은 로봇의 모델도 다른 사람이 만든 것입니다."
    frame = numpy.zeros(0)
    last_second = SECONDS_OF_A_WALK_TO_SHOW - 1.0 / FRAMES_PER_SECOND
    clips = pictures_of_the_clip(CLIPS_FROM_ISAAC_LAB[robot.name], SECONDS_OF_A_WALK_TO_SHOW)
    for number, clip in enumerate(clips):
        seconds = number / FRAMES_PER_SECOND
        label, color = label_of(walk, seconds, last_second)
        left = PanelOfAFrame(clip, "배운 곳: Isaac Lab(여러 대를 함께)", "배운 곳에서 걷는 모습", BLUE)
        right = PanelOfAFrame(painter.picture(walk.moment_after(seconds)), "옮긴 곳: MuJoCo", label, color)
        frame = frame_of(title, words, [left, right])
        video.add(frame)
    video.add(frame, SECONDS_TO_HOLD_THE_END)
    painter.close()


def add_the_two_dampings(video: ExplainedVideo) -> None:
    """같은 시드로 같은 명령을 준다. 다른 것은 관절의 움직임을 늦추는 힘 하나다."""
    fixed = first_walk_that_moves(UNITREE_GO2, ThingsThatAreChanged(damping_of_the_joints=DAMPING_OF_THE_MAKER_OF_GO2))
    as_written = first_walk_that_moves(UNITREE_GO2, ThingsThatAreChanged())
    painter = PainterOfAWalk(UNITREE_GO2)
    title = "네 발 로봇 Go2: 관절의 움직임을 늦추는 힘(감쇠)이 다른 두 모델"
    words = "왼쪽의 모델에는 이 힘이 만든 회사의 값의 20배로 적혀 있습니다. 그것 하나만 바꾸면 걷습니다."
    longest = max(as_written.end.seconds + SECONDS_TO_HOLD_THE_END, SECONDS_OF_A_WALK_TO_SHOW)
    frame = numpy.zeros(0)
    for number in range(round(longest * FRAMES_PER_SECOND)):
        seconds = number / FRAMES_PER_SECOND
        panels = []
        for walk, heading in ((as_written, "모델에 적힌 대로: 2N·m·s/rad"), (fixed, "만든 회사의 값: 0.1N·m·s/rad")):
            label, color = label_of(walk, seconds, longest - 1.0 / FRAMES_PER_SECOND)
            panels.append(PanelOfAFrame(painter.picture(walk.moment_after(seconds)), heading, label, color))
        frame = frame_of(title, words, panels)
        video.add(frame)
    video.add(frame, SECONDS_TO_HOLD_THE_END)
    painter.close()


def add_the_push(video: ExplainedVideo, robots: list[WalkingRobot]) -> None:
    """로봇 둘을 나란히 놓고, 밀리기 조금 앞에서 조금 뒤까지 보인다."""
    walks, painters = [], []
    changes = ThingsThatAreChanged(speed_of_a_push=SPEED_OF_THE_PUSH_TO_SHOW, has_a_firm_floor=True)
    for robot in robots:
        walks.append(first_walk_that_moves(robot, changes))
        painters.append(PainterOfAWalk(robot))
    title = f"걷는 로봇을 갑자기 밀기(앞뒤와 옆으로 {SPEED_OF_THE_PUSH_TO_SHOW:.0f}m/s까지)"
    words = "배울 때 받은 것(0.5m/s까지)보다 두 배 세게 밉니다."
    length = SECONDS_BEFORE_A_PUSH + SECONDS_AFTER_A_PUSH
    frame = numpy.zeros(0)
    for number in range(round(length * FRAMES_PER_SECOND)):
        since_the_push = number / FRAMES_PER_SECOND - SECONDS_BEFORE_A_PUSH
        panels = []
        for walk, painter in zip(walks, painters, strict=True):
            seconds = walk.second_of_the_push() + since_the_push
            last_second = walk.second_of_the_push() + SECONDS_AFTER_A_PUSH - 1.0 / FRAMES_PER_SECOND
            label, color = label_of(walk, seconds, last_second)
            if 0.0 <= since_the_push < SECONDS_TO_SAY_THAT_IT_WAS_PUSHED and color == BLUE:
                label = "지금 밀었습니다"
            panels.append(
                PanelOfAFrame(painter.picture(walk.moment_after(seconds)), NAMES_TO_SAY[walk.robot.name], label, color)
            )
        frame = frame_of(title, words, panels)
        video.add(frame)
    video.add(frame, SECONDS_TO_HOLD_THE_END)
    for painter in painters:
        painter.close()


def row_of_the_falls(rows: dict[tuple[str, str], dict[str, str]], robot: str, condition: str, name: str) -> RowOfACard:
    row = rows[(robot, condition)]
    color = RED
    if float(row["percent_of_falls"]) <= MOST_PERCENT_OF_FALLS:
        color = GREEN
    return RowOfACard(name, color, f"{row['walks']}번 가운데 {row['falls']}번 넘어짐")


def cards_of(table: Path) -> tuple[numpy.ndarray, numpy.ndarray]:
    with table.open(encoding="utf-8") as file:
        rows = {(row["robot"], row["condition"]): row for row in csv.DictReader(file)}
    first = card(
        "Isaac Lab에서 배운 걷기를 MuJoCo로 옮기기",
        [
            RowOfACard(
                "무엇", BLUE, "한 시뮬레이터에서 배운 걷기 정책을, 다시 배우지 않고 다른 시뮬레이터에서 돌립니다."
            ),
            RowOfACard("정상이면", GREEN, "넘어지지 않고, 파란 화살표(실제)가 초록 화살표(명령)를 따라갑니다."),
            RowOfACard("문제이면", RED, "몸통이 바닥에 닿습니다. 배운 시뮬레이터에서만 되는 정책이라는 뜻입니다."),
            RowOfACard("볼 곳", BLUE, "머리 위의 두 화살표와, 그림 아래의 판정입니다."),
        ],
    )
    last = card(
        "결과와 뜻",
        [
            row_of_the_falls(rows, UNITREE_G1.name, AS_IT_IS, "G1, 그대로"),
            row_of_the_falls(rows, UNITREE_H1.name, AS_IT_IS, "H1, 그대로"),
            row_of_the_falls(rows, UNITREE_H1.name, ON_A_FIRM_FLOOR, "H1, 고친 뒤"),
            row_of_the_falls(rows, UNITREE_GO2.name, AS_IT_IS, "Go2, 그대로"),
            row_of_the_falls(rows, UNITREE_GO2.name, WITH_THE_DAMPING_OF_THE_MAKER, "Go2, 고친 뒤"),
            RowOfACard(
                "뜻",
                BLUE,
                "넘어진 까닭은 정책이 아니라 모델의 차이였습니다. H1은 발이 닿을 때 바닥이 눌리는 정도, "
                "Go2는 관절의 움직임을 늦추는 힘입니다.",
            ),
        ],
    )
    return first, last


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo로 옮긴 걷기의 영상을 만든다.")
    parser.add_argument("--table", type=Path, required=True, help="try_the_walk_in_mujoco.py가 쓴 walk_in_mujoco.csv")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    first, last = cards_of(arguments.table)
    video = ExplainedVideo(arguments.output)
    video.add(first, SECONDS_OF_THE_FIRST_CARD)
    for robot in (UNITREE_H1, UNITREE_G1):
        add_the_two_simulators(video, robot)
    add_the_two_dampings(video)
    add_the_push(video, [UNITREE_H1, UNITREE_G1])
    video.add(last, SECONDS_OF_THE_LAST_CARD)
    video.close()
    print(f"[영상] 저장: {arguments.output} ({video.number_of_frames / FRAMES_PER_SECOND:.1f}초)")


if __name__ == "__main__":
    main()
