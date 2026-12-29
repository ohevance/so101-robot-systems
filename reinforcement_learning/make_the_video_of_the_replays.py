"""실제 팔의 기록과 두 시뮬레이션을 겹쳐 돌린, 설명이 들어간 영상을 만든다.

왼쪽은 로봇 파일의 모터, 오른쪽은 기록에서 찾은 모터다. 두 시뮬레이션은 실제 팔이 받은 명령을 그대로 받는다.
초록 팔은 실제 팔이 있던 자리(잰 각도)이고, 노란 팔은 시뮬레이션이다. 두 손끝에 공을 달고, 1cm보다 벌어지면
빨간 선으로 잇는다. 에피소드는 모터의 값을 찾는 데 쓰지 않은 것이다.

실행: MUJOCO_GL=egl python make_the_video_of_the_replays.py --motors <motors_of_the_real_arm.json>
      --table <errors_of_the_replays.csv> --output <영상 파일> [--episode 20]
"""

import argparse
import csv
from pathlib import Path

import mujoco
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
from joint_records_of_the_follower import JointRecord, halves_of, records_of_the_real_arm
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorValues, load_the_motors
from PIL import Image, ImageDraw
from replay_of_the_joint_records import ReplayOfTheRecords, model_of_the_arm_alone
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import FILE_OF_THE_SO101_MODEL, NAMES_OF_THE_ARM_JOINTS, add_the_desk, add_the_light

HEADING = "시뮬레이션의 팔은 실제 팔처럼 움직이는가"
DEFAULT_EPISODE = 20
PREFIX_OF_THE_SHADOW = "real_"
COLOR_OF_THE_SHADOW = (0.10, 0.75, 0.35, 0.45)
GROUP_OF_THE_VISIBLE_SHAPES = 2
FARTHEST_DISTANCE_OF_A_MATCH_IN_CENTIMETERS = 1.0
RADIUS_OF_A_BALL = 0.009
RADIUS_OF_THE_LINE = 0.004
COLOR_OF_THE_BALL_OF_THE_REAL_ARM = (0.10, 0.95, 0.40, 1.0)
COLOR_OF_THE_BALL_OF_THE_SIMULATION = (1.00, 0.85, 0.10, 1.0)
COLOR_OF_THE_LINE = (1.00, 0.05, 0.05, 1.0)
FRAMES_FOR_ONE_STEP = 2
SECONDS_TO_HOLD_THE_END = 1.5

WIDTH_OF_A_VIEW = 640
HEIGHT_OF_A_VIEW = 480
TOP_OF_THE_VIEWS = 126
POINT_THE_VIEW_LOOKS_AT = (0.17, 0.0, 0.12)
DISTANCE_OF_THE_VIEW = 0.52
ANGLE_OF_THE_VIEW = 120.0
ELEVATION_OF_THE_VIEW = -14.0


def model_with_a_shadow() -> mujoco.MjModel:
    """책상 위의 팔 하나와, 같은 자리에 겹쳐 놓은 초록 그림자 팔 하나."""
    scene = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
    add_the_desk(scene)
    add_the_light(scene.worldbody)
    shadow = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
    for geom in shadow.geoms:
        if geom.group == GROUP_OF_THE_VISIBLE_SHAPES:
            geom.material = ""
            geom.rgba = COLOR_OF_THE_SHADOW
    scene.attach(shadow, prefix=PREFIX_OF_THE_SHADOW, frame=scene.worldbody.add_frame())
    return scene.compile()


class PanelOfAReplay:
    """영상의 반쪽: 한 모터로 다시 돌린 팔과 실제 팔의 그림자."""

    def __init__(self, model: mujoco.MjModel, title: str, record: JointRecord, motors: MotorValues) -> None:
        replay = ReplayOfTheRecords([record])
        self.title = title
        self.angles_of_the_simulation = replay.angles_with(motors)[0]
        self.angles_of_the_real_arm = record.measured
        self.places_of_the_simulated_hand = replay.places_of_the_hand(self.angles_of_the_simulation)
        self.places_of_the_real_hand = replay.places_of_the_hand(record.measured)
        self.centimeters_apart = replay.errors_of_the_hand_in_centimeters([self.angles_of_the_simulation])
        self.farthest_so_far = 0.0
        self.model = model
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)
        # 두 팔의 그림자가 겹치면 어느 팔의 것인지 알 수 없어 끈다.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = POINT_THE_VIEW_LOOKS_AT
        self.camera.distance = DISTANCE_OF_THE_VIEW
        self.camera.azimuth = ANGLE_OF_THE_VIEW
        self.camera.elevation = ELEVATION_OF_THE_VIEW

    def picture_at(self, step: int) -> numpy.ndarray:
        for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
            self.data.joint(name).qpos[0] = self.angles_of_the_simulation[step, joint]
            self.data.joint(PREFIX_OF_THE_SHADOW + name).qpos[0] = self.angles_of_the_real_arm[step, joint]
        mujoco.mj_forward(self.model, self.data)
        self.farthest_so_far = max(self.farthest_so_far, float(self.centimeters_apart[step]))
        self.renderer.update_scene(self.data, camera=self.camera)
        self.mark_the_hands(step)
        return self.renderer.render()

    def mark_the_hands(self, step: int) -> None:
        """두 손끝에 공을 달고, 벌어져 있으면 선으로 잇는다."""
        real = self.places_of_the_real_hand[step]
        simulated = self.places_of_the_simulated_hand[step]
        scene = self.renderer.scene
        add_a_ball(scene, real, COLOR_OF_THE_BALL_OF_THE_REAL_ARM)
        add_a_ball(scene, simulated, COLOR_OF_THE_BALL_OF_THE_SIMULATION)
        if self.centimeters_apart[step] > FARTHEST_DISTANCE_OF_A_MATCH_IN_CENTIMETERS:
            add_a_line(scene, real, simulated)

    def words_and_color_at(self, step: int) -> tuple[str, tuple[int, int, int]]:
        apart = float(self.centimeters_apart[step])
        words = f"문제: 실제 팔과 {apart:.1f}cm 벌어짐"
        if apart <= FARTHEST_DISTANCE_OF_A_MATCH_IN_CENTIMETERS:
            words = f"정상: 실제 팔과 겹침({apart:.1f}cm)"
        return words, color_of(apart)


def add_a_ball(scene: mujoco.MjvScene, place: numpy.ndarray, color: tuple[float, ...]) -> None:
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        numpy.full(3, RADIUS_OF_A_BALL),
        place,
        numpy.eye(3).ravel(),
        numpy.asarray(color, dtype=numpy.float32),
    )
    scene.ngeom += 1


def add_a_line(scene: mujoco.MjvScene, start: numpy.ndarray, end: numpy.ndarray) -> None:
    line = scene.geoms[scene.ngeom]
    color = numpy.asarray(COLOR_OF_THE_LINE, dtype=numpy.float32)
    mujoco.mjv_initGeom(
        line, mujoco.mjtGeom.mjGEOM_CAPSULE, numpy.zeros(3), numpy.zeros(3), numpy.eye(3).ravel(), color
    )
    mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_CAPSULE, RADIUS_OF_THE_LINE, start, end)
    scene.ngeom += 1


def color_of(centimeters_apart: float) -> tuple[int, int, int]:
    """손끝이 1cm 안에서 겹치면 초록, 더 벌어지면 빨강."""
    if centimeters_apart <= FARTHEST_DISTANCE_OF_A_MATCH_IN_CENTIMETERS:
        return GREEN
    return RED


def frame_of(panels: list[PanelOfAReplay], step: int) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(27))
    words = "초록: 실제 팔 | 노랑: 같은 명령을 받은 시뮬레이션 | 빨간 선: 두 손끝이 벌어진 만큼 | 절반 빠르기"
    pen.text((14, 46), words, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * WIDTH_OF_A_VIEW
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        picture.paste(Image.fromarray(panel.picture_at(step)), (left, TOP_OF_THE_VIEWS))
        words_of_the_state, color = panel.words_and_color_at(step)
        top = TOP_OF_THE_VIEWS + HEIGHT_OF_A_VIEW + 8
        box = (left + 6, top, left + WIDTH_OF_A_VIEW - 6, top + 56)
        draw_a_filled_label(pen, box, words_of_the_state, color, bold_font(27))
        words = f"지금까지 가장 크게 벌어진 거리: {panel.farthest_so_far:.1f}cm"
        pen.text((left + 14, top + 66), words, fill=WHITE, font=regular_font(23))
    return numpy.asarray(picture)


def error_of_the_hand_in(table: Path, part: str, name: str) -> float:
    """표에서, 확인하는 쪽 기록의 손끝 오차(cm)."""
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["part"] == part and row["name"] == name:
                return float(row["hand_in_centimeters_where_it_was_checked"])
    raise ValueError(f"표에 그 줄이 없습니다: {part}, {name}")


def record_of_the_episode(number: int) -> JointRecord:
    jaw = model_of_the_arm_alone().joint(NAMES_OF_THE_ARM_JOINTS[-1]).range
    _, to_check = halves_of(records_of_the_real_arm((float(jaw[0]), float(jaw[1]))))
    for record in to_check:
        if record.number_of_the_episode == number:
            return record
    raise ValueError(f"모터의 값을 찾는 데 쓰지 않은 에피소드가 아닙니다: {number}")


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 팔의 기록과 두 시뮬레이션을 겹친 영상을 만든다.")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=DEFAULT_EPISODE)
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    record = record_of_the_episode(arguments.episode)
    model = model_with_a_shadow()
    stiffness_of_the_robot_file = MOTORS_OF_THE_ROBOT_FILE.stiffness[0]
    panels = [
        PanelOfAReplay(
            model, f"로봇 파일의 모터(버티는 힘 {stiffness_of_the_robot_file:.0f})", record, MOTORS_OF_THE_ROBOT_FILE
        ),
        PanelOfAReplay(model, f"기록에서 찾은 모터(버티는 힘 {motors.stiffness[0]:.0f})", record, motors),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "실제 팔이 받은 명령을 시뮬레이션의 팔에 그대로 줍니다(12월 12일의 기록)."),
        RowOfACard("다른 점", BLUE, "제자리를 버티는 힘(강성). 왼쪽은 로봇 파일, 오른쪽은 기록에서 찾은 값."),
        RowOfACard("정상이면", GREEN, "노란 팔(시뮬레이션)이 초록 팔(실제 팔)과 겹칩니다. 손끝이 1cm 안입니다."),
        RowOfACard("문제이면", RED, "두 손끝의 공이 벌어지고 빨간 선이 생깁니다. 선의 길이가 틀린 만큼입니다."),
    ]
    video.add(card(HEADING, first_rows), seconds=SECONDS_OF_THE_FIRST_CARD)
    for step in range(len(record.commands)):
        video.add(frame_of(panels, step), seconds=FRAMES_FOR_ONE_STEP / CONTROL_STEPS_PER_SECOND)
    video.add(frame_of(panels, len(record.commands) - 1), seconds=SECONDS_TO_HOLD_THE_END)
    before = error_of_the_hand_in(arguments.table, "robot file", "robot file")
    after = error_of_the_hand_in(arguments.table, "shape", "alike, own friction")
    times_weaker = stiffness_of_the_robot_file / motors.stiffness[0]
    last_rows = [
        RowOfACard("로봇 파일", color_of(before), f"손끝이 {before:.1f}cm 벌어짐(값을 찾는 데 쓰지 않은 기록 24개)."),
        RowOfACard("찾은 모터", color_of(after), f"손끝이 {after:.1f}cm 벌어짐. 기준은 1.0cm 이하."),
        RowOfACard("뜻", BLUE, f"실제 모터가 버티는 힘은 로봇 파일에 적힌 값의 {times_weaker:.0f}분의 1쯤입니다."),
        RowOfACard("다음", LESS_DARK, "정책은 찾은 모터로 다시 시험하고, 다시 가르칩니다."),
    ]
    video.add(card("결과: 실제 팔과의 차이", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
