"""실제 팔의 기록 위에 두 시뮬레이션을 겹쳐 보여 주는, 설명이 들어간 영상을 만든다.

왼쪽은 로봇 모델의 모터 값, 오른쪽은 기록에서 찾은 모터 값이다. 두 시뮬레이션은 실제 팔이 받은 명령을 그대로 받는다.
초록 팔은 실제 팔이 있던 위치(측정한 각도)이고, 노란 팔은 시뮬레이션이다. 두 손끝에 공을 표시하고, 1cm보다 멀어지면
빨간 선으로 잇는다. 모터의 값을 찾는 데 쓰지 않은 에피소드를 쓴다.

실행: MUJOCO_GL=egl python render_replay_video.py --motors <motors_of_the_real_arm.json>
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
from joint_record_replay import RecordReplay, build_arm_model
from joint_records_of_the_follower import JointRecord, load_real_arm_records, split_records
from motors_of_the_so101 import ROBOT_FILE_MOTORS, MotorValues, load_the_motors
from PIL import Image, ImageDraw
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS, SO101_MODEL_FILE, add_desk, add_light

HEADING = "시뮬레이션의 팔은 실제 팔처럼 움직이는가"
DEFAULT_EPISODE = 20
GHOST_ARM_PREFIX = "real_"
GHOST_ARM_COLOR = (0.10, 0.75, 0.35, 0.45)
VISUAL_GEOM_GROUP = 2
MATCH_THRESHOLD_CM = 1.0
BALL_RADIUS_M = 0.009
LINE_RADIUS_M = 0.004
REAL_ARM_BALL_COLOR = (0.10, 0.95, 0.40, 1.0)
SIMULATION_BALL_COLOR = (1.00, 0.85, 0.10, 1.0)
LINE_COLOR = (1.00, 0.05, 0.05, 1.0)
FRAMES_PER_STEP = 2
LAST_FRAME_DURATION_S = 1.5

VIEW_WIDTH_PX = 640
VIEW_HEIGHT_PX = 480
VIEW_TOP_PX = 126
VIEW_LOOK_AT_POINT = (0.17, 0.0, 0.12)
VIEW_DISTANCE_M = 0.52
VIEW_AZIMUTH_DEG = 120.0
VIEW_ELEVATION_DEG = -14.0


def build_model_with_ghost_arm() -> mujoco.MjModel:
    """책상 위의 팔 하나와, 실제 팔의 위치에 겹쳐 놓은 초록 팔 하나."""
    scene = mujoco.MjSpec.from_file(str(SO101_MODEL_FILE))
    add_desk(scene)
    add_light(scene.worldbody)
    shadow = mujoco.MjSpec.from_file(str(SO101_MODEL_FILE))
    for geom in shadow.geoms:
        if geom.group == VISUAL_GEOM_GROUP:
            geom.material = ""
            geom.rgba = GHOST_ARM_COLOR
    scene.attach(shadow, prefix=GHOST_ARM_PREFIX, frame=scene.worldbody.add_frame())
    return scene.compile()


class ReplayPanel:
    """영상의 반쪽: 한 모터 값으로 재생한 팔과, 실제 팔을 나타내는 초록 팔."""

    def __init__(self, model: mujoco.MjModel, title: str, record: JointRecord, motors: MotorValues) -> None:
        replay = RecordReplay([record])
        self.title = title
        self.simulation_positions = replay.replay_with_motors(motors)[0]
        self.real_arm_positions = record.measured
        self.simulated_hand_positions = replay.compute_hand_positions(self.simulation_positions)
        self.real_hand_positions = replay.compute_hand_positions(record.measured)
        self.centimeters_apart = replay.compute_hand_errors_cm([self.simulation_positions])
        self.max_error_so_far_cm = 0.0
        self.model = model
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)
        # 두 팔의 그림자가 겹치면 어느 팔의 그림자인지 알 수 없어서 끈다.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = VIEW_LOOK_AT_POINT
        self.camera.distance = VIEW_DISTANCE_M
        self.camera.azimuth = VIEW_AZIMUTH_DEG
        self.camera.elevation = VIEW_ELEVATION_DEG

    def render_image_at(self, step: int) -> numpy.ndarray:
        for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
            self.data.joint(name).qpos[0] = self.simulation_positions[step, joint]
            self.data.joint(GHOST_ARM_PREFIX + name).qpos[0] = self.real_arm_positions[step, joint]
        mujoco.mj_forward(self.model, self.data)
        self.max_error_so_far_cm = max(self.max_error_so_far_cm, float(self.centimeters_apart[step]))
        self.renderer.update_scene(self.data, camera=self.camera)
        self.draw_hand_markers(step)
        return self.renderer.render()

    def draw_hand_markers(self, step: int) -> None:
        """두 손끝에 공을 표시하고, 떨어져 있으면 선으로 잇는다."""
        real = self.real_hand_positions[step]
        simulated = self.simulated_hand_positions[step]
        scene = self.renderer.scene
        add_ball(scene, real, REAL_ARM_BALL_COLOR)
        add_ball(scene, simulated, SIMULATION_BALL_COLOR)
        if self.centimeters_apart[step] > MATCH_THRESHOLD_CM:
            add_line(scene, real, simulated)

    def get_text_and_color_at(self, step: int) -> tuple[str, tuple[int, int, int]]:
        apart = float(self.centimeters_apart[step])
        text = f"문제: 실제 팔의 손끝과 {apart:.1f}cm 떨어짐"
        if apart <= MATCH_THRESHOLD_CM:
            text = f"정상: 실제 팔과 겹침({apart:.1f}cm)"
        return text, choose_color(apart)


def add_ball(scene: mujoco.MjvScene, position: numpy.ndarray, color: tuple[float, ...]) -> None:
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        numpy.full(3, BALL_RADIUS_M),
        position,
        numpy.eye(3).ravel(),
        numpy.asarray(color, dtype=numpy.float32),
    )
    scene.ngeom += 1


def add_line(scene: mujoco.MjvScene, start_point: numpy.ndarray, end_point: numpy.ndarray) -> None:
    line = scene.geoms[scene.ngeom]
    color = numpy.asarray(LINE_COLOR, dtype=numpy.float32)
    mujoco.mjv_initGeom(
        line, mujoco.mjtGeom.mjGEOM_CAPSULE, numpy.zeros(3), numpy.zeros(3), numpy.eye(3).ravel(), color
    )
    mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_CAPSULE, LINE_RADIUS_M, start_point, end_point)
    scene.ngeom += 1


def choose_color(distance_cm: float) -> tuple[int, int, int]:
    """두 손끝이 1cm 안에 있으면 초록, 더 멀어지면 빨강."""
    if distance_cm <= MATCH_THRESHOLD_CM:
        return GREEN
    return RED


def draw_frame(panels: list[ReplayPanel], step: int) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(image)
    pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(27))
    text = "초록: 실제 팔 | 노랑: 같은 명령을 받은 시뮬레이션 | 빨간 선: 두 손끝의 차이 | 절반 속도"
    pen.text((14, 46), text, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * VIEW_WIDTH_PX
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        image.paste(Image.fromarray(panel.render_image_at(step)), (left, VIEW_TOP_PX))
        state_text, color = panel.get_text_and_color_at(step)
        top = VIEW_TOP_PX + VIEW_HEIGHT_PX + 8
        box = (left + 6, top, left + VIEW_WIDTH_PX - 6, top + 56)
        draw_a_filled_label(pen, box, state_text, color, bold_font(27))
        text = f"지금까지 가장 큰 차이: {panel.max_error_so_far_cm:.1f}cm"
        pen.text((left + 14, top + 66), text, fill=WHITE, font=regular_font(23))
    return numpy.asarray(image)


def compute_hand_error_cm(table: Path, part: str, name: str) -> float:
    """표에서 확인하는 쪽 기록의 손끝 오차(cm)를 읽는다."""
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["part"] == part and row["name"] == name:
                return float(row["validation_hand_error_cm"])
    raise ValueError(f"표에 그 줄이 없습니다: {part}, {name}")


def find_episode_record(episode_index: int) -> JointRecord:
    jaw = build_arm_model().joint(NAMES_OF_THE_ARM_JOINTS[-1]).range
    _, validation_records = split_records(load_real_arm_records((float(jaw[0]), float(jaw[1]))))
    for record in validation_records:
        if record.episode_index == episode_index:
            return record
    raise ValueError(f"모터의 값을 찾는 데 쓰지 않은 에피소드가 아닙니다: {episode_index}")


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 팔의 기록과 두 시뮬레이션을 겹쳐 보여 주는 영상을 만든다.")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=DEFAULT_EPISODE)
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    record = find_episode_record(arguments.episode)
    model = build_model_with_ghost_arm()
    robot_file_stiffness = ROBOT_FILE_MOTORS.stiffness[0]
    panels = [
        ReplayPanel(model, f"로봇 모델의 모터(버티는 힘 {robot_file_stiffness:.0f})", record, ROBOT_FILE_MOTORS),
        ReplayPanel(model, f"기록에서 찾은 모터(버티는 힘 {motors.stiffness[0]:.0f})", record, motors),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "실제 팔이 받은 명령을 시뮬레이션의 팔에 그대로 줍니다(12월 12일의 기록)."),
        RowOfACard(
            "다른 점",
            BLUE,
            "관절이 목표 위치를 버티는 힘(강성). 왼쪽은 로봇 모델의 값, 오른쪽은 기록에서 찾은 값입니다.",
        ),
        RowOfACard(
            "정상이면", GREEN, "노란 팔(시뮬레이션)이 초록 팔(실제 팔)과 겹칩니다. 두 손끝의 거리가 1cm 이하입니다."
        ),
        RowOfACard(
            "문제이면", RED, "두 손끝에 그린 공이 서로 떨어지고, 그 사이에 빨간 선이 생깁니다. 선의 길이가 오차입니다."
        ),
    ]
    video.add(card(HEADING, first_rows), duration_s=SECONDS_OF_THE_FIRST_CARD)
    for step in range(len(record.commands)):
        video.add(draw_frame(panels, step), duration_s=FRAMES_PER_STEP / CONTROL_STEPS_PER_SECOND)
    video.add(draw_frame(panels, len(record.commands) - 1), duration_s=LAST_FRAME_DURATION_S)
    before = compute_hand_error_cm(arguments.table, "robot file", "robot file")
    after = compute_hand_error_cm(arguments.table, "shape", "alike, own friction")
    times_weaker = robot_file_stiffness / motors.stiffness[0]
    final_rows = [
        RowOfACard("로봇 모델", choose_color(before), f"손끝의 차이 {before:.1f}cm(값을 찾는 데 쓰지 않은 기록 24개)."),
        RowOfACard("찾은 모터", choose_color(after), f"손끝의 차이 {after:.1f}cm. 기준은 1.0cm 이하."),
        RowOfACard("뜻", BLUE, f"실제 모터가 버티는 힘은 로봇 모델에 적힌 값의 {times_weaker:.0f}분의 1쯤입니다."),
        RowOfACard("다음", LESS_DARK, "찾은 모터 값으로 정책을 다시 평가하고, 다시 학습시킵니다."),
    ]
    video.add(card("결과: 시뮬레이션의 팔과 실제 팔의 차이", final_rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
