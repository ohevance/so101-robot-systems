"""과제 환경(so101_table_environment.py)을 돌려 보고 숫자, 그림, 영상을 남긴다.

1. 환경의 크기를 찍고 Gymnasium의 환경 검사(check_env)를 돌린다.
2. 제어 주기를 만드는 두 방법(계산 간격 1/300초 × 10스텝, 0.005초 × 7스텝)의 속도를 잰다.
3. 시작 자세가 버티는지, 팔이 블록에 닿은 것을 알아채는지 본다.
4. 무작위 행동으로 한 시도(40초)를 끝까지 돌려 걸린 시간을 잰다.
5. 자동 판정의 세 경우를 돌려 영상과 그림으로 남긴다: 블록을 상자 위에서 떨어뜨림, 상자 옆에 떨어뜨림, 무작위 행동.
   영상의 아래 띠에 그 순간의 판정이 찍힌다. 첫 경우의 블록 높이와 판정은 CSV로도 남긴다.

실행: python look_at_the_table_environment.py --output-folder <폴더>
화면 없이 그린다. 그리는 방식은 환경 변수 MUJOCO_GL(egl, osmesa, glfw)로 고른다.
"""

import argparse
import csv
import math
import re
import subprocess
import time
import warnings
from pathlib import Path

import mujoco
import numpy
from gymnasium.utils.env_checker import check_env
from look_at_the_table_scene import camera_that_sees_the_whole_desk
from PIL import Image, ImageDraw, ImageFont
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    CONTROL_STEPS_PER_SECOND,
    HEIGHT_OF_A_PICTURE,
    NUMBER_OF_JOINTS,
    NUMBER_OF_OBSERVED_VALUES,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    SECONDS_OF_ONE_TRIAL,
    START_POSE_OF_THE_ARM_IN_RADIANS,
    WIDTH_OF_A_PICTURE,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from so101_table_judgment import HEIGHT_OF_THE_RIM_OF_THE_BOX, inner_limits_of_the_box
from so101_table_scene import (
    CENTER_OF_THE_BOX,
    NAME_OF_THE_TOP_CAMERA,
    NAME_OF_THE_WRIST_CAMERA,
    SIDE_OF_THE_BLOCK,
    THICKNESS_OF_THE_BOX_WALL,
    build_the_table_scene,
    position_of_the_block,
    position_of_the_gripper,
    put_the_block_at,
)

# 제어 주기를 만드는 다른 방법: 로봇 파일의 계산 간격(0.005초)을 그대로 두고 7스텝마다 명령한다(0.035초, 28.57Hz).
SECONDS_OF_ONE_PHYSICS_STEP_OF_THE_ROBOT_FILE = 0.005
PHYSICS_STEPS_PER_CONTROL_STEP_WITH_THE_STEP_OF_THE_ROBOT_FILE = 7

NUMBER_OF_CONTROL_STEPS_FOR_THE_SPEED_MEASUREMENT = 3000
SEED_OF_THE_RANDOM_ACTIONS = 0
SECONDS_TO_WATCH_THE_START_POSE = 3
SECONDS_TO_WATCH_A_BLOCK_NEXT_TO_THE_BOX = 2
SECONDS_TO_SHOW_THE_END_OF_A_CASE = 1

# 판정의 경우에서 블록을 놓는 자리다. 상자의 벽 윗면보다 5cm 위에서 떨어뜨린다.
# 상자 옆은 벽의 바깥 면에서 5cm 떨어진 곳이다.
HEIGHT_ABOVE_THE_RIM_TO_DROP_THE_BLOCK_FROM = 0.05
DISTANCE_FROM_THE_WALL_TO_A_BLOCK_NEXT_TO_THE_BOX = 0.05
PLACE_OF_THE_BLOCK_BEFORE_IT_IS_MOVED = 2
PLACE_OF_THE_BLOCK_FOR_THE_RANDOM_ACTIONS = 3

# 영상의 한 장: 그림 세 장(전체, 위쪽 카메라, 손목 카메라)을 옆으로 붙이고,
# 그 아래에 판정의 글 두 줄을 찍은 띠를 붙인다.
NUMBER_OF_VIEWS = 3
HEIGHT_OF_THE_LABEL_STRIP = 60
WIDTH_OF_THE_VIDEO = WIDTH_OF_A_PICTURE * NUMBER_OF_VIEWS
HEIGHT_OF_THE_VIDEO = HEIGHT_OF_A_PICTURE + HEIGHT_OF_THE_LABEL_STRIP
SIZE_OF_THE_LABEL_TEXT = 22
LEFT_EDGE_OF_THE_LABEL_TEXT = 12
TOP_OF_THE_FIRST_LINE = 4
TOP_OF_THE_SECOND_LINE = 31
COLOR_OF_THE_LABEL_STRIP = (20, 20, 20)
COLOR_OF_THE_LABEL_TEXT = (255, 255, 255)
SECONDS_TO_WAIT_FOR_FFMPEG = 60

NAME_OF_THE_VIDEO = "judgment_of_the_block.mp4"
NAME_OF_THE_TABLE_OF_THE_DROPPED_BLOCK = "judgment_of_a_dropped_block.csv"
COLUMNS_OF_THE_TABLE_OF_THE_DROPPED_BLOCK = (
    "seconds",
    "height_of_the_block_m",
    "is_between_the_walls",
    "is_below_the_rim",
    "is_released_by_the_arm",
    "is_in_the_box",
)

MILLIMETERS_PER_METER = 1000.0

# Gymnasium은 경고의 글에 터미널의 색 코드를 넣는다. 화면의 글을 파일로 남길 때 읽기 어려워서 뺀다.
TERMINAL_COLOR_CODE = re.compile(r"\x1b\[[0-9;]*m")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="과제 환경을 돌려 보고 숫자, 그림, 영상을 남긴다.")
    parser.add_argument("--output-folder", type=Path, default=Path("output"), help="그림과 영상을 둘 폴더")
    parser.add_argument(
        "--seconds-of-random-actions", type=float, default=5.0, help="영상에 넣을 무작위 행동의 시간(초)"
    )
    return parser.parse_args()


def yes_or_no(*, value: bool) -> str:
    """영상의 띠에 찍는 말이다. 띠의 글꼴에는 한글이 없어 영어로 적는다."""
    if value:
        return "yes"
    return "no"


def yes_or_no_in_korean(*, value: bool) -> str:
    """화면에 찍는 말이다."""
    if value:
        return "예"
    return "아니오"


def print_the_facts_of_the_environment() -> None:
    print("[환경] 블록을 집어 상자에 넣기")
    print(f"  관측 {NUMBER_OF_OBSERVED_VALUES}개, 행동 {NUMBER_OF_JOINTS}개(-1에서 1 사이, 관절의 목표 각도로 옮김)")
    print(
        f"  제어 1초에 {CONTROL_STEPS_PER_SECOND}번: 계산 간격 {SECONDS_OF_ONE_PHYSICS_STEP:.6f}초 × "
        f"{PHYSICS_STEPS_PER_CONTROL_STEP}스텝"
    )
    print(f"  한 시도 {SECONDS_OF_ONE_TRIAL}초(제어 {CONTROL_STEPS_OF_ONE_TRIAL}번)")


def check_the_environment(environment: So101TableEnvironment) -> None:
    """Gymnasium의 환경 검사를 돌린다. 규칙에 어긋나면 여기서 예외로 멈춘다. 경고는 세어서 찍는다."""
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        check_env(environment, skip_render_check=True)
    print(f"[검사] Gymnasium의 환경 검사(check_env) 통과, 경고 {len(caught_warnings)}개")
    for caught_warning in caught_warnings:
        text_of_the_warning = TERMINAL_COLOR_CODE.sub("", str(caught_warning.message))
        first_line_of_the_warning = text_of_the_warning.splitlines()[0]
        print(f"  경고: {first_line_of_the_warning}")


def control_steps_per_second_of(model: mujoco.MjModel, physics_steps_per_control_step: int) -> float:
    """무작위 목표 각도를 제어 스텝마다 주면서, 이 PC에서 제어 스텝이 1초에 몇 번 도는지 잰다.

    팔은 로봇 파일의 처음 자세(관절이 모두 0)에서 시작한다.
    """
    data = mujoco.MjData(model)
    generator = numpy.random.default_rng(SEED_OF_THE_RANDOM_ACTIONS)
    lowest_targets = model.actuator_ctrlrange[:, 0]
    highest_targets = model.actuator_ctrlrange[:, 1]

    started_at = time.monotonic()
    for _ in range(NUMBER_OF_CONTROL_STEPS_FOR_THE_SPEED_MEASUREMENT):
        data.ctrl[:] = generator.uniform(lowest_targets, highest_targets)
        mujoco.mj_step(model, data, nstep=physics_steps_per_control_step)
    elapsed_seconds = time.monotonic() - started_at
    return NUMBER_OF_CONTROL_STEPS_FOR_THE_SPEED_MEASUREMENT / elapsed_seconds


def print_one_control_period(
    name_of_the_method: str, model: mujoco.MjModel, physics_steps_per_control_step: int
) -> None:
    seconds_of_one_control_step = model.opt.timestep * physics_steps_per_control_step
    control_steps_per_second = control_steps_per_second_of(model, physics_steps_per_control_step)
    times_faster_than_real_time = control_steps_per_second * seconds_of_one_control_step
    print(
        f"  {name_of_the_method}: 제어 주기 {1.0 / seconds_of_one_control_step:.2f}Hz, "
        f"1초에 제어 {control_steps_per_second:,.0f}번(실제 시간의 {times_faster_than_real_time:.1f}배)"
    )


def compare_the_two_control_periods() -> None:
    """실제 팔의 데이터와 같은 30Hz가 나오는 방법과, 로봇 파일의 계산 간격을 그대로 두는 방법의 속도를 잰다."""
    print(f"[제어 주기] 두 방법을 같은 무작위 목표 {NUMBER_OF_CONTROL_STEPS_FOR_THE_SPEED_MEASUREMENT:,}번으로 잼")
    print_one_control_period(
        "계산 간격 1/300초 × 10스텝(이 환경이 쓰는 것)",
        build_the_model_of_the_environment(),
        PHYSICS_STEPS_PER_CONTROL_STEP,
    )
    model_with_the_step_of_the_robot_file = build_the_table_scene()
    step_of_the_robot_file = model_with_the_step_of_the_robot_file.opt.timestep
    if not math.isclose(step_of_the_robot_file, SECONDS_OF_ONE_PHYSICS_STEP_OF_THE_ROBOT_FILE):
        message = f"로봇 파일의 계산 간격이 0.005초가 아닙니다: {step_of_the_robot_file}"
        raise RuntimeError(message)
    print_one_control_period(
        "계산 간격 0.005초 × 7스텝(로봇 파일 그대로)",
        model_with_the_step_of_the_robot_file,
        PHYSICS_STEPS_PER_CONTROL_STEP_WITH_THE_STEP_OF_THE_ROBOT_FILE,
    )


def watch_the_start_pose(environment: So101TableEnvironment) -> None:
    """시작 자세를 유지하는 행동만 주면서 팔과 블록이 가만히 있는지 본다."""
    environment.reset(options={"place_of_the_block": PLACE_OF_THE_BLOCK_BEFORE_IT_IS_MOVED})
    block_at_the_start = numpy.array(position_of_the_block(environment.data))
    action = environment.action_that_keeps_the_start_pose()
    for _ in range(SECONDS_TO_WATCH_THE_START_POSE * CONTROL_STEPS_PER_SECOND):
        observation, _, _, _, _ = environment.step(action)

    largest_change_in_radians = numpy.max(numpy.abs(observation[:NUMBER_OF_JOINTS] - START_POSE_OF_THE_ARM_IN_RADIANS))
    distance_the_block_moved = numpy.linalg.norm(
        numpy.array(position_of_the_block(environment.data)) - block_at_the_start
    )
    gripper_x, gripper_y, gripper_z = position_of_the_gripper(environment.data)
    print(f"[시작 자세] {SECONDS_TO_WATCH_THE_START_POSE}초 동안 그대로 둠")
    print(f"  관절이 가장 많이 움직인 각도: {math.degrees(largest_change_in_radians):.3f}도")
    print(f"  블록이 움직인 거리: {distance_the_block_moved * MILLIMETERS_PER_METER:.2f}mm")
    print(f"  그리퍼의 자리: x {gripper_x:.3f}, y {gripper_y:.3f}, z {gripper_z:.3f}")


def show_whether_the_arm_touching_the_block_is_noticed(environment: So101TableEnvironment) -> None:
    """블록을 블록 자리에 둘 때와 그리퍼에 겹쳐 둘 때, 팔이 블록에 닿았다고 읽는지 찍는다."""
    environment.reset(options={"place_of_the_block": PLACE_OF_THE_BLOCK_BEFORE_IT_IS_MOVED})
    touches_on_the_place = environment.arm_touches_the_block()
    put_the_block_at(environment.model, environment.data, position_of_the_gripper(environment.data))
    touches_at_the_gripper = environment.arm_touches_the_block()
    print("[닿음] 팔이 블록에 닿았는지 읽기")
    print(f"  블록을 2번 자리에 둠: {yes_or_no_in_korean(value=touches_on_the_place)}")
    print(f"  블록을 그리퍼에 겹쳐 둠: {yes_or_no_in_korean(value=touches_at_the_gripper)}")


def run_one_whole_trial_with_random_actions(environment: So101TableEnvironment) -> None:
    """무작위 행동으로 한 시도를 끝까지 돌려, 끝난 이유와 걸린 시간을 찍는다."""
    environment.reset(
        seed=SEED_OF_THE_RANDOM_ACTIONS, options={"place_of_the_block": PLACE_OF_THE_BLOCK_FOR_THE_RANDOM_ACTIONS}
    )
    generator = numpy.random.default_rng(SEED_OF_THE_RANDOM_ACTIONS)
    terminated = False
    truncated = False
    number_of_control_steps = 0

    started_at = time.monotonic()
    while not terminated and not truncated:
        action = generator.uniform(-1.0, 1.0, size=NUMBER_OF_JOINTS)
        observation, reward, terminated, truncated, information = environment.step(action)
        number_of_control_steps += 1
    elapsed_seconds = time.monotonic() - started_at

    times_faster_than_real_time = information["seconds_of_the_trial"] / elapsed_seconds
    print("[시도] 무작위 행동으로 한 시도를 끝까지 돌림")
    print(f"  제어 {number_of_control_steps:,}번, 시뮬레이션의 시간 {information['seconds_of_the_trial']:.1f}초")
    print(f"  40초가 지나 끝남(truncated): {yes_or_no_in_korean(value=truncated)}")
    print(f"  성공으로 끝남(terminated): {yes_or_no_in_korean(value=terminated)}")
    print(f"  성공: {yes_or_no_in_korean(value=information['is_success'])}, 마지막 보상: {reward:.0f}")
    print(f"  걸린 시간: {elapsed_seconds:.2f}초(실제 시간의 {times_faster_than_real_time:.0f}배)")
    every_observed_value_is_finite = bool(numpy.all(numpy.isfinite(observation)))
    print(f"  관측의 값이 모두 유한함: {yes_or_no_in_korean(value=every_observed_value_is_finite)}")


def ffmpeg_that_writes(file_of_the_video: Path) -> subprocess.Popen:
    """표준 입력으로 받은 RGB 그림들을 H.264 MP4로 쓰는 ffmpeg를 띄운다. 1초에 제어 주기와 같은 30장이다."""
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH_OF_THE_VIDEO}x{HEIGHT_OF_THE_VIDEO}",
        "-r",
        str(CONTROL_STEPS_PER_SECOND),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(file_of_the_video),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


class VideoOfTheJudgment:
    """세 방향의 그림과 판정의 글을 한 장으로 붙여 영상 파일에 이어 쓴다.

    ffmpeg 프로세스를 갖고 있다가 close에서 끝낸다.
    """

    def __init__(self, file_of_the_video: Path, overview: mujoco.MjvCamera) -> None:
        self.file_of_the_video = file_of_the_video
        self.overview = overview
        self.font = ImageFont.load_default(size=SIZE_OF_THE_LABEL_TEXT)
        self.ffmpeg = ffmpeg_that_writes(file_of_the_video)
        self.number_of_frames = 0
        self.last_frame = numpy.zeros((HEIGHT_OF_THE_VIDEO, WIDTH_OF_THE_VIDEO, 3), dtype=numpy.uint8)

    def add_a_frame(self, environment: So101TableEnvironment, first_line: str, second_line: str) -> None:
        """지금의 장면을 세 방향에서 그리고, 아래 띠에 글 두 줄을 찍어 영상에 한 장 더한다."""
        pictures = []
        for camera in (self.overview, NAME_OF_THE_TOP_CAMERA, NAME_OF_THE_WRIST_CAMERA):
            pictures.append(environment.picture_from_the_camera(camera))
        strip = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_LABEL_STRIP), COLOR_OF_THE_LABEL_STRIP)
        pen = ImageDraw.Draw(strip)
        pen.text(
            (LEFT_EDGE_OF_THE_LABEL_TEXT, TOP_OF_THE_FIRST_LINE),
            first_line,
            fill=COLOR_OF_THE_LABEL_TEXT,
            font=self.font,
        )
        pen.text(
            (LEFT_EDGE_OF_THE_LABEL_TEXT, TOP_OF_THE_SECOND_LINE),
            second_line,
            fill=COLOR_OF_THE_LABEL_TEXT,
            font=self.font,
        )
        self.last_frame = numpy.concatenate([numpy.concatenate(pictures, axis=1), numpy.asarray(strip)], axis=0)
        self.write_the_last_frame()

    def write_the_last_frame(self) -> None:
        self.ffmpeg.stdin.write(self.last_frame.tobytes())
        self.number_of_frames += 1

    def hold_the_last_frame_for(self, seconds: int) -> None:
        """마지막 장을 그 시간만큼 되풀이해, 한 경우의 끝을 읽을 시간을 준다."""
        for _ in range(seconds * CONTROL_STEPS_PER_SECOND):
            self.write_the_last_frame()

    def save_the_last_frame_as(self, file_of_the_picture: Path) -> None:
        Image.fromarray(self.last_frame).save(file_of_the_picture)
        print(f"  그림 저장: {file_of_the_picture}")

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        exit_code_of_ffmpeg = self.ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
        if exit_code_of_ffmpeg != 0:
            message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code_of_ffmpeg})."
            raise RuntimeError(message)
        seconds_of_the_video = self.number_of_frames / CONTROL_STEPS_PER_SECOND
        print(
            f"[영상] 저장: {self.file_of_the_video} ({seconds_of_the_video:.1f}초, 1초에 {CONTROL_STEPS_PER_SECOND}장, "
            f"{WIDTH_OF_THE_VIDEO}×{HEIGHT_OF_THE_VIDEO})"
        )


def line_of_the_judgment(information: dict[str, object]) -> str:
    """영상의 아래 띠에 찍는 둘째 줄: 시도의 시간과 판정의 세 조건, 그리고 그 결론."""
    return (
        f"t = {information['seconds_of_the_trial']:5.2f} s    "
        f"between the walls: {yes_or_no(value=information['is_between_the_walls'])}    "
        f"below the rim: {yes_or_no(value=information['is_below_the_rim'])}    "
        f"released: {yes_or_no(value=information['is_released_by_the_arm'])}    "
        f"IN THE BOX: {yes_or_no(value=information['is_success'])}"
    )


def position_above_the_middle_of_the_box() -> tuple[float, float, float]:
    x_of_the_box, y_of_the_box = CENTER_OF_THE_BOX
    return x_of_the_box, y_of_the_box, HEIGHT_OF_THE_RIM_OF_THE_BOX + HEIGHT_ABOVE_THE_RIM_TO_DROP_THE_BLOCK_FROM


def position_above_the_desk_next_to_the_box() -> tuple[float, float, float]:
    """상자에서 팔 쪽으로, 벽의 바깥 면에서 5cm 떨어진 곳의 위다. 높이는 상자 위에서 떨어뜨릴 때와 같다."""
    _, y_of_the_box = CENTER_OF_THE_BOX
    outer_face_of_the_wall_near_the_arm = inner_limits_of_the_box().lowest_x - THICKNESS_OF_THE_BOX_WALL
    x_next_to_the_box = (
        outer_face_of_the_wall_near_the_arm - DISTANCE_FROM_THE_WALL_TO_A_BLOCK_NEXT_TO_THE_BOX - SIDE_OF_THE_BLOCK / 2
    )
    return x_next_to_the_box, y_of_the_box, HEIGHT_OF_THE_RIM_OF_THE_BOX + HEIGHT_ABOVE_THE_RIM_TO_DROP_THE_BLOCK_FROM


def run_the_case_of_a_block_dropped_above_the_box(
    environment: So101TableEnvironment, video: VideoOfTheJudgment, output_folder: Path
) -> None:
    """블록을 상자 위에서 떨어뜨린다. 블록이 상자 안에 1초 동안 있으면 환경이 시도를 성공으로 끝낸다."""
    title = "case 1: the block is dropped above the box"
    environment.reset(options={"place_of_the_block": PLACE_OF_THE_BLOCK_BEFORE_IT_IS_MOVED})
    put_the_block_at(environment.model, environment.data, position_above_the_middle_of_the_box())
    action = environment.action_that_keeps_the_start_pose()
    rows_of_the_table = []
    seconds_when_first_in_the_box = math.nan
    terminated = False
    truncated = False

    while not terminated and not truncated:
        _, reward, terminated, truncated, information = environment.step(action)
        _, _, height_of_the_block = position_of_the_block(environment.data)
        rows_of_the_table.append(
            (
                f"{information['seconds_of_the_trial']:.4f}",
                f"{height_of_the_block:.5f}",
                yes_or_no(value=information["is_between_the_walls"]),
                yes_or_no(value=information["is_below_the_rim"]),
                yes_or_no(value=information["is_released_by_the_arm"]),
                yes_or_no(value=information["is_success"]),
            )
        )
        if information["is_success"] and math.isnan(seconds_when_first_in_the_box):
            seconds_when_first_in_the_box = information["seconds_of_the_trial"]
        video.add_a_frame(environment, title, line_of_the_judgment(information))

    ending = f"{title}    trial ended: terminated {yes_or_no(value=terminated)}, reward {reward:.0f}"
    video.add_a_frame(environment, ending, line_of_the_judgment(information))
    video.hold_the_last_frame_for(SECONDS_TO_SHOW_THE_END_OF_A_CASE)

    block_x, block_y, block_z = position_of_the_block(environment.data)
    print("[판정 1] 블록을 상자의 벽 윗면보다 5cm 위에서 떨어뜨림")
    print(f"  '상자 안'이 처음 참이 된 때: {seconds_when_first_in_the_box:.2f}초")
    print(f"  시도가 끝난 때: {information['seconds_of_the_trial']:.2f}초")
    print(f"  성공으로 끝남(terminated): {yes_or_no_in_korean(value=terminated)}, 보상 {reward:.0f}")
    print(f"  블록의 자리: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")
    video.save_the_last_frame_as(output_folder / "judgment_case_1_dropped_above_the_box.png")

    file_of_the_table = output_folder / NAME_OF_THE_TABLE_OF_THE_DROPPED_BLOCK
    with file_of_the_table.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow(COLUMNS_OF_THE_TABLE_OF_THE_DROPPED_BLOCK)
        writer.writerows(rows_of_the_table)
    print(f"  표 저장: {file_of_the_table} ({len(rows_of_the_table)}줄)")


def run_the_case_of_a_block_dropped_next_to_the_box(
    environment: So101TableEnvironment, video: VideoOfTheJudgment, output_folder: Path
) -> None:
    """블록을 상자 옆의 책상 위에 떨어뜨린다. 벽 사이가 아니므로 "상자 안"이 되지 않는다."""
    title = "case 2: the block is dropped next to the box"
    environment.reset(options={"place_of_the_block": PLACE_OF_THE_BLOCK_BEFORE_IT_IS_MOVED})
    put_the_block_at(environment.model, environment.data, position_above_the_desk_next_to_the_box())
    action = environment.action_that_keeps_the_start_pose()
    number_of_steps_in_the_box = 0

    for _ in range(SECONDS_TO_WATCH_A_BLOCK_NEXT_TO_THE_BOX * CONTROL_STEPS_PER_SECOND):
        _, _, _, _, information = environment.step(action)
        if information["is_success"]:
            number_of_steps_in_the_box += 1
        video.add_a_frame(environment, title, line_of_the_judgment(information))
    video.hold_the_last_frame_for(SECONDS_TO_SHOW_THE_END_OF_A_CASE)

    block_x, block_y, block_z = position_of_the_block(environment.data)
    print("[판정 2] 블록을 상자 옆(벽의 바깥 면에서 5cm)에 떨어뜨림")
    print(f"  {SECONDS_TO_WATCH_A_BLOCK_NEXT_TO_THE_BOX}초 동안 '상자 안'이 참인 스텝: {number_of_steps_in_the_box}개")
    print(f"  끝의 판정에서 벽 사이: {yes_or_no_in_korean(value=information['is_between_the_walls'])}")
    print(f"  끝의 판정에서 벽 윗면보다 낮음: {yes_or_no_in_korean(value=information['is_below_the_rim'])}")
    print(f"  블록의 자리: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")
    video.save_the_last_frame_as(output_folder / "judgment_case_2_dropped_next_to_the_box.png")


def run_the_case_of_random_actions(
    environment: So101TableEnvironment, video: VideoOfTheJudgment, output_folder: Path, seconds_of_random_actions: float
) -> None:
    """팔을 무작위 행동으로 움직인다. 블록을 상자에 넣지 않는 한 "상자 안"이 되지 않는다."""
    title = "case 3: the arm moves with random actions"
    environment.reset(
        seed=SEED_OF_THE_RANDOM_ACTIONS, options={"place_of_the_block": PLACE_OF_THE_BLOCK_FOR_THE_RANDOM_ACTIONS}
    )
    generator = numpy.random.default_rng(SEED_OF_THE_RANDOM_ACTIONS)
    number_of_steps_in_the_box = 0
    number_of_steps_the_arm_touched_the_block = 0

    for _ in range(round(seconds_of_random_actions * CONTROL_STEPS_PER_SECOND)):
        action = generator.uniform(-1.0, 1.0, size=NUMBER_OF_JOINTS)
        _, _, _, _, information = environment.step(action)
        if information["is_success"]:
            number_of_steps_in_the_box += 1
        if not information["is_released_by_the_arm"]:
            number_of_steps_the_arm_touched_the_block += 1
        video.add_a_frame(environment, title, line_of_the_judgment(information))
    video.hold_the_last_frame_for(SECONDS_TO_SHOW_THE_END_OF_A_CASE)

    print(f"[판정 3] 무작위 행동 {seconds_of_random_actions:.1f}초")
    print(f"  '상자 안'이 참인 스텝: {number_of_steps_in_the_box}개")
    print(f"  팔이 블록에 닿아 있던 스텝: {number_of_steps_the_arm_touched_the_block}개")
    video.save_the_last_frame_as(output_folder / "judgment_case_3_random_actions.png")


def record_the_cases_of_the_judgment(
    environment: So101TableEnvironment, output_folder: Path, seconds_of_random_actions: float
) -> None:
    """판정의 세 경우를 차례로 돌려 영상 하나와 그림 세 장으로 남긴다."""
    video = VideoOfTheJudgment(output_folder / NAME_OF_THE_VIDEO, camera_that_sees_the_whole_desk(environment.model))
    run_the_case_of_a_block_dropped_above_the_box(environment, video, output_folder)
    run_the_case_of_a_block_dropped_next_to_the_box(environment, video, output_folder)
    run_the_case_of_random_actions(environment, video, output_folder, seconds_of_random_actions)
    video.close()


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    environment = So101TableEnvironment(build_the_model_of_the_environment())

    print_the_facts_of_the_environment()
    check_the_environment(environment)
    compare_the_two_control_periods()
    watch_the_start_pose(environment)
    show_whether_the_arm_touching_the_block_is_noticed(environment)
    run_one_whole_trial_with_random_actions(environment)
    record_the_cases_of_the_judgment(environment, arguments.output_folder, arguments.seconds_of_random_actions)
    environment.close()


if __name__ == "__main__":
    main()
