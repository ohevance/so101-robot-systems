"""과제 환경(so101_table_environment.py)을 실행해 보고 숫자, 이미지, 영상으로 확인한다.

1. 환경의 크기를 출력하고 Gymnasium의 환경 검사(check_env)를 실행한다.
2. 제어 주기를 만드는 두 방법(계산 간격 1/300초 × 10스텝, 0.005초 × 7스텝)의 계산 속도를 측정한다.
3. 시작 자세가 유지되는지, 팔이 블록에 닿은 것을 감지하는지 확인한다.
4. 무작위 명령으로 한 에피소드(40초)를 끝까지 실행해 걸린 시간을 측정한다.
5. 자동 판정을 3가지 경우로 실행해 영상과 이미지로 저장한다: 블록을 상자 위에서 떨어뜨림, 상자 옆에 떨어뜨림, 무작위
   명령.
   영상의 아래 띠에 그 순간의 판정을 표시한다. 첫 번째 경우의 블록 높이와 판정은 CSV로도 저장한다.

실행: python look_at_the_table_environment.py --output-directory <폴더>
화면 없이 렌더링한다. 렌더링 방식은 환경 변수 MUJOCO_GL(egl, osmesa, glfw)로 정한다.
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
from check_table_scene import make_overview_camera
from gymnasium.utils.env_checker import check_env
from PIL import Image, ImageDraw, ImageFont
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    CONTROL_STEPS_PER_SECOND,
    IMAGE_HEIGHT_PX,
    IMAGE_WIDTH_PX,
    NUMBER_OF_JOINTS,
    OBSERVATION_SIZE,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    SECONDS_OF_ONE_TRIAL,
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from so101_table_judgment import BOX_RIM_HEIGHT_M, compute_box_inner_limits
from so101_table_scene import (
    BOX_WALL_THICKNESS_M,
    CENTER_OF_THE_BOX,
    NAME_OF_THE_TOP_CAMERA,
    NAME_OF_THE_WRIST_CAMERA,
    SIDE_OF_THE_BLOCK,
    build_the_table_scene,
    gripper_position,
    place_block_at,
    position_of_the_block,
)

# 제어 주기를 만드는 다른 방법: 로봇 모델의 계산 간격(0.005초)을 그대로 두고 7스텝마다 명령을 보낸다(0.035초,
# 28.57Hz).
ROBOT_FILE_PHYSICS_STEP_S = 0.005
ROBOT_FILE_PHYSICS_STEPS_PER_CONTROL_STEP = 7

SPEED_TEST_CONTROL_STEP_COUNT = 3000
RANDOM_ACTION_SEED = 0
START_POSE_TEST_DURATION_S = 3
OUTSIDE_BOX_TEST_DURATION_S = 2
CASE_END_DURATION_S = 1

# 판정을 확인할 때 블록을 놓는 위치다. 상자의 벽 윗면보다 5cm 위에서 떨어뜨린다.
# 상자 옆은 벽의 바깥 면에서 5cm 떨어진 곳이다.
DROP_HEIGHT_ABOVE_RIM_M = 0.05
BLOCK_TO_WALL_DISTANCE_M = 0.05
INITIAL_BLOCK_POSITION_NUMBER = 2
RANDOM_ACTION_BLOCK_POSITION_NUMBER = 3

# 영상의 한 장: 이미지 3장(전체, 위쪽 카메라, 손목 카메라)을 옆으로 붙이고,
# 그 아래에 판정의 글 두 줄을 넣은 띠를 붙인다.
VIEW_COUNT = 3
LABEL_STRIP_HEIGHT_PX = 60
WIDTH_OF_THE_VIDEO = IMAGE_WIDTH_PX * VIEW_COUNT
HEIGHT_OF_THE_VIDEO = IMAGE_HEIGHT_PX + LABEL_STRIP_HEIGHT_PX
LABEL_FONT_SIZE = 22
LABEL_TEXT_LEFT_PX = 12
FIRST_LINE_TOP_PX = 4
SECOND_LINE_TOP_PX = 31
LABEL_STRIP_COLOR = (20, 20, 20)
LABEL_TEXT_COLOR = (255, 255, 255)
FFMPEG_TIMEOUT_S = 60

VIDEO_FILE_NAME = "judgment_of_the_block.mp4"
DROPPED_BLOCK_TABLE_NAME = "judgment_of_a_dropped_block.csv"
DROPPED_BLOCK_TABLE_COLUMNS = (
    "time_s",
    "block_height_m",
    "is_between_walls",
    "is_below_rim",
    "is_released_by_arm",
    "is_in_box",
)

MILLIMETERS_PER_METER = 1000.0

# Gymnasium은 경고문에 터미널의 색 코드를 넣는다. 화면의 글을 파일로 저장하면 읽기 어려워서 색 코드를 뺀다.
TERMINAL_COLOR_CODE = re.compile(r"\x1b\[[0-9;]*m")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="과제 환경을 실행해 보고 숫자, 이미지, 영상으로 확인한다.")
    parser.add_argument("--output-directory", type=Path, default=Path("output"), help="이미지와 영상을 저장할 폴더")
    parser.add_argument(
        "--random-action-duration-s", type=float, default=5.0, help="영상에 넣을 무작위 명령의 시간(초)"
    )
    return parser.parse_args()


def yes_or_no(*, value: bool) -> str:
    """영상의 띠에 넣는 글이다. 띠의 글꼴에는 한글이 없어서 영어로 적는다."""
    if value:
        return "yes"
    return "no"


def format_yes_or_no_in_korean(*, value: bool) -> str:
    """화면에 출력하는 글이다."""
    if value:
        return "예"
    return "아니오"


def print_environment_facts() -> None:
    print("[환경] 블록을 집어 상자에 넣기")
    print(f"  관측 {OBSERVATION_SIZE}개, 명령 {NUMBER_OF_JOINTS}개(-1에서 1 사이, 관절의 목표 각도로 옮김)")
    print(
        f"  제어 1초에 {CONTROL_STEPS_PER_SECOND}번: 계산 간격 {SECONDS_OF_ONE_PHYSICS_STEP:.6f}초 × "
        f"{PHYSICS_STEPS_PER_CONTROL_STEP}스텝"
    )
    print(f"  한 에피소드 {SECONDS_OF_ONE_TRIAL}초(제어 {CONTROL_STEPS_OF_ONE_TRIAL}번)")


def check_environment(environment: So101TableEnvironment) -> None:
    """Gymnasium의 환경 검사를 실행한다. 규칙에 맞지 않으면 여기서 예외로 멈춘다. 경고는 세어서 출력한다."""
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        check_env(environment, skip_render_check=True)
    print(f"[검사] Gymnasium의 환경 검사(check_env) 통과, 경고 {len(caught_warnings)}개")
    for caught_warning in caught_warnings:
        warning_text = TERMINAL_COLOR_CODE.sub("", str(caught_warning.message))
        warning_first_line = warning_text.splitlines()[0]
        print(f"  경고: {warning_first_line}")


def measure_control_steps_per_second(model: mujoco.MjModel, physics_steps_per_control_step: int) -> float:
    """무작위 목표 각도를 제어 스텝마다 주면서, 이 PC에서 1초에 제어 스텝을 몇 번 계산하는지 측정한다.

    팔은 로봇 모델의 처음 자세(관절이 모두 0)에서 시작한다.
    """
    data = mujoco.MjData(model)
    generator = numpy.random.default_rng(RANDOM_ACTION_SEED)
    min_targets = model.actuator_ctrlrange[:, 0]
    max_targets = model.actuator_ctrlrange[:, 1]

    start_time_s = time.monotonic()
    for _ in range(SPEED_TEST_CONTROL_STEP_COUNT):
        data.ctrl[:] = generator.uniform(min_targets, max_targets)
        mujoco.mj_step(model, data, nstep=physics_steps_per_control_step)
    elapsed_s = time.monotonic() - start_time_s
    return SPEED_TEST_CONTROL_STEP_COUNT / elapsed_s


def print_control_period(method_name: str, model: mujoco.MjModel, physics_steps_per_control_step: int) -> None:
    control_step_s = model.opt.timestep * physics_steps_per_control_step
    control_steps_per_second = measure_control_steps_per_second(model, physics_steps_per_control_step)
    real_time_factor = control_steps_per_second * control_step_s
    print(
        f"  {method_name}: 제어 주기 {1.0 / control_step_s:.2f}Hz, "
        f"1초에 제어 {control_steps_per_second:,.0f}번(실제 시간의 {real_time_factor:.1f}배)"
    )


def compare_control_periods() -> None:
    """실제 팔의 데이터와 같은 30Hz가 나오는 방법과, 로봇 모델의 계산 간격을 그대로 쓰는 방법의 계산 속도를
    측정한다."""
    print(f"[제어 주기] 두 방법을 같은 무작위 목표 {SPEED_TEST_CONTROL_STEP_COUNT:,}번으로 측정함")
    print_control_period(
        "계산 간격 1/300초 × 10스텝(이 환경이 쓰는 것)",
        build_the_model_of_the_environment(),
        PHYSICS_STEPS_PER_CONTROL_STEP,
    )
    robot_file_step_model = build_the_table_scene()
    robot_file_step_s = robot_file_step_model.opt.timestep
    if not math.isclose(robot_file_step_s, ROBOT_FILE_PHYSICS_STEP_S):
        message = f"로봇 모델의 계산 간격이 0.005초가 아닙니다: {robot_file_step_s}"
        raise RuntimeError(message)
    print_control_period(
        "계산 간격 0.005초 × 7스텝(로봇 모델 그대로)",
        robot_file_step_model,
        ROBOT_FILE_PHYSICS_STEPS_PER_CONTROL_STEP,
    )


def check_start_pose(environment: So101TableEnvironment) -> None:
    """시작 자세를 유지하는 명령만 주면서 팔과 블록이 가만히 있는지 확인한다."""
    environment.reset(options={"position_number": INITIAL_BLOCK_POSITION_NUMBER})
    initial_block_position = numpy.array(position_of_the_block(environment.data))
    action = environment.make_start_pose_action()
    for _ in range(START_POSE_TEST_DURATION_S * CONTROL_STEPS_PER_SECOND):
        observation, _, _, _, _ = environment.step(action)

    max_change_rad = numpy.max(numpy.abs(observation[:NUMBER_OF_JOINTS] - START_POSE_OF_THE_ARM_IN_RADIANS))
    block_movement_m = numpy.linalg.norm(numpy.array(position_of_the_block(environment.data)) - initial_block_position)
    gripper_x, gripper_y, gripper_z = gripper_position(environment.data)
    print(f"[시작 자세] {START_POSE_TEST_DURATION_S}초 동안 그대로 둠")
    print(f"  관절이 가장 많이 움직인 각도: {math.degrees(max_change_rad):.3f}도")
    print(f"  블록이 움직인 거리: {block_movement_m * MILLIMETERS_PER_METER:.2f}mm")
    print(f"  그리퍼의 위치: x {gripper_x:.3f}, y {gripper_y:.3f}, z {gripper_z:.3f}")


def check_arm_block_contact(environment: So101TableEnvironment) -> None:
    """블록을 정해진 위치에 둘 때와 그리퍼에 겹쳐 둘 때, 팔이 블록에 닿았다고 판단하는지 출력한다."""
    environment.reset(options={"position_number": INITIAL_BLOCK_POSITION_NUMBER})
    contact_at_rest = environment.is_arm_touching_block()
    place_block_at(environment.model, environment.data, gripper_position(environment.data))
    contact_at_gripper = environment.is_arm_touching_block()
    print("[닿음] 팔이 블록에 닿았는지 판단하기")
    print(f"  블록을 2번 위치에 둠: {format_yes_or_no_in_korean(value=contact_at_rest)}")
    print(f"  블록을 그리퍼에 겹쳐 둠: {format_yes_or_no_in_korean(value=contact_at_gripper)}")


def run_random_action_episode(environment: So101TableEnvironment) -> None:
    """무작위 명령으로 한 에피소드를 끝까지 실행해, 끝난 이유와 걸린 시간을 출력한다."""
    environment.reset(seed=RANDOM_ACTION_SEED, options={"position_number": RANDOM_ACTION_BLOCK_POSITION_NUMBER})
    generator = numpy.random.default_rng(RANDOM_ACTION_SEED)
    terminated = False
    truncated = False
    control_step_count = 0

    start_time_s = time.monotonic()
    while not terminated and not truncated:
        action = generator.uniform(-1.0, 1.0, size=NUMBER_OF_JOINTS)
        observation, reward, terminated, truncated, information = environment.step(action)
        control_step_count += 1
    elapsed_s = time.monotonic() - start_time_s

    real_time_factor = information["seconds_of_the_trial"] / elapsed_s
    print("[에피소드] 무작위 명령으로 한 에피소드를 끝까지 실행함")
    print(f"  제어 {control_step_count:,}번, 시뮬레이션의 시간 {information['seconds_of_the_trial']:.1f}초")
    print(f"  40초가 지나 끝남(truncated): {format_yes_or_no_in_korean(value=truncated)}")
    print(f"  성공으로 끝남(terminated): {format_yes_or_no_in_korean(value=terminated)}")
    print(f"  성공: {format_yes_or_no_in_korean(value=information['is_success'])}, 마지막 보상: {reward:.0f}")
    print(f"  걸린 시간: {elapsed_s:.2f}초(실제 시간의 {real_time_factor:.0f}배)")
    is_every_value_finite = bool(numpy.all(numpy.isfinite(observation)))
    print(f"  관측의 값이 모두 유한함: {format_yes_or_no_in_korean(value=is_every_value_finite)}")


def start_ffmpeg_writer(video_file: Path) -> subprocess.Popen:
    """표준 입력으로 받은 RGB 이미지들을 H.264 MP4로 쓰는 ffmpeg를 실행한다. 1초에 제어 주기와 같은 30장이다."""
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
        str(video_file),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


class VideoOfTheJudgment:
    """세 방향의 이미지와 판정의 글을 한 장으로 붙여 영상 파일에 추가한다.

    ffmpeg 프로세스를 실행해 두었다가 close에서 끝낸다.
    """

    def __init__(self, video_file: Path, overview: mujoco.MjvCamera) -> None:
        self.video_file = video_file
        self.overview = overview
        self.font = ImageFont.load_default(size=LABEL_FONT_SIZE)
        self.ffmpeg = start_ffmpeg_writer(video_file)
        self.frame_count = 0
        self.last_frame = numpy.zeros((HEIGHT_OF_THE_VIDEO, WIDTH_OF_THE_VIDEO, 3), dtype=numpy.uint8)

    def add_a_frame(self, environment: So101TableEnvironment, first_line: str, second_line: str) -> None:
        """지금의 장면을 세 방향에서 그리고, 아래 띠에 글 두 줄을 넣어 영상에 한 장 추가한다."""
        images = []
        for camera in (self.overview, NAME_OF_THE_TOP_CAMERA, NAME_OF_THE_WRIST_CAMERA):
            images.append(environment.render_camera_image(camera))
        strip = Image.new("RGB", (WIDTH_OF_THE_VIDEO, LABEL_STRIP_HEIGHT_PX), LABEL_STRIP_COLOR)
        pen = ImageDraw.Draw(strip)
        pen.text(
            (LABEL_TEXT_LEFT_PX, FIRST_LINE_TOP_PX),
            first_line,
            fill=LABEL_TEXT_COLOR,
            font=self.font,
        )
        pen.text(
            (LABEL_TEXT_LEFT_PX, SECOND_LINE_TOP_PX),
            second_line,
            fill=LABEL_TEXT_COLOR,
            font=self.font,
        )
        self.last_frame = numpy.concatenate([numpy.concatenate(images, axis=1), numpy.asarray(strip)], axis=0)
        self.write_last_frame()

    def write_last_frame(self) -> None:
        self.ffmpeg.stdin.write(self.last_frame.tobytes())
        self.frame_count += 1

    def hold_the_last_frame_for(self, duration_s: int) -> None:
        """마지막 장을 그 시간만큼 반복해서, 한 경우의 결과를 읽을 시간을 준다."""
        for _ in range(duration_s * CONTROL_STEPS_PER_SECOND):
            self.write_last_frame()

    def save_the_last_frame_as(self, figure_file: Path) -> None:
        Image.fromarray(self.last_frame).save(figure_file)
        print(f"  이미지 저장: {figure_file}")

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        ffmpeg_exit_code = self.ffmpeg.wait(timeout=FFMPEG_TIMEOUT_S)
        if ffmpeg_exit_code != 0:
            message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {ffmpeg_exit_code})."
            raise RuntimeError(message)
        video_duration_s = self.frame_count / CONTROL_STEPS_PER_SECOND
        print(
            f"[영상] 저장: {self.video_file} ({video_duration_s:.1f}초, 1초에 {CONTROL_STEPS_PER_SECOND}장, "
            f"{WIDTH_OF_THE_VIDEO}×{HEIGHT_OF_THE_VIDEO})"
        )


def format_judgment(information: dict[str, object]) -> str:
    """영상의 아래 띠에 넣는 둘째 줄: 에피소드의 시간, 판정의 세 조건, 그 결론."""
    return (
        f"t = {information['seconds_of_the_trial']:5.2f} s    "
        f"between the walls: {yes_or_no(value=information['is_between_the_walls'])}    "
        f"below the rim: {yes_or_no(value=information['is_below_the_rim'])}    "
        f"released: {yes_or_no(value=information['is_released_by_the_arm'])}    "
        f"IN THE BOX: {yes_or_no(value=information['is_success'])}"
    )


def get_position_above_box() -> tuple[float, float, float]:
    box_x, box_y = CENTER_OF_THE_BOX
    return box_x, box_y, BOX_RIM_HEIGHT_M + DROP_HEIGHT_ABOVE_RIM_M


def get_position_next_to_box() -> tuple[float, float, float]:
    """상자에서 팔 쪽으로, 벽의 바깥 면에서 5cm 떨어진 곳이다. 높이는 상자 위에서 떨어뜨릴 때와 같다."""
    _, box_y = CENTER_OF_THE_BOX
    near_wall_outer_x = compute_box_inner_limits().min_x - BOX_WALL_THICKNESS_M
    outside_box_x = near_wall_outer_x - BLOCK_TO_WALL_DISTANCE_M - SIDE_OF_THE_BLOCK / 2
    return outside_box_x, box_y, BOX_RIM_HEIGHT_M + DROP_HEIGHT_ABOVE_RIM_M


def run_drop_into_box_case(
    environment: So101TableEnvironment, video: VideoOfTheJudgment, output_directory: Path
) -> None:
    """블록을 상자 위에서 떨어뜨린다. 블록이 상자 안에 1초 동안 있으면 환경이 에피소드를 성공으로 끝내는지
    확인한다."""
    title = "case 1: the block is dropped above the box"
    environment.reset(options={"position_number": INITIAL_BLOCK_POSITION_NUMBER})
    place_block_at(environment.model, environment.data, get_position_above_box())
    action = environment.make_start_pose_action()
    table_rows = []
    first_time_in_box_s = math.nan
    terminated = False
    truncated = False

    while not terminated and not truncated:
        _, reward, terminated, truncated, information = environment.step(action)
        _, _, block_height = position_of_the_block(environment.data)
        table_rows.append(
            (
                f"{information['seconds_of_the_trial']:.4f}",
                f"{block_height:.5f}",
                yes_or_no(value=information["is_between_the_walls"]),
                yes_or_no(value=information["is_below_the_rim"]),
                yes_or_no(value=information["is_released_by_the_arm"]),
                yes_or_no(value=information["is_success"]),
            )
        )
        if information["is_success"] and math.isnan(first_time_in_box_s):
            first_time_in_box_s = information["seconds_of_the_trial"]
        video.add_a_frame(environment, title, format_judgment(information))

    ending_text = f"{title}    trial ended: terminated {yes_or_no(value=terminated)}, reward {reward:.0f}"
    video.add_a_frame(environment, ending_text, format_judgment(information))
    video.hold_the_last_frame_for(CASE_END_DURATION_S)

    block_x, block_y, block_z = position_of_the_block(environment.data)
    print("[판정 1] 블록을 상자의 벽 윗면보다 5cm 위에서 떨어뜨림")
    print(f"  '상자 안'이 처음 참이 된 시간: {first_time_in_box_s:.2f}초")
    print(f"  에피소드가 끝난 시간: {information['seconds_of_the_trial']:.2f}초")
    print(f"  성공으로 끝남(terminated): {format_yes_or_no_in_korean(value=terminated)}, 보상 {reward:.0f}")
    print(f"  블록의 위치: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")
    video.save_the_last_frame_as(output_directory / "judgment_case_1_dropped_above_the_box.png")

    table_file = output_directory / DROPPED_BLOCK_TABLE_NAME
    with table_file.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow(DROPPED_BLOCK_TABLE_COLUMNS)
        writer.writerows(table_rows)
    print(f"  표 저장: {table_file} ({len(table_rows)}줄)")


def run_drop_outside_box_case(
    environment: So101TableEnvironment, video: VideoOfTheJudgment, output_directory: Path
) -> None:
    """블록을 상자 옆의 책상 위에 떨어뜨린다. 벽 사이가 아니므로 "상자 안"이 되지 않는다."""
    title = "case 2: the block is dropped next to the box"
    environment.reset(options={"position_number": INITIAL_BLOCK_POSITION_NUMBER})
    place_block_at(environment.model, environment.data, get_position_next_to_box())
    action = environment.make_start_pose_action()
    steps_in_box = 0

    for _ in range(OUTSIDE_BOX_TEST_DURATION_S * CONTROL_STEPS_PER_SECOND):
        _, _, _, _, information = environment.step(action)
        if information["is_success"]:
            steps_in_box += 1
        video.add_a_frame(environment, title, format_judgment(information))
    video.hold_the_last_frame_for(CASE_END_DURATION_S)

    block_x, block_y, block_z = position_of_the_block(environment.data)
    print("[판정 2] 블록을 상자 옆(벽의 바깥 면에서 5cm)에 떨어뜨림")
    print(f"  {OUTSIDE_BOX_TEST_DURATION_S}초 동안 '상자 안'이 참인 스텝: {steps_in_box}개")
    print(f"  마지막 판정에서 벽 사이: {format_yes_or_no_in_korean(value=information['is_between_the_walls'])}")
    print(f"  마지막 판정에서 벽 윗면보다 낮음: {format_yes_or_no_in_korean(value=information['is_below_the_rim'])}")
    print(f"  블록의 위치: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")
    video.save_the_last_frame_as(output_directory / "judgment_case_2_dropped_next_to_the_box.png")


def run_random_action_case(
    environment: So101TableEnvironment,
    video: VideoOfTheJudgment,
    output_directory: Path,
    random_action_duration_s: float,
) -> None:
    """팔을 무작위 명령으로 움직인다. 블록을 상자에 넣지 않는 한 "상자 안"이 되지 않는다."""
    title = "case 3: the arm moves with random actions"
    environment.reset(seed=RANDOM_ACTION_SEED, options={"position_number": RANDOM_ACTION_BLOCK_POSITION_NUMBER})
    generator = numpy.random.default_rng(RANDOM_ACTION_SEED)
    steps_in_box = 0
    arm_contact_steps = 0

    for _ in range(round(random_action_duration_s * CONTROL_STEPS_PER_SECOND)):
        action = generator.uniform(-1.0, 1.0, size=NUMBER_OF_JOINTS)
        _, _, _, _, information = environment.step(action)
        if information["is_success"]:
            steps_in_box += 1
        if not information["is_released_by_the_arm"]:
            arm_contact_steps += 1
        video.add_a_frame(environment, title, format_judgment(information))
    video.hold_the_last_frame_for(CASE_END_DURATION_S)

    print(f"[판정 3] 무작위 명령 {random_action_duration_s:.1f}초")
    print(f"  '상자 안'이 참인 스텝: {steps_in_box}개")
    print(f"  팔이 블록에 닿아 있던 스텝: {arm_contact_steps}개")
    video.save_the_last_frame_as(output_directory / "judgment_case_3_random_actions.png")


def record_judgment_cases(
    environment: So101TableEnvironment, output_directory: Path, random_action_duration_s: float
) -> None:
    """판정의 세 경우를 순서대로 실행해 영상 하나와 이미지 3장으로 저장한다."""
    video = VideoOfTheJudgment(output_directory / VIDEO_FILE_NAME, make_overview_camera(environment.model))
    run_drop_into_box_case(environment, video, output_directory)
    run_drop_outside_box_case(environment, video, output_directory)
    run_random_action_case(environment, video, output_directory, random_action_duration_s)
    video.close()


def main() -> None:
    arguments = parse_arguments()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    environment = So101TableEnvironment(build_the_model_of_the_environment())

    print_environment_facts()
    check_environment(environment)
    compare_control_periods()
    check_start_pose(environment)
    check_arm_block_contact(environment)
    run_random_action_episode(environment)
    record_judgment_cases(environment, arguments.output_directory, arguments.random_action_duration_s)
    environment.close()


if __name__ == "__main__":
    main()
