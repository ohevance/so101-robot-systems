"""만든 장면(SO-101, 책상, 블록, 상자)을 읽어, 숫자와 이미지와 영상으로 확인한다.

하는 일은 네 가지다.
  1. 장면의 구성을 출력한다: 관절, 구동기, 카메라, 계산 간격.
  2. 물리 계산의 속도를 측정한다: 1초에 몇 스텝을 계산하는지.
  3. 세 방향(전체, 위쪽 카메라, 손목 카메라)에서 본 이미지를 PNG로 저장한다.
  4. 관절을 하나씩 움직이는 영상을 MP4로 저장한다(ffmpeg가 있어야 한다).

화면 없이 렌더링하는 방식은 환경 변수 MUJOCO_GL로 정한다(egl, osmesa, glfw).

실행: MUJOCO_GL=egl python check_table_scene.py --output-directory <폴더>
"""

import argparse
import math
import os
import subprocess
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy
from PIL import Image
from so101_table_scene import (
    NAME_OF_THE_TOP_CAMERA,
    NAME_OF_THE_WRIST_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
    build_the_table_scene,
    gripper_position,
    position_of_the_block,
)

VIEW_WIDTH_PX = 640
VIEW_HEIGHT_PX = 480
VIEW_NAMES = ("overview", "top", "wrist")

# 영상은 1초에 25장이다. 계산 간격이 0.005초라서 이미지 한 장 사이에 정확히 8스텝이 들어간다.
VIDEO_FRAME_RATE = 25

SPEED_TEST_STEP_COUNT = 20_000

# 관절을 하나씩 움직일 때 가운데에서 움직이는 폭(라디안). 순서는 NAMES_OF_THE_ARM_JOINTS와 같다.
# 그리퍼는 1.0까지 벌렸다가, 닫을 때는 구동기의 한계(-0.17)에서 멈춘다.
JOINT_SWING_RAD = (0.5, 0.4, 0.4, 0.5, 0.8, 1.0)
ARM_JOINT_COUNT = len(NAMES_OF_THE_ARM_JOINTS) - 1

# 전체를 보는 카메라가 바라보는 위치와 거리, 방향(도).
OVERVIEW_LOOK_AT_POINT = (0.2, 0.08, 0.08)
OVERVIEW_DISTANCE_M = 0.95
OVERVIEW_AZIMUTH_DEG = 135.0
OVERVIEW_ELEVATION_DEG = -28.0

FFMPEG_TIMEOUT_S = 60


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 책상 장면을 숫자, 이미지, 영상으로 확인한다.")
    parser.add_argument("--output-directory", type=Path, required=True, help="이미지와 영상을 저장할 폴더")
    parser.add_argument("--duration-per-joint-s", type=float, default=1.5, help="영상에서 관절 하나를 움직이는 시간")
    parser.add_argument("--images-only", action="store_true", help="이미지만 저장한다(속도 측정과 영상은 건너뜀)")
    parser.add_argument(
        "--window-duration-s", type=float, default=0.0, help="0보다 크면 그 시간만큼 창을 띄워 보여 준다"
    )
    return parser.parse_args()


def print_scene_facts(model: mujoco.MjModel) -> None:
    """장면의 구성을 출력한다. 각도는 도, 힘의 한계는 N·m다."""
    camera_names = [model.camera(index).name for index in range(model.ncam)]
    print(f"[장면] MuJoCo {mujoco.__version__}, 렌더링 방식(MUJOCO_GL): {os.environ.get('MUJOCO_GL', '정하지 않음')}")
    print(f"  관절 {model.njnt}개(팔 {len(NAMES_OF_THE_ARM_JOINTS)}개와 블록), 구동기 {model.nu}개")
    print(f"  카메라 {model.ncam}개({', '.join(camera_names)}), 계산 간격 {model.opt.timestep}초")
    print("  관절            움직이는 범위(도)      구동기 kp   힘의 한계(N·m)")
    for name in NAMES_OF_THE_ARM_JOINTS:
        min_deg, max_deg = (math.degrees(limit) for limit in model.joint(name).range)
        actuator = model.actuator(name)
        proportional_gain = actuator.gainprm[0]
        force_limit = actuator.forcerange[1]
        print(f"  {name:<15} {min_deg:8.1f} ~ {max_deg:6.1f}      {proportional_gain:8.2f}   ±{force_limit:.2f}")


def measure_physics_speed(model: mujoco.MjModel) -> None:
    """목표 각도를 0으로 두고 정해진 스텝 수를 계산해, 1초에 몇 스텝을 계산하는지 출력한다."""
    data = mujoco.MjData(model)
    started = time.perf_counter()
    for _ in range(SPEED_TEST_STEP_COUNT):
        mujoco.mj_step(model, data)
    elapsed_s = time.perf_counter() - started
    steps_per_second = SPEED_TEST_STEP_COUNT / elapsed_s
    real_time_factor = steps_per_second * model.opt.timestep
    print(
        f"[속도] {SPEED_TEST_STEP_COUNT:,}스텝에 {elapsed_s:.2f}초: "
        f"1초에 {steps_per_second:,.0f}스텝(실제 시간의 {real_time_factor:.1f}배)"
    )


def make_overview_camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    """팔, 블록, 상자가 한 화면에 들어오게 비스듬히 내려다보는 카메라."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = OVERVIEW_LOOK_AT_POINT
    camera.distance = OVERVIEW_DISTANCE_M
    camera.azimuth = OVERVIEW_AZIMUTH_DEG
    camera.elevation = OVERVIEW_ELEVATION_DEG
    return camera


def render_three_views(
    renderer: mujoco.Renderer, data: mujoco.MjData, overview: mujoco.MjvCamera
) -> list[numpy.ndarray]:
    """전체, 위쪽 카메라, 손목 카메라의 순서로 이미지 3장을 그린다. 한 장은 (480, 640, 3)의 RGB다."""
    images = []
    for camera in (overview, NAME_OF_THE_TOP_CAMERA, NAME_OF_THE_WRIST_CAMERA):
        renderer.update_scene(data, camera=camera)
        images.append(renderer.render().copy())
    return images


def save_images(
    renderer: mujoco.Renderer, data: mujoco.MjData, overview: mujoco.MjvCamera, output_directory: Path
) -> None:
    images = render_three_views(renderer, data, overview)
    for view_name, image in zip(VIEW_NAMES, images, strict=True):
        figure_file = output_directory / f"scene_{view_name}.png"
        Image.fromarray(image).save(figure_file)
        print(f"[이미지] 저장: {figure_file} (밝기 평균 {image.mean():.0f})")


def make_single_joint_targets(elapsed_s: float, duration_per_joint_s: float) -> list[float]:
    """지금 움직일 관절 하나만 가운데 → 한쪽 → 가운데 → 반대쪽 → 가운데로 움직이는 목표 각도(라디안).

    관절은 NAMES_OF_THE_ARM_JOINTS의 순서로 하나씩 움직이고, 나머지 관절의 목표는 0이다.
    """
    targets = [0.0] * len(NAMES_OF_THE_ARM_JOINTS)
    last_joint_index = len(NAMES_OF_THE_ARM_JOINTS) - 1
    moving_joint_index = min(int(elapsed_s / duration_per_joint_s), last_joint_index)
    joint_elapsed_s = elapsed_s - moving_joint_index * duration_per_joint_s
    cycle_fraction = joint_elapsed_s / duration_per_joint_s
    targets[moving_joint_index] = JOINT_SWING_RAD[moving_joint_index] * math.sin(2 * math.pi * cycle_fraction)
    return targets


def compute_max_joint_distance(targets: list[float], model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """그리퍼를 뺀 관절 5개 가운데, 지금 각도와 목표 각도의 차이가 가장 큰 관절의 차이(라디안)."""
    distances = []
    for joint_index in range(ARM_JOINT_COUNT):
        joint_name = NAMES_OF_THE_ARM_JOINTS[joint_index]
        current_angle = data.qpos[model.joint(joint_name).qposadr[0]]
        distances.append(abs(targets[joint_index] - current_angle))
    return float(max(distances))


def start_ffmpeg(video_file: Path) -> subprocess.Popen:
    """표준 입력으로 받은 RGB 이미지들을 H.264 MP4로 쓰는 ffmpeg를 실행한다."""
    video_width_px = VIEW_WIDTH_PX * len(VIEW_NAMES)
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
        f"{video_width_px}x{VIEW_HEIGHT_PX}",
        "-r",
        str(VIDEO_FRAME_RATE),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_file),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def record_video(
    model: mujoco.MjModel,
    renderer: mujoco.Renderer,
    overview: mujoco.MjvCamera,
    output_directory: Path,
    duration_per_joint_s: float,
) -> None:
    """관절을 하나씩 움직이면서 세 방향의 이미지를 옆으로 이어 붙인 영상을 저장한다."""
    data = mujoco.MjData(model)
    video_file = output_directory / "joints_one_by_one.mp4"
    steps_between_two_frames = round(1.0 / (VIDEO_FRAME_RATE * model.opt.timestep))
    video_duration_s = duration_per_joint_s * len(NAMES_OF_THE_ARM_JOINTS)
    frame_count = round(video_duration_s * VIDEO_FRAME_RATE)
    max_target_distance = 0.0

    ffmpeg = start_ffmpeg(video_file)
    for _ in range(frame_count):
        targets = make_single_joint_targets(data.time, duration_per_joint_s)
        data.ctrl[:] = targets
        for _ in range(steps_between_two_frames):
            mujoco.mj_step(model, data)
        images = render_three_views(renderer, data, overview)
        ffmpeg.stdin.write(numpy.concatenate(images, axis=1).tobytes())
        current_distance = compute_max_joint_distance(targets, model, data)
        max_target_distance = max(max_target_distance, current_distance)
    ffmpeg.stdin.close()
    ffmpeg_exit_code = ffmpeg.wait(timeout=FFMPEG_TIMEOUT_S)
    if ffmpeg_exit_code != 0:
        message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {ffmpeg_exit_code})."
        raise RuntimeError(message)

    video_width_px = VIEW_WIDTH_PX * len(VIEW_NAMES)
    print(
        f"[영상] 저장: {video_file} ({video_duration_s:.1f}초, "
        f"1초에 {VIDEO_FRAME_RATE}장, {video_width_px}×{VIEW_HEIGHT_PX})"
    )
    print(f"  팔의 관절 5개가 목표 각도와 가장 많이 차이 났을 때: {math.degrees(max_target_distance):.1f}도")
    block_x, block_y, block_z = position_of_the_block(data)
    print(f"  끝났을 때 블록의 위치: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")


def show_scene_in_window(model: mujoco.MjModel, display_duration_s: float, duration_per_joint_s: float) -> None:
    """MuJoCo의 창을 띄워, 관절을 하나씩 움직이는 모습을 실제 시간에 맞춰 보여 준다."""
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as window:
        started = time.perf_counter()
        while window.is_running() and time.perf_counter() - started < display_duration_s:
            data.ctrl[:] = make_single_joint_targets(
                data.time % (duration_per_joint_s * len(NAMES_OF_THE_ARM_JOINTS)), duration_per_joint_s
            )
            mujoco.mj_step(model, data)
            window.sync()
            lead_time_s = data.time - (time.perf_counter() - started)
            if lead_time_s > 0:
                time.sleep(lead_time_s)
    print(f"[창] {display_duration_s:.0f}초 동안 창을 띄웠습니다.", flush=True)


def main() -> None:
    arguments = parse_arguments()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    model = build_the_table_scene()

    if arguments.window_duration_s > 0:
        show_scene_in_window(model, arguments.window_duration_s, arguments.duration_per_joint_s)
        return

    print_scene_facts(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gripper_x, gripper_y, gripper_z = gripper_position(data)
    print(f"  관절이 모두 0일 때 그리퍼의 위치: x {gripper_x:.3f}, y {gripper_y:.3f}, z {gripper_z:.3f}")

    if not arguments.images_only:
        measure_physics_speed(model)

    overview = make_overview_camera(model)
    with mujoco.Renderer(model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX) as renderer:
        save_images(renderer, data, overview, arguments.output_directory)
        if not arguments.images_only:
            record_video(model, renderer, overview, arguments.output_directory, arguments.duration_per_joint_s)


if __name__ == "__main__":
    main()
