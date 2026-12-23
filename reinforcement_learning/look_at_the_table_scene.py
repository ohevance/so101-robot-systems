"""만든 장면(SO-101, 책상, 블록, 상자)을 읽어, 숫자와 그림과 영상으로 확인한다.

하는 일은 네 가지다.
  1. 장면의 구성을 찍는다: 관절, 구동기, 카메라, 계산 간격.
  2. 물리 계산의 속도를 잰다: 1초에 몇 스텝을 계산하는가.
  3. 세 방향(전체, 위쪽 카메라, 손목 카메라)에서 본 그림을 PNG로 저장한다.
  4. 관절을 하나씩 움직이는 영상을 MP4로 저장한다(ffmpeg가 있어야 한다).

화면 없이 그리는 방식은 환경 변수 MUJOCO_GL로 정한다(egl, osmesa, glfw).

사용:  MUJOCO_GL=egl python look_at_the_table_scene.py --output-folder <폴더>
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
    position_of_the_block,
    position_of_the_gripper,
)

WIDTH_OF_ONE_VIEW = 640
HEIGHT_OF_ONE_VIEW = 480
NAMES_OF_THE_VIEWS = ("overview", "top", "wrist")

# 영상은 1초에 25장이다. 계산 간격이 0.005초라서 그림 한 장 사이에 정확히 8스텝이 들어간다.
FRAMES_PER_SECOND_OF_THE_VIDEO = 25

NUMBER_OF_STEPS_FOR_THE_SPEED_MEASUREMENT = 20_000

# 관절을 하나씩 움직일 때 가운데에서 벗어나는 폭(라디안). 순서는 NAMES_OF_THE_ARM_JOINTS와 같다.
# 그리퍼는 1.0까지 벌렸다가, 닫는 쪽은 구동기의 한계(-0.17)에서 멈춘다.
SWING_OF_EACH_JOINT = (0.5, 0.4, 0.4, 0.5, 0.8, 1.0)
NUMBER_OF_JOINTS_WITHOUT_THE_GRIPPER = len(NAMES_OF_THE_ARM_JOINTS) - 1

# 전체를 보는 카메라가 바라보는 곳과 거리, 방향(도).
POINT_THE_OVERVIEW_LOOKS_AT = (0.2, 0.08, 0.08)
DISTANCE_OF_THE_OVERVIEW = 0.95
AZIMUTH_OF_THE_OVERVIEW = 135.0
ELEVATION_OF_THE_OVERVIEW = -28.0

SECONDS_TO_WAIT_FOR_FFMPEG = 60


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 책상 장면을 숫자, 그림, 영상으로 확인한다.")
    parser.add_argument("--output-folder", type=Path, required=True, help="그림과 영상을 저장할 폴더")
    parser.add_argument("--seconds-for-each-joint", type=float, default=1.5, help="영상에서 관절 하나를 움직이는 시간")
    parser.add_argument("--pictures-only", action="store_true", help="그림만 저장한다(속도 재기와 영상은 건너뜀)")
    parser.add_argument("--window-seconds", type=float, default=0.0, help="0보다 크면 그 시간만큼 창을 띄워 보여 준다")
    return parser.parse_args()


def print_the_facts_of_the_scene(model: mujoco.MjModel) -> None:
    """장면의 구성을 찍는다. 각도는 도, 힘의 한계는 N·m다."""
    names_of_the_cameras = [model.camera(index).name for index in range(model.ncam)]
    print(f"[장면] MuJoCo {mujoco.__version__}, 그리는 방식(MUJOCO_GL): {os.environ.get('MUJOCO_GL', '정하지 않음')}")
    print(f"  관절 {model.njnt}개(팔 {len(NAMES_OF_THE_ARM_JOINTS)}개와 블록), 구동기 {model.nu}개")
    print(f"  카메라 {model.ncam}개({', '.join(names_of_the_cameras)}), 계산 간격 {model.opt.timestep}초")
    print("  관절            움직이는 범위(도)      구동기 kp   힘의 한계(N·m)")
    for name in NAMES_OF_THE_ARM_JOINTS:
        lowest, highest = (math.degrees(limit) for limit in model.joint(name).range)
        actuator = model.actuator(name)
        proportional_gain = actuator.gainprm[0]
        force_limit = actuator.forcerange[1]
        print(f"  {name:<15} {lowest:8.1f} ~ {highest:6.1f}      {proportional_gain:8.2f}   ±{force_limit:.2f}")


def measure_the_speed_of_the_physics(model: mujoco.MjModel) -> None:
    """목표 각도를 0으로 두고 정해 둔 스텝 수를 계산해, 1초에 몇 스텝을 계산하는지 찍는다."""
    data = mujoco.MjData(model)
    started = time.perf_counter()
    for _ in range(NUMBER_OF_STEPS_FOR_THE_SPEED_MEASUREMENT):
        mujoco.mj_step(model, data)
    seconds_taken = time.perf_counter() - started
    steps_per_second = NUMBER_OF_STEPS_FOR_THE_SPEED_MEASUREMENT / seconds_taken
    times_faster_than_real_time = steps_per_second * model.opt.timestep
    print(
        f"[속도] {NUMBER_OF_STEPS_FOR_THE_SPEED_MEASUREMENT:,}스텝에 {seconds_taken:.2f}초: "
        f"1초에 {steps_per_second:,.0f}스텝(실제 시간의 {times_faster_than_real_time:.1f}배)"
    )


def camera_that_sees_the_whole_desk(model: mujoco.MjModel) -> mujoco.MjvCamera:
    """팔, 블록, 상자가 한 화면에 들어오게 비스듬히 내려다보는 카메라."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = POINT_THE_OVERVIEW_LOOKS_AT
    camera.distance = DISTANCE_OF_THE_OVERVIEW
    camera.azimuth = AZIMUTH_OF_THE_OVERVIEW
    camera.elevation = ELEVATION_OF_THE_OVERVIEW
    return camera


def pictures_of_the_three_views(
    renderer: mujoco.Renderer, data: mujoco.MjData, overview: mujoco.MjvCamera
) -> list[numpy.ndarray]:
    """전체, 위쪽 카메라, 손목 카메라의 순서로 그림 세 장을 그린다. 한 장은 (480, 640, 3)의 RGB다."""
    pictures = []
    for camera in (overview, NAME_OF_THE_TOP_CAMERA, NAME_OF_THE_WRIST_CAMERA):
        renderer.update_scene(data, camera=camera)
        pictures.append(renderer.render().copy())
    return pictures


def save_the_pictures(
    renderer: mujoco.Renderer, data: mujoco.MjData, overview: mujoco.MjvCamera, output_folder: Path
) -> None:
    pictures = pictures_of_the_three_views(renderer, data, overview)
    for name_of_the_view, picture in zip(NAMES_OF_THE_VIEWS, pictures, strict=True):
        file_of_the_picture = output_folder / f"scene_{name_of_the_view}.png"
        Image.fromarray(picture).save(file_of_the_picture)
        print(f"[그림] 저장: {file_of_the_picture} (밝기 평균 {picture.mean():.0f})")


def targets_while_moving_one_joint_at_a_time(elapsed_seconds: float, seconds_for_each_joint: float) -> list[float]:
    """지금 움직일 관절 하나만 가운데 → 한쪽 → 가운데 → 반대쪽 → 가운데로 보내는 목표 각도(라디안).

    관절은 NAMES_OF_THE_ARM_JOINTS의 순서로 하나씩 움직이고, 나머지 관절의 목표는 0이다.
    """
    targets = [0.0] * len(NAMES_OF_THE_ARM_JOINTS)
    index_of_the_last_joint = len(NAMES_OF_THE_ARM_JOINTS) - 1
    index_of_the_moving_joint = min(int(elapsed_seconds / seconds_for_each_joint), index_of_the_last_joint)
    seconds_into_this_joint = elapsed_seconds - index_of_the_moving_joint * seconds_for_each_joint
    part_of_the_cycle_done = seconds_into_this_joint / seconds_for_each_joint
    targets[index_of_the_moving_joint] = SWING_OF_EACH_JOINT[index_of_the_moving_joint] * math.sin(
        2 * math.pi * part_of_the_cycle_done
    )
    return targets


def largest_distance_of_the_arm_joints_from(targets: list[float], model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """그리퍼를 뺀 관절 5개 가운데, 지금 각도가 목표 각도에서 가장 먼 것의 차이(라디안)."""
    distances = []
    for index_of_the_joint in range(NUMBER_OF_JOINTS_WITHOUT_THE_GRIPPER):
        name_of_the_joint = NAMES_OF_THE_ARM_JOINTS[index_of_the_joint]
        angle_now = data.qpos[model.joint(name_of_the_joint).qposadr[0]]
        distances.append(abs(targets[index_of_the_joint] - angle_now))
    return float(max(distances))


def ffmpeg_that_reads_pictures_and_writes(file_of_the_video: Path) -> subprocess.Popen:
    """표준 입력으로 받은 RGB 그림들을 H.264 MP4로 쓰는 ffmpeg를 띄운다."""
    width_of_the_video = WIDTH_OF_ONE_VIEW * len(NAMES_OF_THE_VIEWS)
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
        f"{width_of_the_video}x{HEIGHT_OF_ONE_VIEW}",
        "-r",
        str(FRAMES_PER_SECOND_OF_THE_VIDEO),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(file_of_the_video),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def record_the_video(
    model: mujoco.MjModel,
    renderer: mujoco.Renderer,
    overview: mujoco.MjvCamera,
    output_folder: Path,
    seconds_for_each_joint: float,
) -> None:
    """관절을 하나씩 움직이면서 세 방향의 그림을 옆으로 이어 붙인 영상을 저장한다."""
    data = mujoco.MjData(model)
    file_of_the_video = output_folder / "joints_one_by_one.mp4"
    steps_between_two_frames = round(1.0 / (FRAMES_PER_SECOND_OF_THE_VIDEO * model.opt.timestep))
    seconds_of_the_video = seconds_for_each_joint * len(NAMES_OF_THE_ARM_JOINTS)
    number_of_frames = round(seconds_of_the_video * FRAMES_PER_SECOND_OF_THE_VIDEO)
    largest_distance_from_target = 0.0

    ffmpeg = ffmpeg_that_reads_pictures_and_writes(file_of_the_video)
    for _ in range(number_of_frames):
        targets = targets_while_moving_one_joint_at_a_time(data.time, seconds_for_each_joint)
        data.ctrl[:] = targets
        for _ in range(steps_between_two_frames):
            mujoco.mj_step(model, data)
        pictures = pictures_of_the_three_views(renderer, data, overview)
        ffmpeg.stdin.write(numpy.concatenate(pictures, axis=1).tobytes())
        distance_now = largest_distance_of_the_arm_joints_from(targets, model, data)
        largest_distance_from_target = max(largest_distance_from_target, distance_now)
    ffmpeg.stdin.close()
    exit_code_of_ffmpeg = ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
    if exit_code_of_ffmpeg != 0:
        message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code_of_ffmpeg})."
        raise RuntimeError(message)

    width_of_the_video = WIDTH_OF_ONE_VIEW * len(NAMES_OF_THE_VIEWS)
    print(
        f"[영상] 저장: {file_of_the_video} ({seconds_of_the_video:.1f}초, "
        f"1초에 {FRAMES_PER_SECOND_OF_THE_VIDEO}장, {width_of_the_video}×{HEIGHT_OF_ONE_VIEW})"
    )
    print(f"  팔의 관절 5개가 목표 각도에서 가장 멀었을 때: {math.degrees(largest_distance_from_target):.1f}도")
    block_x, block_y, block_z = position_of_the_block(data)
    print(f"  끝났을 때 블록의 자리: x {block_x:.3f}, y {block_y:.3f}, z {block_z:.3f}")


def show_the_scene_in_a_window(model: mujoco.MjModel, seconds_to_show: float, seconds_for_each_joint: float) -> None:
    """MuJoCo의 창을 띄워, 관절을 하나씩 움직이는 모습을 실제 시간에 맞춰 보여 준다."""
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as window:
        started = time.perf_counter()
        while window.is_running() and time.perf_counter() - started < seconds_to_show:
            data.ctrl[:] = targets_while_moving_one_joint_at_a_time(
                data.time % (seconds_for_each_joint * len(NAMES_OF_THE_ARM_JOINTS)), seconds_for_each_joint
            )
            mujoco.mj_step(model, data)
            window.sync()
            seconds_ahead_of_real_time = data.time - (time.perf_counter() - started)
            if seconds_ahead_of_real_time > 0:
                time.sleep(seconds_ahead_of_real_time)
    print(f"[창] {seconds_to_show:.0f}초 동안 창을 띄웠습니다.", flush=True)


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    model = build_the_table_scene()

    if arguments.window_seconds > 0:
        show_the_scene_in_a_window(model, arguments.window_seconds, arguments.seconds_for_each_joint)
        return

    print_the_facts_of_the_scene(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gripper_x, gripper_y, gripper_z = position_of_the_gripper(data)
    print(f"  관절이 모두 0일 때 그리퍼의 자리: x {gripper_x:.3f}, y {gripper_y:.3f}, z {gripper_z:.3f}")

    if not arguments.pictures_only:
        measure_the_speed_of_the_physics(model)

    overview = camera_that_sees_the_whole_desk(model)
    with mujoco.Renderer(model, height=HEIGHT_OF_ONE_VIEW, width=WIDTH_OF_ONE_VIEW) as renderer:
        save_the_pictures(renderer, data, overview, arguments.output_folder)
        if not arguments.pictures_only:
            record_the_video(model, renderer, overview, arguments.output_folder, arguments.seconds_for_each_joint)


if __name__ == "__main__":
    main()
