"""학습한 팔 뻗기 정책을 평가하고, 결과 표와 그림 2장과 영상을 만든다.

1. 탐색 잡음 없이, 미리 정한 목표 300개(에피소드 100개)로 평가한다. 오차의 요약을 화면에 출력하고,
   목표마다의 결과를 표(evaluation_of_the_reach_policy.csv)로 저장한다.
   비교할 수 있게, 팔이 시작 자세에 가만히 있을 때의 오차도 측정한다.
2. 학습 기록 표(training_log.csv)로 학습 곡선 그림(learning_curve.png)을, 평가의 결과로 오차 그림
   (errors_of_the_evaluation.png)을 그린다.
3. 평가의 앞쪽 에피소드들을 영상(reach_policy.mp4)으로 저장한다. 왼쪽은 비스듬히 본 장면, 오른쪽은 위쪽 카메라의
   장면이다. 초록 공이 목표다.

실행: python evaluate_reach_policy.py --directory <학습의 결과가 있는 폴더> [--video-episodes 3]
  --video-episodes 0이면 영상은 만들지 않는다(평가와 그림만).
"""

import argparse
import csv
import subprocess
from pathlib import Path

import mujoco
import numpy
from check_table_scene import make_overview_camera
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image, ImageDraw, ImageFont
from so101_reach_environment import (
    IMAGE_HEIGHT_PX,
    IMAGE_WIDTH_PX,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    SUCCESS_THRESHOLD_M,
    So101ReachEnvironment,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    PPO_NAME,
    NoiseFreePolicy,
    ResultOfOneTarget,
    environment_for_the_policy_of,
    evaluate_without_noise,
    load_the_policy,
    summarize_results,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAME_OF_THE_TOP_CAMERA

LOG_FILE_NAME = "training_log.csv"
EVALUATION_TABLE_NAME = "evaluation_of_the_reach_policy.csv"
LEARNING_CURVE_FILE_NAME = "learning_curve.png"
ERROR_FIGURE_FILE_NAME = "errors_of_the_evaluation.png"
VIDEO_FILE_NAME = "reach_policy.mp4"
EVALUATION_TABLE_COLUMNS = (
    "episode_index",
    "target_index",
    "target_x_m",
    "target_y_m",
    "target_z_m",
    "final_error_cm",
    "last_second_max_error_cm",
    "is_success",
    "has_stayed_inside",
    "last_second_max_joint_speed_radps",
    "last_second_mean_action_size",
)

EVALUATION_EPISODE_COUNT = 100
DEFAULT_VIDEO_EPISODE_COUNT = 3
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0

VIEW_COUNT = 2
LABEL_STRIP_HEIGHT_PX = 60
WIDTH_OF_THE_VIDEO = IMAGE_WIDTH_PX * VIEW_COUNT
HEIGHT_OF_THE_VIDEO = IMAGE_HEIGHT_PX + LABEL_STRIP_HEIGHT_PX
LABEL_FONT_SIZE = 22
LABEL_TEXT_LEFT_PX = 12
FIRST_LINE_TOP_PX = 4
SECOND_LINE_TOP_PX = 31
LABEL_STRIP_COLOR = (20, 20, 20)
LABEL_TEXT_COLOR = (255, 255, 255)
FFMPEG_TIMEOUT_S = 120

FIGURE_SIZE_INCHES = (12.0, 4.6)
DOTS_PER_INCH = 130
MAX_NARROW_PANEL_TICK_COUNT = 5
ONE_THOUSAND = 1_000
HISTOGRAM_BIN_COUNT = 30


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습한 팔 뻗기 정책의 평가, 그림, 영상을 만든다.")
    parser.add_argument("--directory", type=Path, required=True, help="training_log.csv와 policy.pt가 있는 폴더")
    parser.add_argument(
        "--video-episodes",
        type=int,
        default=DEFAULT_VIDEO_EPISODE_COUNT,
        help="영상에 담을 에피소드의 수. 0이면 영상 없음",
    )
    return parser.parse_args()


class StandStillPolicy:
    """학습하지 않은 비교 대상. 항상 시작 자세를 유지하는 명령을 낸다."""

    def __init__(self, environment: So101ReachEnvironment) -> None:
        self.action = environment.make_hold_action.copy()

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측과 상관없이 같은 명령을 돌려준다."""
        del observation
        return self.action


def print_summary(title: str, results: list[ResultOfOneTarget]) -> None:
    """평가의 요약을 화면에 출력한다."""
    summary = summarize_results(results)
    success_threshold_cm = SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER
    success_count = sum(1 for result in results if result.is_success)
    stayed_count = sum(1 for result in results if result.stayed_inside_for_the_last_second)
    print(f"  {title}")
    print(
        f"    목표 {summary.target_count}개의 마지막 오차:"
        f" 평균 {summary.mean_distance_m * CENTIMETERS_PER_METER:.2f} cm,"
        f" 중앙값 {summary.median_distance_m * CENTIMETERS_PER_METER:.2f} cm,"
        f" 95번째 백분위수 {summary.high_percentile_distance_m * CENTIMETERS_PER_METER:.2f} cm,"
        f" 최댓값 {summary.max_distance_m * CENTIMETERS_PER_METER:.2f} cm"
    )
    print(
        f"    4초가 끝났을 때 합격 기준({success_threshold_cm:.1f} cm) 통과: "
        f"{success_count}개({summary.success_rate * PERCENT:.1f}%)"
    )
    print(f"    마지막 1초 동안 계속 기준 안에 머무름: {stayed_count}개({summary.stayed_fraction * PERCENT:.1f}%)")
    print(
        f"    마지막 1초 동안 가장 빠른 관절의 속도(목표들의 중앙값): "
        f"{summary.median_max_last_second_joint_speed_radps:.3f} rad/s"
    )
    print(
        f"    마지막 1초 동안 명령의 크기(목표들의 중앙값. 1이면 스텝마다 최대 폭으로 옮긴 것): "
        f"{summary.median_last_second_action_size:.3f}"
    )


def save_evaluation_table(results: list[ResultOfOneTarget], table_file: Path) -> None:
    with table_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(EVALUATION_TABLE_COLUMNS)
        for result in results:
            target_x, target_y, target_z = result.position_of_the_target
            writer.writerow(
                [
                    result.number_of_the_episode,
                    result.number_of_the_target,
                    f"{target_x:.4f}",
                    f"{target_y:.4f}",
                    f"{target_z:.4f}",
                    f"{result.distance_at_the_end_in_meters * CENTIMETERS_PER_METER:.3f}",
                    f"{result.largest_distance_in_the_last_second_in_meters * CENTIMETERS_PER_METER:.3f}",
                    int(result.is_success),
                    int(result.stayed_inside_for_the_last_second),
                    f"{result.largest_speed_of_a_joint_in_the_last_second:.4f}",
                    f"{result.mean_size_of_the_action_in_the_last_second:.4f}",
                ]
            )
    print(f"  표 저장: {table_file}")


def evaluate_policy(
    policy: NoiseFreePolicy, training_facts: dict[str, object], directory: Path
) -> list[ResultOfOneTarget]:
    """정책과, 시작 자세에 가만히 있는 비교 대상을 같은 목표들로 평가한다. 정책의 결과를 돌려준다."""
    environment = environment_for_the_policy_of(training_facts)
    target_count = EVALUATION_EPISODE_COUNT * NUMBER_OF_TARGETS_IN_ONE_EPISODE
    print(f"[평가] 탐색 잡음 없이, 미리 정한 목표 {target_count}개(에피소드 {EVALUATION_EPISODE_COUNT}개)")
    policy_results = evaluate_without_noise(policy, environment, EVALUATION_EPISODE_COUNT)
    print_summary("학습한 정책", policy_results)
    stand_still_results = evaluate_without_noise(StandStillPolicy(environment), environment, EVALUATION_EPISODE_COUNT)
    print_summary("비교 대상: 시작 자세에 가만히 있을 때", stand_still_results)
    save_evaluation_table(policy_results, directory / EVALUATION_TABLE_NAME)
    environment.close()
    return policy_results


def read_log_column(rows: list[dict[str, str]], column_name: str) -> tuple[list[float], list[float]]:
    """표에서 그 열이 비어 있지 않은 줄만 골라, 스텝의 수와 그 열의 값을 돌려준다."""
    steps = []
    values = []
    for row in rows:
        if row[column_name] != "":
            steps.append(float(row["environment_steps"]))
            values.append(float(row[column_name]))
    return steps, values


def draw_training_error(panel: Axes, rows: list[dict[str, str]]) -> None:
    """그래프 하나에, 목표마다 정해진 시간이 끝났을 때의 오차를 환경 스텝에 따라 그린다."""
    success_threshold_cm = SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER
    steps, distances = read_log_column(rows, "mean_final_error_with_noise_cm")
    panel.plot(steps, distances, color="tab:gray", linewidth=1.0, label="training (with exploration noise), mean")
    steps, distances = read_log_column(rows, "evaluation_mean_error_cm")
    panel.plot(steps, distances, color="tab:blue", marker="o", markersize=3, label="evaluation (no noise), mean")
    steps, distances = read_log_column(rows, "evaluation_max_error_cm")
    panel.plot(steps, distances, color="tab:orange", marker="o", markersize=3, label="evaluation (no noise), largest")
    panel.axhline(
        success_threshold_cm, color="tab:red", linestyle="--", label=f"criterion {success_threshold_cm:.1f} cm"
    )
    panel.set_yscale("log")
    panel.set_xlabel("environment steps")
    panel.set_ylabel("distance to the target at the end of its 4 s (cm)")
    panel.set_title("Reach error")
    panel.grid(visible=True, which="both", alpha=0.3)
    panel.legend(fontsize=8)


def draw_training_success_rate(panel: Axes, rows: list[dict[str, str]]) -> None:
    """그래프 하나에, 평가의 성공률을 그린다. PPO의 표이면 탐색 잡음의 크기(명령의 표준편차)도 함께 그린다."""
    steps, fractions = read_log_column(rows, "evaluation_success_rate")
    panel.plot(
        steps, fractions, color="tab:blue", marker="o", markersize=3, label="evaluation: fraction inside the criterion"
    )
    panel.set_xlabel("environment steps")
    panel.set_ylabel("evaluation: fraction inside the criterion")
    panel.set_title("Success")
    if "action_standard_deviation" in rows[0]:
        steps, standard_deviations = read_log_column(rows, "action_standard_deviation")
        panel.plot(steps, standard_deviations, color="tab:green", label="standard deviation of the actions")
        panel.set_ylabel("fraction / standard deviation")
        panel.set_title("Success and exploration noise")
        panel.legend(fontsize=8)
    panel.grid(visible=True, alpha=0.3)


def draw_entropy_coefficient(panel: Axes, rows: list[dict[str, str]]) -> None:
    """그래프 하나에, SAC의 엔트로피 계수를 그린다. 1에서 시작해 0.01 아래로 내려가므로 로그 눈금을 쓴다."""
    steps, entropy_coefficients = read_log_column(rows, "entropy_coefficient")
    panel.plot(steps, entropy_coefficients, color="tab:green")
    panel.set_yscale("log")
    panel.set_xlabel("environment steps")
    panel.set_ylabel("entropy coefficient")
    panel.set_title("Entropy coefficient of SAC")
    panel.grid(visible=True, which="both", alpha=0.3)


def convert_steps_to_thousands(steps: float, _position: int) -> str:
    """가로축 눈금의 글자. 50000 대신 50K로 쓴다."""
    return f"{steps / ONE_THOUSAND:g}K"


def narrow_panel_ticks(panels: list[Axes]) -> None:
    """그래프가 3개이면 폭이 좁아진다. 눈금의 글자가 겹치지 않게 수를 줄이고, 첫 그래프의 범례는 선을 가리지 않게
    아래로 옮긴다."""
    for panel in panels:
        panel.xaxis.set_major_locator(MaxNLocator(nbins=MAX_NARROW_PANEL_TICK_COUNT))
        panel.xaxis.set_major_formatter(FuncFormatter(convert_steps_to_thousands))
    panels[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)


def draw_learning_curve(log_file: Path, figure_file: Path) -> None:
    """학습 기록 표로 그림을 그린다. PPO는 그래프 2개(오차, 성공률과 탐색 잡음), SAC는 3개(오차, 성공률, 엔트로피
    계수)다.

    그래프마다 세로축은 하나만 쓴다. 단위가 다른 두 값을 한 그래프에 축 2개로 겹치면 선의 높이를 서로 비교하게 되기
    때문이다.
    """
    with log_file.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    is_sac_log = "entropy_coefficient" in rows[0]
    panel_count = 2
    if is_sac_log:
        panel_count = 3
    figure = Figure(figsize=FIGURE_SIZE_INCHES)
    panels = figure.subplots(1, panel_count)
    draw_training_error(panels[0], rows)
    draw_training_success_rate(panels[1], rows)
    if is_sac_log:
        draw_entropy_coefficient(panels[2], rows)
        narrow_panel_ticks(list(panels))
    figure.tight_layout()
    figure.savefig(figure_file, dpi=DOTS_PER_INCH)
    print(f"  그림 저장: {figure_file}")


def draw_evaluation_errors(results: list[ResultOfOneTarget], figure_file: Path) -> None:
    """평가한 목표들의 마지막 오차를 그린다. 왼쪽은 오차의 분포, 오른쪽은 위에서 본 목표의 위치와 오차다."""
    success_threshold_cm = SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER
    distances = [result.distance_at_the_end_in_meters * CENTIMETERS_PER_METER for result in results]
    forward = [result.position_of_the_target[0] for result in results]
    left_positions = [result.position_of_the_target[1] for result in results]
    figure = Figure(figsize=FIGURE_SIZE_INCHES)
    left, right = figure.subplots(1, 2)

    left.hist(distances, bins=HISTOGRAM_BIN_COUNT, color="tab:blue")
    left.axvline(
        success_threshold_cm, color="tab:red", linestyle="--", label=f"criterion {success_threshold_cm:.1f} cm"
    )
    left.set_xlabel("distance to the target at the end of its 4 s (cm)")
    left.set_ylabel("number of targets")
    left.set_title(f"Final error of {len(results)} targets (no exploration noise)")
    left.legend(fontsize=8)

    dots = right.scatter(left_positions, forward, c=distances, cmap="viridis", s=18)
    right.set_xlabel("y of the target (m, left of the arm is +)")
    right.set_ylabel("x of the target (m, in front of the arm)")
    right.set_title("Targets seen from above, colored by final error")
    right.invert_xaxis()
    right.set_aspect("equal")
    figure.colorbar(dots, ax=right, label="final error (cm)")

    figure.tight_layout()
    figure.savefig(figure_file, dpi=DOTS_PER_INCH)
    print(f"  그림 저장: {figure_file}")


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


def draw_video_frame(
    environment: So101ReachEnvironment, overview: mujoco.MjvCamera, font: ImageFont.FreeTypeFont, lines: tuple[str, str]
) -> numpy.ndarray:
    """지금의 장면을 두 방향에서 그리고, 아래 띠에 글 두 줄을 넣은 이미지 한 장."""
    images = [
        environment.render_camera_image(overview),
        environment.render_camera_image(NAME_OF_THE_TOP_CAMERA),
    ]
    strip = Image.new("RGB", (WIDTH_OF_THE_VIDEO, LABEL_STRIP_HEIGHT_PX), LABEL_STRIP_COLOR)
    pen = ImageDraw.Draw(strip)
    first_line, second_line = lines
    pen.text((LABEL_TEXT_LEFT_PX, FIRST_LINE_TOP_PX), first_line, fill=LABEL_TEXT_COLOR, font=font)
    pen.text((LABEL_TEXT_LEFT_PX, SECOND_LINE_TOP_PX), second_line, fill=LABEL_TEXT_COLOR, font=font)
    return numpy.concatenate([numpy.concatenate(images, axis=1), numpy.asarray(strip)], axis=0)


def make_label_lines(algorithm_name: str, episode_index: int, information: dict[str, object]) -> tuple[str, str]:
    """영상의 아래 띠에 넣는 글 두 줄. 글꼴에 한글이 없어서 영어로 쓴다."""
    distance_cm = information["distance_m"] * CENTIMETERS_PER_METER
    success_threshold_cm = SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER
    inside_text = "no"
    if information["is_success"]:
        inside_text = "yes"
    first_line = (
        f"SO-101 reach, {algorithm_name} policy without exploration noise | episode {episode_index + 1}"
        f" | target {information['target_index'] + 1} of {NUMBER_OF_TARGETS_IN_ONE_EPISODE} (green ball)"
        f" | {information['episode_time_s']:5.2f} s"
    )
    second_line = (
        f"distance from the gripper point to the target: {distance_cm:5.2f} cm"
        f" | inside the criterion ({success_threshold_cm:.1f} cm): {inside_text}"
    )
    return first_line, second_line


def record_video(
    policy: NoiseFreePolicy,
    training_facts: dict[str, object],
    episode_count: int,
    video_file: Path,
) -> None:
    """평가의 앞쪽 에피소드들을 실행하면서 스텝마다 한 장씩 영상에 추가한다."""
    algorithm_name = str(training_facts.get("algorithm", PPO_NAME))
    environment = environment_for_the_policy_of(training_facts)
    overview = make_overview_camera(environment.model)
    font = ImageFont.load_default(size=LABEL_FONT_SIZE)
    ffmpeg = start_ffmpeg_writer(video_file)
    frame_count = 0
    all_targets = targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)
    for episode_index in range(episode_count):
        options = {"positions_of_the_targets": all_targets[episode_index]}
        observation, _ = environment.reset(options=options)
        is_episode_over = False
        while not is_episode_over:
            action = policy.action_without_noise(observation)
            observation, _, terminated, truncated, information = environment.step(action)
            is_episode_over = terminated or truncated
            lines = make_label_lines(algorithm_name, episode_index, information)
            ffmpeg.stdin.write(draw_video_frame(environment, overview, font, lines).tobytes())
            frame_count += 1
    ffmpeg.stdin.close()
    ffmpeg_exit_code = ffmpeg.wait(timeout=FFMPEG_TIMEOUT_S)
    environment.close()
    if ffmpeg_exit_code != 0:
        message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {ffmpeg_exit_code})."
        raise RuntimeError(message)
    video_duration_s = frame_count / CONTROL_STEPS_PER_SECOND
    print(
        f"[영상] 저장: {video_file} ({video_duration_s:.1f}초, 1초에 {CONTROL_STEPS_PER_SECOND}장, "
        f"{WIDTH_OF_THE_VIDEO}×{HEIGHT_OF_THE_VIDEO}, 에피소드 {episode_count}개)"
    )


def main() -> None:
    arguments = parse_arguments()
    directory = arguments.directory
    policy, training_facts = load_the_policy(directory / NAME_OF_THE_POLICY_FILE)
    print(f"[정책] {directory / NAME_OF_THE_POLICY_FILE}")
    print(f"  학습 기록: {training_facts}")
    results = evaluate_policy(policy, training_facts, directory)
    print("[그림]")
    draw_learning_curve(directory / LOG_FILE_NAME, directory / LEARNING_CURVE_FILE_NAME)
    draw_evaluation_errors(results, directory / ERROR_FIGURE_FILE_NAME)
    if arguments.video_episodes > 0:
        record_video(policy, training_facts, arguments.video_episodes, directory / VIDEO_FILE_NAME)


if __name__ == "__main__":
    main()
