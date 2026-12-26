"""학습한 팔 뻗기 정책을 본다: 평가의 숫자, 그림 두 장, 영상.

1. 탐색 잡음 없이, 정해 둔 목표 300개(에피소드 100개)로 평가한다. 오차의 요약을 화면에 적고,
   목표마다의 결과를 표(evaluation_of_the_reach_policy.csv)로 남긴다.
   견줄 값으로, 팔이 시작 자세에 가만히 있을 때의 오차도 잰다.
2. 학습의 표(training_log.csv)로 학습 곡선의 그림(learning_curve.png)을, 평가의 결과로 오차의 그림
   (errors_of_the_evaluation.png)을 그린다.
3. 평가의 앞쪽 에피소드들을 영상(reach_policy.mp4)으로 남긴다. 왼쪽은 비스듬히 본 장면, 오른쪽은 위쪽 카메라다.
   초록 공이 목표다.

실행: python look_at_the_reach_policy.py --folder <학습의 결과가 있는 폴더> [--episodes-in-the-video 3]
  --episodes-in-the-video 0이면 영상은 만들지 않는다(평가와 그림만).
"""

import argparse
import csv
import subprocess
from pathlib import Path

import mujoco
import numpy
from look_at_the_table_scene import camera_that_sees_the_whole_desk
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image, ImageDraw, ImageFont
from so101_reach_environment import (
    HEIGHT_OF_A_PICTURE,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    WIDTH_OF_A_PICTURE,
    So101ReachEnvironment,
)
from so101_reach_policy import (
    NAME_OF_PPO,
    NAME_OF_THE_POLICY_FILE,
    PolicyOfAnyAlgorithm,
    ResultOfOneTarget,
    environment_for_the_policy_of,
    evaluate_without_noise,
    load_the_policy,
    summary_of,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAME_OF_THE_TOP_CAMERA

NAME_OF_THE_LOG = "training_log.csv"
NAME_OF_THE_TABLE_OF_THE_EVALUATION = "evaluation_of_the_reach_policy.csv"
NAME_OF_THE_LEARNING_CURVE = "learning_curve.png"
NAME_OF_THE_PICTURE_OF_THE_ERRORS = "errors_of_the_evaluation.png"
NAME_OF_THE_VIDEO = "reach_policy.mp4"
COLUMNS_OF_THE_TABLE_OF_THE_EVALUATION = (
    "number_of_the_episode",
    "number_of_the_target",
    "target_x_m",
    "target_y_m",
    "target_z_m",
    "distance_at_the_end_cm",
    "largest_distance_in_the_last_second_cm",
    "is_success",
    "stayed_inside_for_the_last_second",
    "largest_speed_of_a_joint_in_the_last_second_rad_per_s",
    "mean_size_of_the_action_in_the_last_second",
)

EPISODES_OF_THE_EVALUATION = 100
DEFAULT_EPISODES_IN_THE_VIDEO = 3
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0

NUMBER_OF_VIEWS = 2
HEIGHT_OF_THE_LABEL_STRIP = 60
WIDTH_OF_THE_VIDEO = WIDTH_OF_A_PICTURE * NUMBER_OF_VIEWS
HEIGHT_OF_THE_VIDEO = HEIGHT_OF_A_PICTURE + HEIGHT_OF_THE_LABEL_STRIP
SIZE_OF_THE_LABEL_TEXT = 22
LEFT_EDGE_OF_THE_LABEL_TEXT = 12
TOP_OF_THE_FIRST_LINE = 4
TOP_OF_THE_SECOND_LINE = 31
COLOR_OF_THE_LABEL_STRIP = (20, 20, 20)
COLOR_OF_THE_LABEL_TEXT = (255, 255, 255)
SECONDS_TO_WAIT_FOR_FFMPEG = 120

SIZE_OF_A_FIGURE_IN_INCHES = (12.0, 4.6)
DOTS_PER_INCH = 130
LARGEST_NUMBER_OF_TICKS_IN_A_NARROW_PANEL = 5
ONE_THOUSAND = 1_000
NUMBER_OF_BARS_IN_THE_HISTOGRAM = 30


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습한 팔 뻗기 정책의 평가, 그림, 영상을 만든다.")
    parser.add_argument("--folder", type=Path, required=True, help="training_log.csv와 policy.pt가 있는 폴더")
    parser.add_argument(
        "--episodes-in-the-video",
        type=int,
        default=DEFAULT_EPISODES_IN_THE_VIDEO,
        help="영상에 담을 에피소드의 수. 0이면 영상 없음",
    )
    return parser.parse_args()


class PolicyThatKeepsTheStartPose:
    """아무것도 배우지 않은 기준. 언제나 시작 자세를 유지하는 행동을 낸다."""

    def __init__(self, environment: So101ReachEnvironment) -> None:
        self.action = environment.action_that_keeps_the_targets.copy()

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측과 상관없이 같은 행동을 돌려준다."""
        del observation
        return self.action


def print_the_summary(title: str, results: list[ResultOfOneTarget]) -> None:
    """평가의 요약을 화면에 적는다."""
    summary = summary_of(results)
    criterion_in_centimeters = LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER
    number_of_successes = sum(1 for result in results if result.is_success)
    number_that_stayed = sum(1 for result in results if result.stayed_inside_for_the_last_second)
    print(f"  {title}")
    print(
        f"    목표 {summary.number_of_targets}개의 마지막 오차:"
        f" 평균 {summary.mean_distance * CENTIMETERS_PER_METER:.2f} cm,"
        f" 가운데값 {summary.median_distance * CENTIMETERS_PER_METER:.2f} cm,"
        f" 95% 지점 {summary.high_end_of_the_distance * CENTIMETERS_PER_METER:.2f} cm,"
        f" 가장 큰 값 {summary.largest_distance * CENTIMETERS_PER_METER:.2f} cm"
    )
    print(
        f"    4초가 끝났을 때 기준 오차 {criterion_in_centimeters:.1f} cm 안: "
        f"{number_of_successes}개({summary.fraction_of_successes * PERCENT:.1f}%)"
    )
    print(
        f"    마지막 1초 동안 계속 기준 오차 안: "
        f"{number_that_stayed}개({summary.fraction_that_stayed_inside_for_the_last_second * PERCENT:.1f}%)"
    )
    print(
        f"    마지막 1초 동안 가장 빨리 돈 관절의 속도(목표들의 가운데값): "
        f"{summary.median_of_the_largest_speed_of_a_joint_in_the_last_second:.3f} rad/s"
    )
    print(
        f"    마지막 1초 동안 행동의 크기(목표들의 가운데값. 1이면 스텝마다 가장 큰 폭으로 옮김): "
        f"{summary.median_size_of_the_action_in_the_last_second:.3f}"
    )


def save_the_table_of_the_evaluation(results: list[ResultOfOneTarget], file_of_the_table: Path) -> None:
    with file_of_the_table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS_OF_THE_TABLE_OF_THE_EVALUATION)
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
    print(f"  표 저장: {file_of_the_table}")


def evaluate_the_policy(
    policy: PolicyOfAnyAlgorithm, facts_of_the_training: dict[str, object], folder: Path
) -> list[ResultOfOneTarget]:
    """정책과, 시작 자세에 가만히 있는 기준을 같은 목표들로 평가한다. 정책의 결과를 돌려준다."""
    environment = environment_for_the_policy_of(facts_of_the_training)
    number_of_targets = EPISODES_OF_THE_EVALUATION * NUMBER_OF_TARGETS_IN_ONE_EPISODE
    print(f"[평가] 탐색 잡음 없이, 정해 둔 목표 {number_of_targets}개(에피소드 {EPISODES_OF_THE_EVALUATION}개)")
    results_of_the_policy = evaluate_without_noise(policy, environment, EPISODES_OF_THE_EVALUATION)
    print_the_summary("학습한 정책", results_of_the_policy)
    results_of_standing_still = evaluate_without_noise(
        PolicyThatKeepsTheStartPose(environment), environment, EPISODES_OF_THE_EVALUATION
    )
    print_the_summary("견줄 값: 시작 자세에 가만히 있을 때", results_of_standing_still)
    save_the_table_of_the_evaluation(results_of_the_policy, folder / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
    environment.close()
    return results_of_the_policy


def column_of_the_log(rows: list[dict[str, str]], name_of_the_column: str) -> tuple[list[float], list[float]]:
    """표에서 그 칸이 비어 있지 않은 줄만 골라, 스텝 수와 그 칸의 값을 돌려준다."""
    steps = []
    values = []
    for row in rows:
        if row[name_of_the_column] != "":
            steps.append(float(row["steps_done"]))
            values.append(float(row[name_of_the_column]))
    return steps, values


def draw_the_error_during_the_training(panel: Axes, rows: list[dict[str, str]]) -> None:
    """한 칸에, 목표에 준 시간이 끝났을 때의 오차를 환경 스텝에 대해 그린다."""
    criterion_in_centimeters = LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER
    steps, distances = column_of_the_log(rows, "mean_distance_at_the_end_of_a_target_with_noise_cm")
    panel.plot(steps, distances, color="tab:gray", linewidth=1.0, label="training (with exploration noise), mean")
    steps, distances = column_of_the_log(rows, "mean_distance_of_the_evaluation_cm")
    panel.plot(steps, distances, color="tab:blue", marker="o", markersize=3, label="evaluation (no noise), mean")
    steps, distances = column_of_the_log(rows, "largest_distance_of_the_evaluation_cm")
    panel.plot(steps, distances, color="tab:orange", marker="o", markersize=3, label="evaluation (no noise), largest")
    panel.axhline(
        criterion_in_centimeters, color="tab:red", linestyle="--", label=f"criterion {criterion_in_centimeters:.1f} cm"
    )
    panel.set_yscale("log")
    panel.set_xlabel("environment steps")
    panel.set_ylabel("distance to the target at the end of its 4 s (cm)")
    panel.set_title("Reach error")
    panel.grid(visible=True, which="both", alpha=0.3)
    panel.legend(fontsize=8)


def draw_the_success_during_the_training(panel: Axes, rows: list[dict[str, str]]) -> None:
    """한 칸에, 평가에서 성공한 비율을 그린다. PPO의 표면 탐색 잡음의 크기(행동의 표준편차)도 함께 그린다."""
    steps, fractions = column_of_the_log(rows, "fraction_of_successes_of_the_evaluation")
    panel.plot(
        steps, fractions, color="tab:blue", marker="o", markersize=3, label="evaluation: fraction inside the criterion"
    )
    panel.set_xlabel("environment steps")
    panel.set_ylabel("evaluation: fraction inside the criterion")
    panel.set_title("Success")
    if "mean_standard_deviation_of_the_actions" in rows[0]:
        steps, deviations = column_of_the_log(rows, "mean_standard_deviation_of_the_actions")
        panel.plot(steps, deviations, color="tab:green", label="standard deviation of the actions")
        panel.set_ylabel("fraction / standard deviation")
        panel.set_title("Success and exploration noise")
        panel.legend(fontsize=8)
    panel.grid(visible=True, alpha=0.3)


def draw_the_entropy_coefficient(panel: Axes, rows: list[dict[str, str]]) -> None:
    """한 칸에, SAC의 엔트로피 계수를 그린다. 1에서 시작해 0.01 아래로 내려가므로 로그 눈금이다."""
    steps, coefficients = column_of_the_log(rows, "entropy_coefficient")
    panel.plot(steps, coefficients, color="tab:green")
    panel.set_yscale("log")
    panel.set_xlabel("environment steps")
    panel.set_ylabel("entropy coefficient")
    panel.set_title("Entropy coefficient of SAC")
    panel.grid(visible=True, which="both", alpha=0.3)


def steps_in_thousands(steps: float, _position: int) -> str:
    """가로축의 눈금 글자: 50000 대신 50K."""
    return f"{steps / ONE_THOUSAND:g}K"


def fit_the_panels_to_a_narrow_width(panels: list[Axes]) -> None:
    """칸이 셋이면 칸이 좁아진다. 눈금의 글자가 겹치지 않게 줄이고, 첫 칸의 범례는 선을 가리지 않게 아래로 뺀다."""
    for panel in panels:
        panel.xaxis.set_major_locator(MaxNLocator(nbins=LARGEST_NUMBER_OF_TICKS_IN_A_NARROW_PANEL))
        panel.xaxis.set_major_formatter(FuncFormatter(steps_in_thousands))
    panels[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)


def draw_the_learning_curve(file_of_the_log: Path, file_of_the_picture: Path) -> None:
    """학습의 표로 그림을 그린다. PPO의 표면 두 칸(오차, 성공과 탐색 잡음), SAC의 표면 세 칸(오차, 성공, 엔트로피 계수).

    칸마다 세로축은 하나만 둔다. 크기가 다른 두 값을 한 칸에 두 축으로 겹치면 선의 높이를 서로 견주게 되기 때문이다.
    """
    with file_of_the_log.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    is_a_table_of_sac = "entropy_coefficient" in rows[0]
    number_of_panels = 2
    if is_a_table_of_sac:
        number_of_panels = 3
    figure = Figure(figsize=SIZE_OF_A_FIGURE_IN_INCHES)
    panels = figure.subplots(1, number_of_panels)
    draw_the_error_during_the_training(panels[0], rows)
    draw_the_success_during_the_training(panels[1], rows)
    if is_a_table_of_sac:
        draw_the_entropy_coefficient(panels[2], rows)
        fit_the_panels_to_a_narrow_width(list(panels))
    figure.tight_layout()
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)
    print(f"  그림 저장: {file_of_the_picture}")


def draw_the_errors_of_the_evaluation(results: list[ResultOfOneTarget], file_of_the_picture: Path) -> None:
    """평가한 목표들의 마지막 오차를 그린다. 왼쪽: 오차의 분포. 오른쪽: 위에서 본 목표의 자리와 오차."""
    criterion_in_centimeters = LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER
    distances = [result.distance_at_the_end_in_meters * CENTIMETERS_PER_METER for result in results]
    forward = [result.position_of_the_target[0] for result in results]
    to_the_left = [result.position_of_the_target[1] for result in results]
    figure = Figure(figsize=SIZE_OF_A_FIGURE_IN_INCHES)
    left, right = figure.subplots(1, 2)

    left.hist(distances, bins=NUMBER_OF_BARS_IN_THE_HISTOGRAM, color="tab:blue")
    left.axvline(
        criterion_in_centimeters, color="tab:red", linestyle="--", label=f"criterion {criterion_in_centimeters:.1f} cm"
    )
    left.set_xlabel("distance to the target at the end of its 4 s (cm)")
    left.set_ylabel("number of targets")
    left.set_title(f"Final error of {len(results)} targets (no exploration noise)")
    left.legend(fontsize=8)

    dots = right.scatter(to_the_left, forward, c=distances, cmap="viridis", s=18)
    right.set_xlabel("y of the target (m, left of the arm is +)")
    right.set_ylabel("x of the target (m, in front of the arm)")
    right.set_title("Targets seen from above, colored by final error")
    right.invert_xaxis()
    right.set_aspect("equal")
    figure.colorbar(dots, ax=right, label="final error (cm)")

    figure.tight_layout()
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)
    print(f"  그림 저장: {file_of_the_picture}")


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


def frame_of_the_video(
    environment: So101ReachEnvironment, overview: mujoco.MjvCamera, font: ImageFont.FreeTypeFont, lines: tuple[str, str]
) -> numpy.ndarray:
    """지금의 장면을 두 방향에서 그리고, 아래 띠에 글 두 줄을 찍은 그림 한 장."""
    pictures = [
        environment.picture_from_the_camera(overview),
        environment.picture_from_the_camera(NAME_OF_THE_TOP_CAMERA),
    ]
    strip = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_LABEL_STRIP), COLOR_OF_THE_LABEL_STRIP)
    pen = ImageDraw.Draw(strip)
    first_line, second_line = lines
    pen.text((LEFT_EDGE_OF_THE_LABEL_TEXT, TOP_OF_THE_FIRST_LINE), first_line, fill=COLOR_OF_THE_LABEL_TEXT, font=font)
    pen.text(
        (LEFT_EDGE_OF_THE_LABEL_TEXT, TOP_OF_THE_SECOND_LINE), second_line, fill=COLOR_OF_THE_LABEL_TEXT, font=font
    )
    return numpy.concatenate([numpy.concatenate(pictures, axis=1), numpy.asarray(strip)], axis=0)


def lines_of_the_label(
    name_of_the_algorithm: str, number_of_the_episode: int, information: dict[str, object]
) -> tuple[str, str]:
    """영상의 아래 띠에 찍는 글 두 줄. 글꼴에 한글이 없어 영어로 쓴다."""
    distance_in_centimeters = information["distance_in_meters"] * CENTIMETERS_PER_METER
    criterion_in_centimeters = LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER
    inside = "no"
    if information["is_success"]:
        inside = "yes"
    first_line = (
        f"SO-101 reach, {name_of_the_algorithm} policy without exploration noise | episode {number_of_the_episode + 1}"
        f" | target {information['number_of_the_target'] + 1} of {NUMBER_OF_TARGETS_IN_ONE_EPISODE} (green ball)"
        f" | {information['seconds_of_this_episode']:5.2f} s"
    )
    second_line = (
        f"distance from the gripper point to the target: {distance_in_centimeters:5.2f} cm"
        f" | inside the criterion ({criterion_in_centimeters:.1f} cm): {inside}"
    )
    return first_line, second_line


def record_the_video(
    policy: PolicyOfAnyAlgorithm,
    facts_of_the_training: dict[str, object],
    number_of_episodes: int,
    file_of_the_video: Path,
) -> None:
    """평가의 앞쪽 에피소드들을 돌리며 스텝마다 한 장씩 영상에 쓴다."""
    name_of_the_algorithm = str(facts_of_the_training.get("algorithm", NAME_OF_PPO))
    environment = environment_for_the_policy_of(facts_of_the_training)
    overview = camera_that_sees_the_whole_desk(environment.model)
    font = ImageFont.load_default(size=SIZE_OF_THE_LABEL_TEXT)
    ffmpeg = ffmpeg_that_writes(file_of_the_video)
    number_of_frames = 0
    all_targets = targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)
    for number_of_the_episode in range(number_of_episodes):
        options = {"positions_of_the_targets": all_targets[number_of_the_episode]}
        observation, _ = environment.reset(options=options)
        episode_is_over = False
        while not episode_is_over:
            action = policy.action_without_noise(observation)
            observation, _, terminated, truncated, information = environment.step(action)
            episode_is_over = terminated or truncated
            lines = lines_of_the_label(name_of_the_algorithm, number_of_the_episode, information)
            ffmpeg.stdin.write(frame_of_the_video(environment, overview, font, lines).tobytes())
            number_of_frames += 1
    ffmpeg.stdin.close()
    exit_code_of_ffmpeg = ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
    environment.close()
    if exit_code_of_ffmpeg != 0:
        message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code_of_ffmpeg})."
        raise RuntimeError(message)
    seconds_of_the_video = number_of_frames / CONTROL_STEPS_PER_SECOND
    print(
        f"[영상] 저장: {file_of_the_video} ({seconds_of_the_video:.1f}초, 1초에 {CONTROL_STEPS_PER_SECOND}장, "
        f"{WIDTH_OF_THE_VIDEO}×{HEIGHT_OF_THE_VIDEO}, 에피소드 {number_of_episodes}개)"
    )


def main() -> None:
    arguments = parsed_arguments()
    folder = arguments.folder
    policy, facts_of_the_training = load_the_policy(folder / NAME_OF_THE_POLICY_FILE)
    print(f"[정책] {folder / NAME_OF_THE_POLICY_FILE}")
    print(f"  학습의 기록: {facts_of_the_training}")
    results = evaluate_the_policy(policy, facts_of_the_training, folder)
    print("[그림]")
    draw_the_learning_curve(folder / NAME_OF_THE_LOG, folder / NAME_OF_THE_LEARNING_CURVE)
    draw_the_errors_of_the_evaluation(results, folder / NAME_OF_THE_PICTURE_OF_THE_ERRORS)
    if arguments.episodes_in_the_video > 0:
        record_the_video(policy, facts_of_the_training, arguments.episodes_in_the_video, folder / NAME_OF_THE_VIDEO)


if __name__ == "__main__":
    main()
