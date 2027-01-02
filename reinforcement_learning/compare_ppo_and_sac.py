"""같은 팔 뻗기 과제를 PPO와 SAC로 시드만 바꿔 여러 번 학습한 결과를 비교한다.

폴더 2개를 받는다. 폴더마다 시드의 수만큼 하위 폴더(seed_1, seed_2, ...)가 있어야 한다.
하위 폴더마다 있어야 하는 파일: 학습 기록 표(training_log.csv), 평가 표(evaluation_of_the_reach_policy.csv),
정책 파일(policy.pt).

- 첫 번째 표(학습하는 동안): 탐색 잡음 없이 한 평가(목표 30개)의 평균 오차가 합격 기준(1.5cm) 이하로 처음 내려온
  스텝과 시간, 그 뒤에 다시 기준을 넘은 평가의 수, 두 알고리즘이 모두 평가한 마지막 스텝에서의 오차.
- 두 번째 표(학습을 마친 정책): 목표 300개로 평가한 결과.
- 표마다 마지막 줄에 시드들의 중앙값과, 최솟값에서 최댓값까지의 범위를 적는다.
- 그림 한 장: 평가의 평균 오차. 왼쪽 그래프의 가로축은 환경 스텝, 오른쪽 그래프의 가로축은 시간이다.
  가는 선은 시드 하나이고 굵은 선은 시드들의 중앙값이다.

실행: python compare_ppo_and_sac.py --ppo <폴더> --sac <폴더> --image <그림을 저장할 파일>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from so101_reach_environment import SUCCESS_THRESHOLD_M
from so101_reach_policy import NAME_OF_THE_POLICY_FILE, PPO_NAME, load_the_policy

LOG_FILE_NAME = "training_log.csv"
EVALUATION_TABLE_NAME = "evaluation_of_the_reach_policy.csv"
SEED_DIRECTORY_PATTERN = "seed_*"
CENTIMETERS_PER_METER = 100.0
SUCCESS_THRESHOLD_CM = SUCCESS_THRESHOLD_M * CENTIMETERS_PER_METER
MOVING_SPEED_THRESHOLD_RADPS = 1.0
HIGH_PERCENTILE = 95
FIGURE_SIZE_INCHES = (12.0, 4.8)
DOTS_PER_INCH = 150
ALGORITHM_COLORS = ("#257de0", "#f47230")
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e4e4e4"
ONE_THOUSAND = 1_000
ONE_MILLION = 1_000_000
ERROR_TICKS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
STEP_TICKS = (20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
TIME_TICKS = (10, 30, 100, 300, 1_000, 3_000, 10_000)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO와 SAC로 시드를 바꿔 학습한 팔 뻗기의 결과를 비교한다.")
    parser.add_argument("--ppo", type=Path, required=True, help="PPO의 시드 폴더들이 있는 폴더")
    parser.add_argument("--sac", type=Path, required=True, help="SAC의 시드 폴더들이 있는 폴더")
    parser.add_argument("--image", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def read_rows(table_file: Path) -> list[dict[str, str]]:
    with table_file.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@dataclass
class TrainingEvaluation:
    """학습하는 동안 한 평가 하나: 그때까지의 환경 스텝, 지난 시간(초), 목표 30개의 평균 오차(cm)."""

    environment_steps: int
    elapsed_s: float
    mean_error_cm: float


@dataclass
class TrainingResult:
    """시드 하나의 학습 결과."""

    algorithm_name: str
    device_name: str
    seed: int
    training_steps: int
    training_time_s: float
    evaluations: list[TrainingEvaluation]
    final_errors_cm: numpy.ndarray
    success_count: int
    stayed_count: int
    moving_target_count: int


def extract_evaluations(rows: list[dict[str, str]]) -> list[TrainingEvaluation]:
    """학습 기록 표에서 평가를 한 줄만 고른다."""
    evaluations = []
    for row in rows:
        if row["evaluation_mean_error_cm"] != "":
            evaluations.append(
                TrainingEvaluation(
                    environment_steps=int(row["environment_steps"]),
                    elapsed_s=float(row["elapsed_s"]),
                    mean_error_cm=float(row["evaluation_mean_error_cm"]),
                )
            )
    return evaluations


def read_training_result(directory: Path) -> TrainingResult:
    """시드 하나의 폴더에서 파일 3개를 읽는다."""
    _, training_facts = load_the_policy(directory / NAME_OF_THE_POLICY_FILE)
    evaluation_rows = read_rows(directory / EVALUATION_TABLE_NAME)
    errors_cm = numpy.array([float(row["final_error_cm"]) for row in evaluation_rows])
    moving_target_count = 0
    for row in evaluation_rows:
        if float(row["last_second_max_joint_speed_radps"]) > MOVING_SPEED_THRESHOLD_RADPS:
            moving_target_count += 1
    return TrainingResult(
        algorithm_name=str(training_facts.get("algorithm", PPO_NAME)),
        # PPO의 학습 스크립트는 CPU에서만 계산하므로, 계산한 장치를 따로 적지 않는다.
        device_name=str(training_facts.get("device", "cpu")),
        seed=int(training_facts["seed"]),
        training_steps=int(training_facts["environment_steps"]),
        training_time_s=float(training_facts["training_time_s"]),
        evaluations=extract_evaluations(read_rows(directory / LOG_FILE_NAME)),
        final_errors_cm=errors_cm,
        success_count=sum(int(row["is_success"]) for row in evaluation_rows),
        stayed_count=sum(int(row["has_stayed_inside"]) for row in evaluation_rows),
        moving_target_count=moving_target_count,
    )


def read_all_seed_results(directory: Path) -> list[TrainingResult]:
    results = []
    for seed_directory in directory.glob(SEED_DIRECTORY_PATTERN):
        results.append(read_training_result(seed_directory))
    results.sort(key=get_seed)
    return results


def get_seed(result: TrainingResult) -> int:
    return result.seed


def find_first_passing_evaluation(result: TrainingResult) -> TrainingEvaluation | None:
    """학습하는 동안의 평가 가운데 평균 오차가 처음으로 합격 기준 이하로 내려온 것. 없으면 None이다."""
    for evaluation in result.evaluations:
        if evaluation.mean_error_cm <= SUCCESS_THRESHOLD_CM:
            return evaluation
    return None


def get_evaluation_at(result: TrainingResult, environment_steps: int) -> TrainingEvaluation:
    for evaluation in result.evaluations:
        if evaluation.environment_steps == environment_steps:
            return evaluation
    raise ValueError(f"{result.algorithm_name} 시드 {result.seed}에 {environment_steps}스텝의 평가가 없습니다.")


def find_last_common_step(results: list[TrainingResult]) -> int:
    """모든 학습에서 평가한 스텝 가운데 마지막 스텝."""
    common_step = {evaluation.environment_steps for evaluation in results[0].evaluations}
    for result in results[1:]:
        common_step &= {evaluation.environment_steps for evaluation in result.evaluations}
    return max(common_step)


def format_median_and_range(values: list[float], digit_count: int) -> str:
    """중앙값(최솟값~최댓값)."""
    median_value = float(numpy.median(values))
    return f"{median_value:,.{digit_count}f}({min(values):,.{digit_count}f}~{max(values):,.{digit_count}f})"


def print_training_table(results: list[TrainingResult], common_step: int) -> None:
    """학습하는 동안의 평가(목표 30개) 결과를 시드마다 한 줄씩 출력한다."""
    print("  학습하는 동안의 평가(목표 30개의 평균 오차)")
    print(
        f"    시드 | 기준 처음 통과한 스텝 | 걸린 시간(초) | 그 뒤에 기준을 넘은 평가 | {common_step:,}스텝의 오차(cm)"
    )
    first_steps = []
    first_passing_times_s = []
    errors_at_common_step_cm = []
    for result in results:
        error_cm = get_evaluation_at(result, common_step).mean_error_cm
        errors_at_common_step_cm.append(error_cm)
        first_passing = find_first_passing_evaluation(result)
        if first_passing is None:
            print(f"    {result.seed:>4} | {'통과 못 함':>16} | {'-':>11} | {'-':>21} | {error_cm:>8.2f}")
            continue
        first_steps.append(first_passing.environment_steps)
        first_passing_times_s.append(first_passing.elapsed_s)
        later_evaluations = [
            evaluation
            for evaluation in result.evaluations
            if evaluation.environment_steps > first_passing.environment_steps
        ]
        count_above_threshold = 0
        for evaluation in later_evaluations:
            if evaluation.mean_error_cm > SUCCESS_THRESHOLD_CM:
                count_above_threshold += 1
        later_evaluations_text = f"{len(later_evaluations)}번 가운데 {count_above_threshold}번"
        print(
            f"    {result.seed:>4} | {first_passing.environment_steps:>21,} | {first_passing.elapsed_s:>11,.1f}"
            f" | {later_evaluations_text:>16} | {error_cm:>8.2f}"
        )
    print(f"    기준을 통과한 시드: {len(results)}개 가운데 {len(first_steps)}개")
    if first_steps:
        print(f"    처음 통과한 스텝의 중앙값(범위): {format_median_and_range(first_steps, 0)}")
        print(f"    처음 통과한 시간의 중앙값(범위): {format_median_and_range(first_passing_times_s, 1)}초")
    print(f"    {common_step:,}스텝의 오차의 중앙값(범위): {format_median_and_range(errors_at_common_step_cm, 2)} cm")


def print_final_policy_table(results: list[TrainingResult]) -> None:
    """학습을 마친 정책의 평가(목표 300개) 결과를 시드마다 한 줄씩 출력한다."""
    print(f"  학습을 마친 정책의 평가(목표 {len(results[0].final_errors_cm)}개, cm)")
    print("    시드 |  평균 | 중앙값 | 95% 지점 | 최댓값 | 기준 통과 | 마지막 1초 동안 유지 | 계속 움직임")
    mean_errors_cm = []
    for result in results:
        errors_cm = result.final_errors_cm
        mean_errors_cm.append(float(numpy.mean(errors_cm)))
        print(
            f"    {result.seed:>4} | {numpy.mean(errors_cm):>5.2f} | {numpy.median(errors_cm):>8.2f}"
            f" | {numpy.percentile(errors_cm, HIGH_PERCENTILE):>8.2f} | {numpy.max(errors_cm):>10.2f}"
            f" | {result.success_count:>5}개 | {result.stayed_count:>9}개"
            f" | {result.moving_target_count:>11}개"
        )
    pass_count = sum(1 for mean in mean_errors_cm if mean <= SUCCESS_THRESHOLD_CM)
    print(f"    평균 오차의 중앙값(범위): {format_median_and_range(mean_errors_cm, 2)} cm")
    pass_count_text = f"{len(results)}개 가운데 {pass_count}개"
    print(f"    판정(평균 {SUCCESS_THRESHOLD_CM:.1f} cm 이하)을 통과한 시드: {pass_count_text}")


def print_algorithm_results(results: list[TrainingResult], common_step: int) -> None:
    steps_per_second = [result.training_steps / result.training_time_s for result in results]
    elapsed_times_s = [result.training_time_s for result in results]
    first_result = results[0]
    print(
        f"[{first_result.algorithm_name}] 시드 {len(results)}개, 시드마다 {first_result.training_steps:,}스텝"
        f", 신경망을 계산한 장치 {first_result.device_name}"
    )
    print(f"  학습 하나에 걸린 시간의 중앙값(범위): {format_median_and_range(elapsed_times_s, 0)}초")
    print(f"  1초당 스텝의 중앙값(범위): {format_median_and_range(steps_per_second, 0)}")
    print_training_table(results, common_step)
    print_final_policy_table(results)


def format_short_number(value: float, _position: int) -> str:
    """축 눈금의 글자. 1,000 이상은 20K, 1M처럼 줄여 쓴다."""
    if value >= ONE_MILLION:
        return f"{value / ONE_MILLION:g}M"
    if value >= ONE_THOUSAND:
        return f"{value / ONE_THOUSAND:g}K"
    return f"{value:g}"


def select_ticks_in_range(limits: tuple[float, float], ticks: tuple[float, ...]) -> list[float]:
    """축의 범위 안에 있는 눈금만 남긴다."""
    min_limit, max_limit = limits
    return [tick for tick in ticks if min_limit <= tick <= max_limit]


def style_panel(panel: Axes, title: str, x_axis_label: str, ticks: tuple[float, ...]) -> None:
    """두 그래프에 똑같이 적용하는 일: 로그 눈금, 합격 기준 선, 눈금의 글자, 옅은 격자."""
    panel.axhline(SUCCESS_THRESHOLD_CM, color=SECONDARY_TEXT_COLOR, linestyle=(0, (4, 3)), linewidth=1.1)
    panel.annotate(
        f"criterion {SUCCESS_THRESHOLD_CM:.1f} cm",
        xy=(0.0, SUCCESS_THRESHOLD_CM),
        xycoords=("axes fraction", "data"),
        xytext=(6, -12),
        textcoords="offset points",
        horizontalalignment="left",
        fontsize=9,
        color=SECONDARY_TEXT_COLOR,
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_xticks(select_ticks_in_range(panel.get_xlim(), ticks))
    panel.set_yticks(select_ticks_in_range(panel.get_ylim(), ERROR_TICKS))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_formatter(FuncFormatter(format_short_number))
        axis.set_minor_formatter(NullFormatter())
    panel.set_title(title, fontsize=12, color=TEXT_COLOR)
    panel.set_xlabel(x_axis_label, fontsize=10, color=TEXT_COLOR)
    panel.set_ylabel("mean distance to 30 targets, no noise (cm)", fontsize=10, color=TEXT_COLOR)
    panel.grid(visible=True, which="major", color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_algorithm(left: Axes, right: Axes, results: list[TrainingResult], color: str) -> None:
    """시드마다 가는 선을 하나씩 그리고, 그 위에 시드들의 중앙값을 굵은 선으로 그린다."""
    seed_errors_cm = []
    seed_times_s = []
    environment_steps = [evaluation.environment_steps for evaluation in results[0].evaluations]
    for result in results:
        errors_cm = [evaluation.mean_error_cm for evaluation in result.evaluations]
        elapsed_times_s = [evaluation.elapsed_s for evaluation in result.evaluations]
        left.plot(environment_steps, errors_cm, color=color, linewidth=0.8, alpha=0.4)
        right.plot(elapsed_times_s, errors_cm, color=color, linewidth=0.8, alpha=0.4)
        seed_errors_cm.append(errors_cm)
        seed_times_s.append(elapsed_times_s)
    median_errors_cm = numpy.median(numpy.array(seed_errors_cm), axis=0)
    median_times_s = numpy.median(numpy.array(seed_times_s), axis=0)
    label = f"{results[0].algorithm_name}, median of {len(results)} seeds"
    left.plot(environment_steps, median_errors_cm, color=color, linewidth=2.2, label=label)
    right.plot(median_times_s, median_errors_cm, color=color, linewidth=2.2, label=label)


def draw_comparison(results_by_algorithm: list[list[TrainingResult]], figure_file: Path) -> None:
    """왼쪽은 환경 스텝에 따른 평가 오차, 오른쪽은 시간에 따른 평가 오차다. 가로축과 세로축 모두 로그 눈금이다."""
    figure = Figure(figsize=FIGURE_SIZE_INCHES)
    left, right = figure.subplots(1, 2)
    for results, color in zip(results_by_algorithm, ALGORITHM_COLORS, strict=True):
        draw_algorithm(left, right, results, color)
    style_panel(left, "Error against environment steps", "environment steps", STEP_TICKS)
    style_panel(right, "Error against time", "seconds of training", TIME_TICKS)
    left.legend(fontsize=9, frameon=False, loc="lower left")
    right.legend(fontsize=9, frameon=False, loc="lower left")
    figure.text(
        0.5,
        0.01,
        "thin lines: one seed each",
        horizontalalignment="center",
        fontsize=9,
        color=SECONDARY_TEXT_COLOR,
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    figure.savefig(figure_file, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {figure_file}")


def main() -> None:
    arguments = parse_arguments()
    ppo_results = read_all_seed_results(arguments.ppo)
    sac_results = read_all_seed_results(arguments.sac)
    common_step = find_last_common_step([*ppo_results, *sac_results])
    print_algorithm_results(ppo_results, common_step)
    print_algorithm_results(sac_results, common_step)
    draw_comparison([ppo_results, sac_results], arguments.image)


if __name__ == "__main__":
    main()
