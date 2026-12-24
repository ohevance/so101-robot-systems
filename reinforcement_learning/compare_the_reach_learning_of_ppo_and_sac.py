"""같은 팔 뻗기를 PPO와 SAC로, 시드만 바꿔 여러 번 학습한 결과를 나란히 놓는다.

폴더 둘을 받는다. 폴더마다 시드의 수만큼 하위 폴더(seed_1, seed_2, ...)가 있어야 한다.
하위 폴더마다 있어야 하는 것: 학습의 표(training_log.csv), 평가 표(evaluation_of_the_reach_policy.csv),
정책 파일(policy.pt).

- 표 하나(학습하는 동안): 탐색 잡음 없는 평가(목표 30개)의 평균 오차가 기준 오차(1.5cm) 이하로 처음 내려온 스텝과 시간,
  그 뒤에 다시 기준을 넘은 평가의 수, 두 알고리즘이 모두 평가한 스텝 가운데 가장 늦은 스텝에서의 오차.
- 표 하나(학습을 마친 정책): 목표 300개의 평가.
- 표마다 끝에 시드들의 가운데값과, 가장 작은 값에서 가장 큰 값까지의 범위.
- 그림 한 장: 평가의 평균 오차를, 왼쪽은 환경 스텝에 대해 오른쪽은 시간에 대해 그린다.
  가는 선은 시드 하나이고 굵은 선은 시드들의 가운데값이다.

실행: python compare_the_reach_learning_of_ppo_and_sac.py --ppo <폴더> --sac <폴더> --picture <그림 파일>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from so101_reach_environment import LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
from so101_reach_policy import NAME_OF_PPO, NAME_OF_THE_POLICY_FILE, load_the_policy

NAME_OF_THE_LOG = "training_log.csv"
NAME_OF_THE_TABLE_OF_THE_EVALUATION = "evaluation_of_the_reach_policy.csv"
PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS = "seed_*"
CENTIMETERS_PER_METER = 100.0
CRITERION_IN_CENTIMETERS = LARGEST_ERROR_OF_A_SUCCESS_IN_METERS * CENTIMETERS_PER_METER
SPEED_THAT_COUNTS_AS_STILL_MOVING = 1.0
PERCENT_OF_THE_HIGH_END = 95
SIZE_OF_THE_FIGURE_IN_INCHES = (12.0, 4.8)
DOTS_PER_INCH = 150
COLORS_OF_THE_ALGORITHMS = ("#257de0", "#f47230")
COLOR_OF_THE_TEXT = "#191919"
COLOR_OF_THE_SECONDARY_TEXT = "#666666"
COLOR_OF_THE_GRID = "#e4e4e4"
ONE_THOUSAND = 1_000
ONE_MILLION = 1_000_000
TICKS_OF_THE_DISTANCE = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
TICKS_OF_THE_STEPS = (20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
TICKS_OF_THE_SECONDS = (10, 30, 100, 300, 1_000, 3_000, 10_000)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO와 SAC로 시드를 바꿔 학습한 팔 뻗기의 결과를 나란히 놓는다.")
    parser.add_argument("--ppo", type=Path, required=True, help="PPO의 시드 폴더들이 있는 폴더")
    parser.add_argument("--sac", type=Path, required=True, help="SAC의 시드 폴더들이 있는 폴더")
    parser.add_argument("--picture", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def rows_of(file_of_a_table: Path) -> list[dict[str, str]]:
    with file_of_a_table.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@dataclass
class EvaluationDuringTraining:
    """학습하는 동안 한 평가 하나: 그때까지의 환경 스텝, 시간(초), 목표 30개의 평균 오차(cm)."""

    steps: int
    seconds: float
    mean_distance_in_centimeters: float


@dataclass
class ResultOfOneTraining:
    """시드 하나의 학습에서 나온 것."""

    name_of_the_algorithm: str
    name_of_the_device: str
    seed: int
    steps_of_the_training: int
    seconds_of_the_training: float
    evaluations: list[EvaluationDuringTraining]
    distances_at_the_end_in_centimeters: numpy.ndarray
    number_inside_the_criterion: int
    number_that_stayed_inside: int
    number_still_moving: int


def evaluations_during_training(rows: list[dict[str, str]]) -> list[EvaluationDuringTraining]:
    """학습의 표에서 평가한 줄만 고른다."""
    evaluations = []
    for row in rows:
        if row["mean_distance_of_the_evaluation_cm"] != "":
            evaluations.append(
                EvaluationDuringTraining(
                    steps=int(row["steps_done"]),
                    seconds=float(row["seconds_since_the_start"]),
                    mean_distance_in_centimeters=float(row["mean_distance_of_the_evaluation_cm"]),
                )
            )
    return evaluations


def result_of_the_training_in(folder: Path) -> ResultOfOneTraining:
    """시드 하나의 폴더에서 세 파일을 읽는다."""
    _, facts_of_the_training = load_the_policy(folder / NAME_OF_THE_POLICY_FILE)
    rows_of_the_evaluation = rows_of(folder / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
    distances = numpy.array([float(row["distance_at_the_end_cm"]) for row in rows_of_the_evaluation])
    number_still_moving = 0
    for row in rows_of_the_evaluation:
        if float(row["largest_speed_of_a_joint_in_the_last_second_rad_per_s"]) > SPEED_THAT_COUNTS_AS_STILL_MOVING:
            number_still_moving += 1
    return ResultOfOneTraining(
        name_of_the_algorithm=str(facts_of_the_training.get("algorithm", NAME_OF_PPO)),
        # PPO의 학습 스크립트는 CPU에서만 계산하고, 계산한 곳을 적지 않는다.
        name_of_the_device=str(facts_of_the_training.get("device", "cpu")),
        seed=int(facts_of_the_training["seed"]),
        steps_of_the_training=int(facts_of_the_training["steps_done"]),
        seconds_of_the_training=float(facts_of_the_training["seconds_of_the_training"]),
        evaluations=evaluations_during_training(rows_of(folder / NAME_OF_THE_LOG)),
        distances_at_the_end_in_centimeters=distances,
        number_inside_the_criterion=sum(int(row["is_success"]) for row in rows_of_the_evaluation),
        number_that_stayed_inside=sum(int(row["stayed_inside_for_the_last_second"]) for row in rows_of_the_evaluation),
        number_still_moving=number_still_moving,
    )


def results_of_all_seeds_in(folder: Path) -> list[ResultOfOneTraining]:
    results = []
    for folder_of_a_seed in folder.glob(PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS):
        results.append(result_of_the_training_in(folder_of_a_seed))
    results.sort(key=seed_of)
    return results


def seed_of(result: ResultOfOneTraining) -> int:
    return result.seed


def first_evaluation_inside_the_criterion(result: ResultOfOneTraining) -> EvaluationDuringTraining | None:
    """학습하는 동안의 평가 가운데 평균 오차가 기준 오차 이하로 처음 내려온 것. 없으면 None."""
    for evaluation in result.evaluations:
        if evaluation.mean_distance_in_centimeters <= CRITERION_IN_CENTIMETERS:
            return evaluation
    return None


def evaluation_at(result: ResultOfOneTraining, steps: int) -> EvaluationDuringTraining:
    for evaluation in result.evaluations:
        if evaluation.steps == steps:
            return evaluation
    raise ValueError(f"{result.name_of_the_algorithm} 시드 {result.seed}에 {steps}스텝의 평가가 없습니다.")


def last_steps_that_all_have(results: list[ResultOfOneTraining]) -> int:
    """모든 학습이 평가한 스텝 가운데 가장 늦은 것."""
    common_steps = {evaluation.steps for evaluation in results[0].evaluations}
    for result in results[1:]:
        common_steps &= {evaluation.steps for evaluation in result.evaluations}
    return max(common_steps)


def text_of_the_range(values: list[float], number_of_digits: int) -> str:
    """가운데값(가장 작은 값~가장 큰 값)."""
    middle = float(numpy.median(values))
    return f"{middle:,.{number_of_digits}f}({min(values):,.{number_of_digits}f}~{max(values):,.{number_of_digits}f})"


def print_the_table_of_the_training(results: list[ResultOfOneTraining], common_steps: int) -> None:
    """학습하는 동안의 평가(목표 30개)에서 읽은 것을 시드마다 한 줄씩 찍는다."""
    print("  학습하는 동안의 평가(목표 30개의 평균 오차)")
    print(f"    시드 | 기준에 처음 이른 스텝 | 그때까지 초 | 그 뒤에 다시 넘은 평가 | {common_steps:,}스텝의 오차(cm)")
    first_steps = []
    first_seconds = []
    distances_at_the_common_steps = []
    for result in results:
        distance = evaluation_at(result, common_steps).mean_distance_in_centimeters
        distances_at_the_common_steps.append(distance)
        first_inside = first_evaluation_inside_the_criterion(result)
        if first_inside is None:
            print(f"    {result.seed:>4} | {'이르지 못함':>16} | {'-':>11} | {'-':>21} | {distance:>8.2f}")
            continue
        first_steps.append(first_inside.steps)
        first_seconds.append(first_inside.seconds)
        later_evaluations = [evaluation for evaluation in result.evaluations if evaluation.steps > first_inside.steps]
        number_above = 0
        for evaluation in later_evaluations:
            if evaluation.mean_distance_in_centimeters > CRITERION_IN_CENTIMETERS:
                number_above += 1
        text_of_the_later_evaluations = f"{len(later_evaluations)}번 가운데 {number_above}번"
        print(
            f"    {result.seed:>4} | {first_inside.steps:>21,} | {first_inside.seconds:>11,.1f}"
            f" | {text_of_the_later_evaluations:>16} | {distance:>8.2f}"
        )
    print(f"    기준에 이른 시드: {len(results)}개 가운데 {len(first_steps)}개")
    if first_steps:
        print(f"    처음 이른 스텝의 가운데값(범위): {text_of_the_range(first_steps, 0)}")
        print(f"    처음 이른 시간의 가운데값(범위): {text_of_the_range(first_seconds, 1)}초")
    print(f"    {common_steps:,}스텝의 오차의 가운데값(범위): {text_of_the_range(distances_at_the_common_steps, 2)} cm")


def print_the_table_of_the_finished_policies(results: list[ResultOfOneTraining]) -> None:
    """학습을 마친 정책의 평가(목표 300개)를 시드마다 한 줄씩 찍는다."""
    print(f"  학습을 마친 정책의 평가(목표 {len(results[0].distances_at_the_end_in_centimeters)}개, cm)")
    print("    시드 |  평균 | 가운데값 | 95% 지점 | 가장 큰 값 | 기준 안 | 1초 내내 안 | 끝까지 움직임")
    means = []
    for result in results:
        distances = result.distances_at_the_end_in_centimeters
        means.append(float(numpy.mean(distances)))
        print(
            f"    {result.seed:>4} | {numpy.mean(distances):>5.2f} | {numpy.median(distances):>8.2f}"
            f" | {numpy.percentile(distances, PERCENT_OF_THE_HIGH_END):>8.2f} | {numpy.max(distances):>10.2f}"
            f" | {result.number_inside_the_criterion:>5}개 | {result.number_that_stayed_inside:>9}개"
            f" | {result.number_still_moving:>11}개"
        )
    number_of_passes = sum(1 for mean in means if mean <= CRITERION_IN_CENTIMETERS)
    print(f"    평균 오차의 가운데값(범위): {text_of_the_range(means, 2)} cm")
    text_of_the_passes = f"{len(results)}개 가운데 {number_of_passes}개"
    print(f"    판정(평균 {CRITERION_IN_CENTIMETERS:.1f} cm 이하)을 통과한 시드: {text_of_the_passes}")


def print_the_results_of_one_algorithm(results: list[ResultOfOneTraining], common_steps: int) -> None:
    steps_per_second = [result.steps_of_the_training / result.seconds_of_the_training for result in results]
    seconds = [result.seconds_of_the_training for result in results]
    first = results[0]
    print(
        f"[{first.name_of_the_algorithm}] 시드 {len(results)}개, 시드마다 {first.steps_of_the_training:,}스텝"
        f", 신경망을 계산한 곳 {first.name_of_the_device}"
    )
    print(f"  학습 하나에 걸린 시간의 가운데값(범위): {text_of_the_range(seconds, 0)}초")
    print(f"  1초당 스텝의 가운데값(범위): {text_of_the_range(steps_per_second, 0)}")
    print_the_table_of_the_training(results, common_steps)
    print_the_table_of_the_finished_policies(results)


def short_text_of_a_number(value: float, _position: int) -> str:
    """눈금의 글자: 1,000 이상은 20K, 1M처럼 줄여 쓴다."""
    if value >= ONE_MILLION:
        return f"{value / ONE_MILLION:g}M"
    if value >= ONE_THOUSAND:
        return f"{value / ONE_THOUSAND:g}K"
    return f"{value:g}"


def ticks_inside(limits: tuple[float, float], ticks: tuple[float, ...]) -> list[float]:
    """축의 범위 안에 있는 눈금만 남긴다."""
    lowest, highest = limits
    return [tick for tick in ticks if lowest <= tick <= highest]


def dress_the_panel(panel: Axes, title: str, name_of_the_horizontal_axis: str, ticks: tuple[float, ...]) -> None:
    """두 칸에 똑같이 하는 일: 로그 눈금, 기준 오차의 선, 눈금의 글자, 옅은 격자."""
    panel.axhline(CRITERION_IN_CENTIMETERS, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.1)
    panel.annotate(
        f"criterion {CRITERION_IN_CENTIMETERS:.1f} cm",
        xy=(0.0, CRITERION_IN_CENTIMETERS),
        xycoords=("axes fraction", "data"),
        xytext=(6, -12),
        textcoords="offset points",
        horizontalalignment="left",
        fontsize=9,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_xticks(ticks_inside(panel.get_xlim(), ticks))
    panel.set_yticks(ticks_inside(panel.get_ylim(), TICKS_OF_THE_DISTANCE))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_formatter(FuncFormatter(short_text_of_a_number))
        axis.set_minor_formatter(NullFormatter())
    panel.set_title(title, fontsize=12, color=COLOR_OF_THE_TEXT)
    panel.set_xlabel(name_of_the_horizontal_axis, fontsize=10, color=COLOR_OF_THE_TEXT)
    panel.set_ylabel("mean distance to 30 targets, no noise (cm)", fontsize=10, color=COLOR_OF_THE_TEXT)
    panel.grid(visible=True, which="major", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_one_algorithm(left: Axes, right: Axes, results: list[ResultOfOneTraining], color: str) -> None:
    """시드마다 가는 선 하나, 그 위에 시드들의 가운데값을 굵은 선으로 그린다."""
    distances_of_the_seeds = []
    seconds_of_the_seeds = []
    steps = [evaluation.steps for evaluation in results[0].evaluations]
    for result in results:
        distances = [evaluation.mean_distance_in_centimeters for evaluation in result.evaluations]
        seconds = [evaluation.seconds for evaluation in result.evaluations]
        left.plot(steps, distances, color=color, linewidth=0.8, alpha=0.4)
        right.plot(seconds, distances, color=color, linewidth=0.8, alpha=0.4)
        distances_of_the_seeds.append(distances)
        seconds_of_the_seeds.append(seconds)
    middle_distances = numpy.median(numpy.array(distances_of_the_seeds), axis=0)
    middle_seconds = numpy.median(numpy.array(seconds_of_the_seeds), axis=0)
    label = f"{results[0].name_of_the_algorithm}, median of {len(results)} seeds"
    left.plot(steps, middle_distances, color=color, linewidth=2.2, label=label)
    right.plot(middle_seconds, middle_distances, color=color, linewidth=2.2, label=label)


def draw_the_comparison(results_of_the_algorithms: list[list[ResultOfOneTraining]], file_of_the_picture: Path) -> None:
    """왼쪽: 환경 스텝에 대한 평가 오차. 오른쪽: 시간에 대한 평가 오차. 두 칸 모두 가로와 세로가 로그 눈금이다."""
    figure = Figure(figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    left, right = figure.subplots(1, 2)
    for results, color in zip(results_of_the_algorithms, COLORS_OF_THE_ALGORITHMS, strict=True):
        draw_one_algorithm(left, right, results, color)
    dress_the_panel(left, "Error against environment steps", "environment steps", TICKS_OF_THE_STEPS)
    dress_the_panel(right, "Error against time", "seconds of training", TICKS_OF_THE_SECONDS)
    left.legend(fontsize=9, frameon=False, loc="lower left")
    right.legend(fontsize=9, frameon=False, loc="lower left")
    figure.text(
        0.5,
        0.01,
        "thin lines: one seed each",
        horizontalalignment="center",
        fontsize=9,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {file_of_the_picture}")


def main() -> None:
    arguments = parsed_arguments()
    results_of_ppo = results_of_all_seeds_in(arguments.ppo)
    results_of_sac = results_of_all_seeds_in(arguments.sac)
    common_steps = last_steps_that_all_have([*results_of_ppo, *results_of_sac])
    print_the_results_of_one_algorithm(results_of_ppo, common_steps)
    print_the_results_of_one_algorithm(results_of_sac, common_steps)
    draw_the_comparison([results_of_ppo, results_of_sac], arguments.picture)


if __name__ == "__main__":
    main()
