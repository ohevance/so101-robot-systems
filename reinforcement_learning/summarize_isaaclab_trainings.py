"""Isaac Lab에서 실행한 학습의 기록을 읽어서 표와 그림으로 정리한다.

하는 일은 아홉 가지다.
  1. 실행마다 한 줄씩 출력한다: 환경 수, 반복 수, 시드, 걸린 시간, 초당 스텝 수, GPU 메모리와 사용률, 성공률.
  2. 같은 표를 csv로 저장한다.
  3. 환경 수에 따른 속도를 출력하고 그림을 그린다(속도를 측정한 실행들).
  4. 학습 곡선을 그린다. 물리 엔진, 환경 수, 반복 수가 같고 시드만 다른 실행들을 한 묶음으로 본다.
  5. 환경 수만 다른 묶음들을 한 그림에서 비교한다(가로축은 반복, 스텝, 시간의 세 가지).
  6. 물리 엔진만 다른 묶음들을 한 그림에서 비교한다.
  7. 기본 반복 수보다 길게 실행한 학습에서, 반복 300번까지의 값과 그 뒤의 값을 출력한다.
  8. 환경 수만 다른 묶음들을 같은 스텝 수에서 비교한다(스텝이 가장 적은 묶음이 끝난 스텝에서).
  9. 묶음마다 학습률의 최댓값과 마지막 값, 정책의 표준편차의 마지막 값을 출력한다.

그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

실행: python summarize_isaaclab_trainings.py --runs-directory <runs 폴더> --output-directory <폴더>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from isaaclab_runs import (
    PHYSICS_NEWTON,
    PHYSICS_PHYSX,
    RUN_KINDS,
    SPEED_RUN,
    TRAINING_RUN,
    IsaacLabRun,
    compute_median,
    compute_steady_steps_per_second,
    compute_steps_to_iteration,
    compute_time_to_iteration_s,
    find_first_successful_iteration,
    read_runs,
)
from matplotlib.axes import Axes

LEARNED_SUCCESS_RATE = 0.99
# 같은 스텝 수에서 비교할 때 함께 출력하는 기준: 성공률의 중앙값이 처음으로 절반을 넘은 시점.
HALF_SUCCESS_RATE = 0.5
TABLE_NAME = "isaaclab_runs.csv"
SPEED_FIGURE_NAME = "isaaclab_speed_by_environments.png"
ENVIRONMENT_COUNT_FIGURE_NAME = "isaaclab_environments_side_by_side.png"
PHYSICS_FIGURE_NAME = "isaaclab_physics_side_by_side.png"
# 비교하는 묶음들의 반복 수와, 물리 엔진을 비교할 때의 환경 수(과제의 기본 설정).
COMPARED_ITERATION_COUNT = 300
PHYSICS_COMPARISON_ENVIRONMENT_COUNT = 4096
FINAL_ITERATION_COUNT = 50
LONG_TRAINING_CHECKPOINTS = (100, 200, 300, 500, 1000)
MIN_COMPARED_GROUP_COUNT = 2
DOTS_PER_INCH = 160
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#00b894"
YELLOW = "#f2a600"
GROUP_COLORS = (BLUE, ORANGE, GREEN, YELLOW)
TEXT_COLOR = "#191919"
GRID_COLOR = "#dddddd"
THIN_LINE_WIDTH = 0.8
THICK_LINE_WIDTH = 2.2
THIN_LINE_OPACITY = 0.55
BAND_OPACITY = 0.15
# 비교하는 그림에서 범례를 두는 높이와, 그래프들이 차지하는 높이(그림 전체가 1).
LEGEND_HEIGHT = 0.965
PANELS_TOP_HEIGHT = 0.93
LOWER_LIMIT_RATIO = 0.6
# 색만으로 구분하지 않도록 선의 모양도 묶음마다 다르게 한다.
GROUP_LINE_STYLES = ("-", "--", "-.", ":")
PHYSICS_LABELS = {PHYSICS_NEWTON: "Newton (MuJoCo Warp)", PHYSICS_PHYSX: "PhysX (ovphysx)"}

# 물리 엔진, 환경 수, 반복 수. 이 셋이 같고 시드만 다른 실행들이 한 묶음이다.
GroupKey = tuple[str, int, int]


@dataclass
class ComparedGroup:
    """비교할 묶음 하나: 그림에 적을 이름과, 시드만 다른 실행들."""

    label: str
    runs: list[IsaacLabRun]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Lab 학습 기록을 표와 그림으로 정리한다.")
    parser.add_argument("--runs-directory", type=Path, required=True, help="실행 폴더들이 들어 있는 runs 폴더")
    parser.add_argument("--output-directory", type=Path, required=True, help="표와 그림을 저장할 폴더")
    return parser.parse_args()


def describe_first_success(run: IsaacLabRun) -> tuple[str, str, str]:
    """성공률이 처음으로 0.99 이상이 된 반복과, 그때까지의 스텝 수와 시간. 기준에 못 미쳤으면 '-'로 적는다."""
    first_success_iteration = find_first_successful_iteration(run, LEARNED_SUCCESS_RATE)
    if first_success_iteration is None:
        return "-", "-", "-"
    return (
        str(first_success_iteration),
        f"{compute_steps_to_iteration(run, first_success_iteration):,}",
        f"{compute_time_to_iteration_s(run, first_success_iteration):.1f}",
    )


def make_table_row(run: IsaacLabRun) -> list[str]:
    final_success_rate = "-"
    final_episode_length = "-"
    if len(run.iterations) > 0:
        final_success_rate = f"{run.iterations[-1].success_rate:.4f}"
        final_episode_length = f"{run.iterations[-1].mean_episode_length:.2f}"
    first_success_iteration, steps_to_success, time_to_success_s = describe_first_success(run)
    return [
        run.name,
        run.physics,
        str(run.environment_count),
        str(run.requested_iteration_count),
        str(run.seed),
        str(run.exit_code),
        str(run.duration_s),
        f"{compute_steady_steps_per_second(run):.0f}",
        str(run.max_gpu_memory_mib),
        f"{run.median_gpu_utilization_percent:.0f}",
        final_success_rate,
        final_episode_length,
        first_success_iteration,
        steps_to_success,
        time_to_success_s,
    ]


def get_table_order(run: IsaacLabRun) -> tuple[int, str, int, int, int]:
    """표에 놓는 순서를 정한다: 확인, 속도 측정, 학습의 순서이고, 그 안에서는 물리 엔진, 환경 수, 반복 수, 시드의
    순서다."""
    return (RUN_KINDS.index(run.kind), run.physics, run.environment_count, run.requested_iteration_count, run.seed)


def print_and_save_table(runs: list[IsaacLabRun], table_path: Path) -> None:
    header = [
        "run",
        "physics",
        "environment_count",
        "iteration_count",
        "seed",
        "exit_code",
        "duration_s",
        "steps_per_second",
        "max_gpu_memory_mib",
        "median_gpu_utilization_percent",
        "final_success_rate",
        "final_mean_episode_length",
        "first_iteration_with_success_0.99",
        "steps_to_success",
        "time_to_success_s",
    ]
    rows = []
    for run in sorted(runs, key=get_table_order):
        rows.append(make_table_row(run))
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[표] 실행 {len(runs)}개")
    print(f"  '처음'은 성공률이 처음으로 {LEARNED_SUCCESS_RATE} 이상이 된 반복이다.")
    print("  '스텝'과 '초'는 그 반복까지의 스텝 수와 걸린 시간이다.")
    print("  'GPU %'는 GPU 메모리가 최댓값일 때(학습을 실행하는 동안) 2초마다 기록한 사용률의 중앙값이다.")
    print(
        "  실행 | 환경 | 반복 | 시드 | 걸린 시간 | 초당 스텝 | GPU MiB | GPU %"
        " | 마지막 성공률 | 마지막 에피소드 길이 | 처음 | 스텝 | 초"
    )
    for row in rows:
        print(
            f"  {row[0]} | {row[2]} | {row[3]} | {row[4]} | {row[6]}초 | {int(row[7]):,} | {row[8]} | {row[9]}"
            f" | {row[10]} | {row[11]} | {row[12]} | {row[13]} | {row[14]}"
        )
    print(f"[표] 저장: {table_path}")


def style_panel(panel: Axes, title: str, x_label: str, y_label: str) -> None:
    panel.set_title(title, fontsize=11, color=TEXT_COLOR, loc="left")
    panel.set_xlabel(x_label, fontsize=9, color=TEXT_COLOR)
    panel.set_ylabel(y_label, fontsize=9, color=TEXT_COLOR)
    panel.grid(visible=True, color=GRID_COLOR, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8, colors=TEXT_COLOR)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def select_speed_runs(runs: list[IsaacLabRun]) -> list[IsaacLabRun]:
    """속도를 측정한 실행 가운데 반복이 2회 이상 출력된 것을 고른다(속도를 계산할 때 첫 반복은 뺀다)."""
    speed_runs = []
    for run in runs:
        if run.kind == SPEED_RUN and len(run.iterations) > 1:
            speed_runs.append(run)
    return speed_runs


def compute_median_collection_and_learning_times_s(run: IsaacLabRun) -> tuple[float, float]:
    """첫 반복을 뺀 나머지에서, 경험을 모으는 시간과 신경망을 업데이트하는 시간의 중앙값을 각각 계산한다."""
    collection_times_s = []
    learning_times_s = []
    for iteration in run.iterations[1:]:
        collection_times_s.append(iteration.collection_time_s)
        learning_times_s.append(iteration.learning_time_s)
    return compute_median(collection_times_s), compute_median(learning_times_s)


def print_speed_table(runs: list[IsaacLabRun]) -> None:
    """속도를 측정한 실행을 환경 수가 적은 것부터 한 줄씩 출력한다. 마지막 두 칸은 환경이 가장 적은 실행과 비교한
    배수다."""
    speed_runs = sorted(select_speed_runs(runs), key=get_table_order)
    print(f"[속도] 속도를 측정한 실행 {len(speed_runs)}개 (첫 반복은 뺀다. 시간은 반복 1회의 중앙값이다)")
    print("  환경 | 초당 스텝 | 경험을 모으는 초 | 업데이트하는 초 | GPU MiB | 환경 수의 배수 | 초당 스텝의 배수")
    for run in speed_runs:
        collection_times_s, learning_times_s = compute_median_collection_and_learning_times_s(run)
        environment_ratio = run.environment_count / speed_runs[0].environment_count
        speed_ratio = compute_steady_steps_per_second(run) / compute_steady_steps_per_second(speed_runs[0])
        print(
            f"  {run.environment_count:,} | {compute_steady_steps_per_second(run):,.0f} | {collection_times_s:.3f}"
            f" | {learning_times_s:.3f} | {run.max_gpu_memory_mib} | {environment_ratio:.0f}"
            f" | {speed_ratio:.1f}"
        )


def save_speed_figure(runs: list[IsaacLabRun], figure_path: Path) -> None:
    """환경 수에 따른 초당 스텝 수와, 반복 1회에서 경험을 모으는 시간과 업데이트하는 시간을 그린다."""
    environment_counts = []
    speeds_sps = []
    collection_times_s = []
    learning_times_s = []
    for run in select_speed_runs(runs):
        environment_counts.append(run.environment_count)
        speeds_sps.append(compute_steady_steps_per_second(run))
        collection_time_s, learning_time_s = compute_median_collection_and_learning_times_s(run)
        collection_times_s.append(collection_time_s)
        learning_times_s.append(learning_time_s)
    # 환경 수가 적은 것부터 놓는다. 행의 첫 값이 환경 수라서, 행을 정렬하면 환경 수의 순서가 된다.
    rows = sorted(zip(environment_counts, speeds_sps, collection_times_s, learning_times_s, strict=True))
    environment_counts = [row[0] for row in rows]
    speeds_sps = [row[1] for row in rows]
    collection_times_s = [row[2] for row in rows]
    learning_times_s = [row[3] for row in rows]

    figure, (left, right) = pyplot.subplots(1, 2, figsize=(10.0, 4.0), dpi=DOTS_PER_INCH)
    left.plot(environment_counts, speeds_sps, color=BLUE, linewidth=THICK_LINE_WIDTH, marker="o", markersize=7)
    for environment_count, speed_sps in zip(environment_counts, speeds_sps, strict=True):
        left.annotate(
            f"{speed_sps:,.0f}", (environment_count, speed_sps), textcoords="offset points", xytext=(6, -12), fontsize=8
        )
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    # 가장 아래에 있는 점의 숫자가 가로축과 겹치지 않도록 아래를 비운다.
    left.set_ylim(bottom=min(speeds_sps) * LOWER_LIMIT_RATIO)
    left.set_xticks(environment_counts)
    left.set_xticklabels([f"{value:,}" for value in environment_counts])
    style_panel(left, "Environment steps per second", "parallel environments", "steps per second")

    right.plot(environment_counts, collection_times_s, color=BLUE, linewidth=THICK_LINE_WIDTH, marker="o", markersize=7)
    right.plot(environment_counts, learning_times_s, color=ORANGE, linewidth=THICK_LINE_WIDTH, marker="s", markersize=7)
    right.annotate(
        "collecting 24 steps of every environment",
        (environment_counts[0], collection_times_s[0]),
        textcoords="offset points",
        xytext=(4, 8),
        fontsize=8,
        color=TEXT_COLOR,
    )
    right.annotate(
        "updating the networks",
        (environment_counts[0], learning_times_s[0]),
        textcoords="offset points",
        xytext=(4, 8),
        fontsize=8,
        color=TEXT_COLOR,
    )
    right.set_xscale("log", base=2)
    right.set_xticks(environment_counts)
    right.set_xticklabels([f"{value:,}" for value in environment_counts])
    right.set_ylim(bottom=0.0)
    style_panel(right, "Seconds of one iteration", "parallel environments", "duration_s")
    figure.tight_layout()
    figure.savefig(figure_path)
    pyplot.close(figure)


def group_finished_trainings(runs: list[IsaacLabRun]) -> dict[GroupKey, list[IsaacLabRun]]:
    """끝까지 간 학습을 묶음으로 나눈다. 묶음 안에서는 시드의 순서로 놓는다."""
    groups: dict[GroupKey, list[IsaacLabRun]] = {}
    for run in runs:
        is_finished = run.exit_code == 0 and len(run.iterations) == run.requested_iteration_count
        if run.kind == TRAINING_RUN and is_finished:
            groups.setdefault((run.physics, run.environment_count, run.requested_iteration_count), []).append(run)
    for grouped_runs in groups.values():
        grouped_runs.sort(key=get_seed)
    return groups


def get_seed(run: IsaacLabRun) -> int:
    return run.seed


def get_success_rates(run: IsaacLabRun) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.success_rate)
    return values


def get_episode_lengths(run: IsaacLabRun) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.mean_episode_length)
    return values


def get_learning_rates(run: IsaacLabRun) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.learning_rate)
    return values


def get_policy_standard_deviations(run: IsaacLabRun) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.mean_policy_standard_deviation)
    return values


def compute_median_curve(curves: list[list[float]]) -> list[float]:
    """반복마다 시드들의 중앙값을 계산한다."""
    medians = []
    for iteration_values in zip(*curves, strict=True):
        medians.append(compute_median(list(iteration_values)))
    return medians


def make_group_name(key: GroupKey) -> str:
    physics_engine, environment_count, iteration_count = key
    return f"{physics_engine}_{environment_count}_envs_{iteration_count}_iterations"


def plot_seeds_and_median(panel: Axes, iteration_numbers: list[int], curves: list[list[float]], color: str) -> None:
    """가는 선은 시드 하나, 굵은 선은 시드들의 중앙값이다."""
    for curve in curves:
        panel.plot(iteration_numbers, curve, color=color, linewidth=THIN_LINE_WIDTH, alpha=THIN_LINE_OPACITY)
    panel.plot(iteration_numbers, compute_median_curve(curves), color=color, linewidth=THICK_LINE_WIDTH)


def save_group_figure(key: GroupKey, group_runs: list[IsaacLabRun], figure_path: Path) -> None:
    """한 묶음의 학습 곡선 4개를 그린다: 성공률, 에피소드의 길이, 학습률, 정책의 표준편차."""
    physics_engine, environment_count, iteration_count = key
    iteration_numbers = list(range(1, iteration_count + 1))
    success_rate_curves = []
    episode_length_curves = []
    learning_rate_curves = []
    standard_deviation_curves = []
    for run in group_runs:
        success_rate_curves.append(get_success_rates(run))
        episode_length_curves.append(get_episode_lengths(run))
        learning_rate_curves.append(get_learning_rates(run))
        standard_deviation_curves.append(get_policy_standard_deviations(run))

    figure, panels = pyplot.subplots(2, 2, figsize=(10.0, 7.0), dpi=DOTS_PER_INCH)
    upper_left = panels[0][0]
    upper_right = panels[0][1]
    lower_left = panels[1][0]
    lower_right = panels[1][1]

    plot_seeds_and_median(upper_left, iteration_numbers, success_rate_curves, BLUE)
    upper_left.axhline(LEARNED_SUCCESS_RATE, color=TEXT_COLOR, linewidth=0.8, linestyle="--")
    upper_left.annotate(
        f"{LEARNED_SUCCESS_RATE}",
        (iteration_count, LEARNED_SUCCESS_RATE),
        textcoords="offset points",
        xytext=(-22, -11),
        fontsize=8,
        color=TEXT_COLOR,
    )
    upper_left.set_ylim(0.0, 1.03)
    style_panel(upper_left, "Share ended by success", "iteration", "share (1.0 = every environment)")

    plot_seeds_and_median(upper_right, iteration_numbers, episode_length_curves, ORANGE)
    upper_right.set_yscale("log")
    style_panel(upper_right, "Mean length of an episode", "iteration", "steps (30 steps = 1 second)")

    plot_seeds_and_median(lower_left, iteration_numbers, learning_rate_curves, GREEN)
    lower_left.set_yscale("log")
    style_panel(lower_left, "Learning rate (the library adapts it)", "iteration", "learning rate")

    plot_seeds_and_median(lower_right, iteration_numbers, standard_deviation_curves, YELLOW)
    lower_right.set_ylim(bottom=0.0)
    style_panel(lower_right, "Mean standard deviation of the policy", "iteration", "standard deviation of the action")

    seeds_text = f"{len(group_runs)} seeds: thin lines are seeds, the thick line is the median"
    if len(group_runs) == 1:
        seeds_text = "1 seed"
    figure.suptitle(
        f"{PHYSICS_LABELS[physics_engine]}, {environment_count:,} environments, {seeds_text}",
        fontsize=9,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    figure.savefig(figure_path)
    pyplot.close(figure)


def compute_times_at_iterations_s(run: IsaacLabRun) -> list[float]:
    """첫 반복부터 각 반복이 끝날 때까지 걸린 시간을 계산한다."""
    times_s = []
    elapsed_time_s = 0.0
    for iteration in run.iterations:
        elapsed_time_s += iteration.iteration_duration_s
        times_s.append(elapsed_time_s)
    return times_s


def compute_steps_at_iterations(run: IsaacLabRun) -> list[float]:
    """각 반복이 끝날 때까지 모든 환경에서 모은 스텝 수를 계산한다."""
    steps_by_iteration = []
    for iteration in run.iterations:
        steps_by_iteration.append(float(compute_steps_to_iteration(run, iteration.iteration_number)))
    return steps_by_iteration


def compute_min_curve(curves: list[list[float]]) -> list[float]:
    min_values = []
    for iteration_values in zip(*curves, strict=True):
        min_values.append(min(iteration_values))
    return min_values


def compute_max_curve(curves: list[list[float]]) -> list[float]:
    max_values = []
    for iteration_values in zip(*curves, strict=True):
        max_values.append(max(iteration_values))
    return max_values


def select_environment_count_comparison(groups: dict[GroupKey, list[IsaacLabRun]]) -> list[ComparedGroup]:
    """Newton으로 같은 횟수만큼 반복한 묶음들을, 환경 수가 적은 것부터 고른다."""
    compared_groups = []
    for key in sorted(groups):
        physics_engine, environment_count, iteration_count = key
        if physics_engine == PHYSICS_NEWTON and iteration_count == COMPARED_ITERATION_COUNT:
            compared_groups.append(ComparedGroup(label=f"{environment_count:,} environments", runs=groups[key]))
    return compared_groups


def select_physics_comparison(groups: dict[GroupKey, list[IsaacLabRun]]) -> list[ComparedGroup]:
    """환경 수와 반복 수가 과제의 기본 설정과 같은 묶음들을 Newton, PhysX의 순서로 고른다."""
    compared_groups = []
    for physics_engine in (PHYSICS_NEWTON, PHYSICS_PHYSX):
        key = (physics_engine, PHYSICS_COMPARISON_ENVIRONMENT_COUNT, COMPARED_ITERATION_COUNT)
        if key in groups:
            compared_groups.append(ComparedGroup(label=PHYSICS_LABELS[physics_engine], runs=groups[key]))
    return compared_groups


def plot_groups(
    panel: Axes, compared_groups: list[ComparedGroup], x_values: list[list[float]], curves: list[list[list[float]]]
) -> None:
    """묶음마다 시드들의 중앙값을 굵은 선으로, 최솟값과 최댓값 사이를 옅은 띠로 그린다."""
    for group_index, compared_group in enumerate(compared_groups):
        color = GROUP_COLORS[group_index]
        panel.fill_between(
            x_values[group_index],
            compute_min_curve(curves[group_index]),
            compute_max_curve(curves[group_index]),
            color=color,
            alpha=BAND_OPACITY,
            linewidth=0.0,
        )
        panel.plot(
            x_values[group_index],
            compute_median_curve(curves[group_index]),
            color=color,
            linewidth=THICK_LINE_WIDTH,
            linestyle=GROUP_LINE_STYLES[group_index],
            label=compared_group.label,
        )


def save_comparison_figure(compared_groups: list[ComparedGroup], title: str, figure_path: Path) -> None:
    """묶음들을 한 그림에서 비교한다. 윗줄은 성공률, 아랫줄은 에피소드의 길이다. 가로축은 반복, 스텝, 시간이다."""
    iteration_numbers_by_group = []
    steps_by_group = []
    times_by_group_s = []
    success_rate_curves = []
    episode_length_curves = []
    for compared_group in compared_groups:
        iteration_numbers_by_group.append(
            [float(iteration_number) for iteration_number in range(1, len(compared_group.runs[0].iterations) + 1)]
        )
        steps_by_group.append(compute_steps_at_iterations(compared_group.runs[0]))
        times_by_seed_s = []
        success_rates_by_seed = []
        episode_lengths_by_seed = []
        for run in compared_group.runs:
            times_by_seed_s.append(compute_times_at_iterations_s(run))
            success_rates_by_seed.append(get_success_rates(run))
            episode_lengths_by_seed.append(get_episode_lengths(run))
        times_by_group_s.append(compute_median_curve(times_by_seed_s))
        success_rate_curves.append(success_rates_by_seed)
        episode_length_curves.append(episode_lengths_by_seed)

    figure, panels = pyplot.subplots(2, 3, figsize=(13.0, 7.0), dpi=DOTS_PER_INCH)
    x_values_and_labels = (
        (iteration_numbers_by_group, "iteration"),
        (steps_by_group, "environment steps (all environments together)"),
        (times_by_group_s, "seconds of training"),
    )
    for column_index, (x_values, x_label) in enumerate(x_values_and_labels):
        upper = panels[0][column_index]
        lower = panels[1][column_index]
        plot_groups(upper, compared_groups, x_values, success_rate_curves)
        upper.axhline(LEARNED_SUCCESS_RATE, color=TEXT_COLOR, linewidth=0.8, linestyle="--")
        upper.set_ylim(0.0, 1.03)
        style_panel(upper, "Share ended by success", x_label, "share (1.0 = every environment)")
        plot_groups(lower, compared_groups, x_values, episode_length_curves)
        lower.set_yscale("log")
        style_panel(lower, "Mean length of an episode", x_label, "steps (30 steps = 1 second)")
    for row_index in (0, 1):
        panels[row_index][1].set_xscale("log")
    figure.suptitle(
        f"{title}: the line is the median of the seeds, the band runs from the lowest seed to the highest",
        fontsize=9,
        color=TEXT_COLOR,
    )
    # 범례가 곡선을 가리지 않도록 그림의 위쪽, 제목 아래에 한 줄로 놓는다.
    legend_lines, legend_labels = panels[0][0].get_legend_handles_labels()
    figure.legend(
        legend_lines,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, LEGEND_HEIGHT),
        ncol=len(legend_labels),
        fontsize=9,
        frameon=False,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, PANELS_TOP_HEIGHT))
    figure.savefig(figure_path)
    pyplot.close(figure)


def format_median_and_range(values: list[float], digits: int) -> str:
    """'중앙값(최솟값~최댓값)'의 글을 만든다. 값이 없으면 '-'이다."""
    if len(values) == 0:
        return "-"
    return f"{compute_median(values):,.{digits}f}({min(values):,.{digits}f}~{max(values):,.{digits}f})"


def print_group_comparison(compared_groups: list[ComparedGroup], title: str) -> None:
    print(f"[비교] {title} (값은 시드들의 중앙값(최솟값~최댓값)이다)")
    print(f"  '반복', '스텝', '초'는 성공률이 처음으로 {LEARNED_SUCCESS_RATE} 이상이 된 시점의 값이다.")
    print("  기준에 못 미친 시드는 그 세 칸에서 뺀다.")
    print("  '모으는 초'와 '업데이트하는 초'는 반복 1회에서 경험을 모으는 시간과 신경망을 업데이트하는 시간이다.")
    print(
        "  묶음 | 시드 | 초당 스텝 | GPU MiB | GPU % | 반복 1회의 초 | 모으는 초 | 업데이트하는 초"
        " | 기준을 넘은 시드 | 반복 | 스텝 | 초 | 마지막 에피소드 길이"
    )
    for compared_group in compared_groups:
        speeds_sps = []
        max_memories_mib = []
        utilizations = []
        iteration_durations_s = []
        collection_times_s = []
        learning_times_s = []
        first_success_iterations = []
        first_success_steps = []
        first_success_times_s = []
        final_lengths = []
        for run in compared_group.runs:
            speeds_sps.append(compute_steady_steps_per_second(run))
            max_memories_mib.append(float(run.max_gpu_memory_mib))
            utilizations.append(run.median_gpu_utilization_percent)
            collection_time_s, learning_time_s = compute_median_collection_and_learning_times_s(run)
            collection_times_s.append(collection_time_s)
            learning_times_s.append(learning_time_s)
            durations_s = []
            for iteration in run.iterations[1:]:
                durations_s.append(iteration.iteration_duration_s)
            iteration_durations_s.append(compute_median(durations_s))
            final_lengths.append(run.iterations[-1].mean_episode_length)
            first_success_iteration = find_first_successful_iteration(run, LEARNED_SUCCESS_RATE)
            if first_success_iteration is not None:
                first_success_iterations.append(float(first_success_iteration))
                first_success_steps.append(float(compute_steps_to_iteration(run, first_success_iteration)))
                first_success_times_s.append(compute_time_to_iteration_s(run, first_success_iteration))
        print(
            f"  {compared_group.label} | {len(compared_group.runs)} | {format_median_and_range(speeds_sps, 0)}"
            f" | {format_median_and_range(max_memories_mib, 0)}"
            f" | {format_median_and_range(utilizations, 0)}"
            f" | {format_median_and_range(iteration_durations_s, 3)}"
            f" | {format_median_and_range(collection_times_s, 3)}"
            f" | {format_median_and_range(learning_times_s, 3)}"
            f" | {len(first_success_iterations)} | {format_median_and_range(first_success_iterations, 0)}"
            f" | {format_median_and_range(first_success_steps, 0)}"
            f" | {format_median_and_range(first_success_times_s, 1)}"
            f" | {format_median_and_range(final_lengths, 2)}"
        )


def find_nearest_step_index(steps_by_iteration: list[float], target_steps: float) -> int:
    """스텝 수가 주어진 값과 가장 가까운 반복이 몇 번째인지 찾는다(0부터)."""
    nearest_index = 0
    for index, iteration_steps in enumerate(steps_by_iteration):
        if abs(iteration_steps - target_steps) < abs(steps_by_iteration[nearest_index] - target_steps):
            nearest_index = index
    return nearest_index


def find_first_index_at_or_above(values: list[float], threshold: float) -> int | None:
    """값이 처음으로 기준 이상이 된 것이 몇 번째인지 찾는다(0부터). 끝까지 기준에 못 미치면 None이다."""
    for index, value in enumerate(values):
        if value >= threshold:
            return index
    return None


def find_max_index(values: list[float]) -> int:
    """가장 큰 값이 몇 번째인지 찾는다(0부터). 같은 값이 여러 개면 첫 번째 것이다."""
    max_index = 0
    for index, value in enumerate(values):
        if value > values[max_index]:
            max_index = index
    return max_index


def compute_median_success_rates(compared_group: ComparedGroup) -> list[float]:
    """반복마다 그 묶음에 있는 시드들의 성공률의 중앙값을 계산한다."""
    curves = []
    for run in compared_group.runs:
        curves.append(get_success_rates(run))
    return compute_median_curve(curves)


def print_success_rates_at_same_steps(compared_groups: list[ComparedGroup]) -> None:
    """환경 수가 다른 묶음들을 같은 스텝 수에서 비교한다. 스텝이 가장 적은 묶음이 끝난 스텝을 기준으로 삼는다.

    반복 수가 같으면 환경이 적은 묶음은 스텝도 적게 쓴다. 그 묶음의 성공률이 낮은 이유가 스텝이 적어서인지 확인하려면,
    다른 묶음들이 같은 스텝을 썼을 때의 성공률과 비교해야 한다.
    """
    min_step_count = compute_steps_at_iterations(compared_groups[0].runs[0])[-1]
    for compared_group in compared_groups:
        min_step_count = min(min_step_count, compute_steps_at_iterations(compared_group.runs[0])[-1])
    print(
        f"[같은 스텝에서 비교] 스텝이 가장 적은 묶음이 끝난 {min_step_count:,.0f}스텝에서 비교한다"
        " (성공률은 시드들의 중앙값이다)"
    )
    print(f"  '절반'은 성공률의 중앙값이 처음으로 {HALF_SUCCESS_RATE} 이상이 된 시점이다. 기준에 못 미쳤으면 '-'이다.")
    print("  묶음 | 비교한 반복 | 그때의 스텝 | 그때의 성공률 | 성공률의 최댓값(반복) | 절반의 반복 | 절반의 스텝")
    for compared_group in compared_groups:
        steps_by_iteration = compute_steps_at_iterations(compared_group.runs[0])
        success_rates = compute_median_success_rates(compared_group)
        iteration_numbers = []
        for iteration in compared_group.runs[0].iterations:
            iteration_numbers.append(iteration.iteration_number)
        nearest_index = find_nearest_step_index(steps_by_iteration, min_step_count)
        max_index = find_max_index(success_rates)
        half_index = find_first_index_at_or_above(success_rates, HALF_SUCCESS_RATE)
        half_success_iteration = "-"
        half_success_steps = "-"
        if half_index is not None:
            half_success_iteration = str(iteration_numbers[half_index])
            half_success_steps = f"{steps_by_iteration[half_index]:,.0f}"
        print(
            f"  {compared_group.label} | {iteration_numbers[nearest_index]} | {steps_by_iteration[nearest_index]:,.0f}"
            f" | {success_rates[nearest_index]:.4f}"
            f" | {success_rates[max_index]:.4f}({iteration_numbers[max_index]})"
            f" | {half_success_iteration} | {half_success_steps}"
        )


def compute_recent_mean(values: list[float], iteration_count: int) -> float:
    """그 반복까지의 값 가운데 마지막 50개의 평균을 계산한다. 반복 1회의 값은 변동이 커서, 여러 개의 평균으로
    비교한다."""
    values_so_far = values[:iteration_count]
    recent_values = values_so_far[-FINAL_ITERATION_COUNT:]
    return sum(recent_values) / len(recent_values)


def print_long_trainings(groups: dict[GroupKey, list[IsaacLabRun]]) -> None:
    """기본 반복 수보다 길게 실행한 학습에서, 반복 300번까지의 값과 그 뒤의 값을 비교한다."""
    for key in sorted(groups):
        trained_iteration_count = key[2]
        if trained_iteration_count <= COMPARED_ITERATION_COUNT:
            continue
        print(f"[긴 학습] {make_group_name(key)} (그 반복까지의 마지막 {FINAL_ITERATION_COUNT}번의 평균)")
        print("  시드 | 반복 | 에피소드의 길이 | 성공률 | 정책의 표준편차 | 학습률")
        for run in groups[key]:
            for iteration_count in LONG_TRAINING_CHECKPOINTS:
                if iteration_count > trained_iteration_count:
                    continue
                print(
                    f"  {run.seed} | {iteration_count}"
                    f" | {compute_recent_mean(get_episode_lengths(run), iteration_count):.2f}"
                    f" | {compute_recent_mean(get_success_rates(run), iteration_count):.4f}"
                    f" | {compute_recent_mean(get_policy_standard_deviations(run), iteration_count):.3f}"
                    f" | {compute_recent_mean(get_learning_rates(run), iteration_count):.6f}"
                )


def print_groups(groups: dict[GroupKey, list[IsaacLabRun]]) -> None:
    print(f"[묶음] 시드만 다른 학습의 묶음 {len(groups)}개 (값은 시드들의 중앙값과 범위다)")
    for key in sorted(groups):
        group_runs = groups[key]
        first_success_iterations = []
        first_success_times_s = []
        final_lengths = []
        final_success_rates = []
        min_final_success_rates = []
        for run in group_runs:
            final_success_rates.append(run.iterations[-1].success_rate)
            final_lengths.append(run.iterations[-1].mean_episode_length)
            min_final_success_rates.append(min(get_success_rates(run)[-FINAL_ITERATION_COUNT:]))
            first_success_iteration = find_first_successful_iteration(run, LEARNED_SUCCESS_RATE)
            if first_success_iteration is not None:
                first_success_iterations.append(float(first_success_iteration))
                first_success_times_s.append(compute_time_to_iteration_s(run, first_success_iteration))
        summary_text = f"  {make_group_name(key)}: 시드 {len(group_runs)}개"
        summary_text += f" | 마지막 성공률 {compute_median(final_success_rates):.4f}"
        summary_text += f"({min(final_success_rates):.4f}~{max(final_success_rates):.4f})"
        summary_text += f" | 마지막 에피소드 길이 {compute_median(final_lengths):.2f}"
        summary_text += f"({min(final_lengths):.2f}~{max(final_lengths):.2f})"
        if len(first_success_iterations) > 0:
            summary_text += (
                f" | 처음으로 {LEARNED_SUCCESS_RATE} 이상이 된 시드 {len(first_success_iterations)}개"
                f": 반복 {compute_median(first_success_iterations):.0f}"
                f"({min(first_success_iterations):.0f}~{max(first_success_iterations):.0f})"
                f", {compute_median(first_success_times_s):.1f}초"
                f"({min(first_success_times_s):.1f}~{max(first_success_times_s):.1f})"
            )
        else:
            summary_text += f" | {LEARNED_SUCCESS_RATE} 이상이 된 시드 없음"
        summary_text += f" | 마지막 {FINAL_ITERATION_COUNT}번에서 성공률의 최솟값 {min(min_final_success_rates):.4f}"
        print(summary_text)


def print_learning_rates_and_standard_deviations(groups: dict[GroupKey, list[IsaacLabRun]]) -> None:
    """묶음마다, 학습 라이브러리가 자동으로 바꾼 학습률과 정책의 표준편차가 어떻게 변했는지 출력한다."""
    print("[학습률과 표준편차] 학습률은 반복마다 시드들의 중앙값을 계산한 곡선에서 읽는다")
    print(
        "  묶음 | 학습률의 최댓값(반복)"
        f" | 마지막 {FINAL_ITERATION_COUNT}번의 평균 학습률 | 마지막 표준편차(시드들의 범위)"
    )
    for key in sorted(groups):
        group_runs = groups[key]
        learning_rate_curves = []
        final_standard_deviations = []
        iteration_numbers = []
        for run in group_runs:
            learning_rate_curves.append(get_learning_rates(run))
            final_standard_deviations.append(run.iterations[-1].mean_policy_standard_deviation)
        for iteration in group_runs[0].iterations:
            iteration_numbers.append(iteration.iteration_number)
        median_learning_rates = compute_median_curve(learning_rate_curves)
        max_index = find_max_index(median_learning_rates)
        final_mean = compute_recent_mean(median_learning_rates, len(median_learning_rates))
        print(
            f"  {make_group_name(key)} | {median_learning_rates[max_index]:.6f}({iteration_numbers[max_index]})"
            f" | {final_mean:.6f} | {format_median_and_range(final_standard_deviations, 3)}"
        )


def main() -> None:
    arguments = parse_arguments()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    runs = read_runs(arguments.runs_directory)
    print_and_save_table(runs, arguments.output_directory / TABLE_NAME)

    if len(select_speed_runs(runs)) > 0:
        print_speed_table(runs)
        speed_figure_path = arguments.output_directory / SPEED_FIGURE_NAME
        save_speed_figure(runs, speed_figure_path)
        print(f"[그림] 저장: {speed_figure_path}")
    else:
        print("[그림] 속도를 측정한 실행이 없어서 속도의 그림은 그리지 않습니다.")

    groups = group_finished_trainings(runs)
    print_groups(groups)
    print_learning_rates_and_standard_deviations(groups)
    print_long_trainings(groups)
    for key in sorted(groups):
        group_figure_path = arguments.output_directory / f"isaaclab_curves_{make_group_name(key)}.png"
        save_group_figure(key, groups[key], group_figure_path)
        print(f"[그림] 저장: {group_figure_path}")

    comparisons = (
        (select_environment_count_comparison(groups), "Newton, 환경 수만 다름", ENVIRONMENT_COUNT_FIGURE_NAME),
        (select_physics_comparison(groups), "환경 4096개, 물리 엔진만 다름", PHYSICS_FIGURE_NAME),
    )
    figure_titles = {
        ENVIRONMENT_COUNT_FIGURE_NAME: "Newton, 300 iterations, the number of environments differs",
        PHYSICS_FIGURE_NAME: "4,096 environments, 300 iterations, the physics engine differs",
    }
    for compared_groups, title, figure_name in comparisons:
        if len(compared_groups) < MIN_COMPARED_GROUP_COUNT:
            print(f"[비교] {title}: 비교할 묶음이 {len(compared_groups)}개뿐이어서 그리지 않습니다.")
            continue
        print_group_comparison(compared_groups, title)
        if figure_name == ENVIRONMENT_COUNT_FIGURE_NAME:
            print_success_rates_at_same_steps(compared_groups)
        figure_path = arguments.output_directory / figure_name
        save_comparison_figure(compared_groups, figure_titles[figure_name], figure_path)
        print(f"[그림] 저장: {figure_path}")


if __name__ == "__main__":
    main()
