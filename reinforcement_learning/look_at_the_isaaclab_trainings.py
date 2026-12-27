"""Isaac Lab으로 돌린 학습의 기록을 읽어 표와 그림으로 정리한다.

하는 일은 아홉이다.
  1. 실행마다 한 줄씩 찍는다: 환경 수, 반복 수, 시드, 걸린 시간, 초당 스텝 수, GPU 메모리와 사용률, 성공으로 끝난 몫.
  2. 같은 표를 csv로 저장한다.
  3. 환경 수에 따른 속도를 찍고 그림을 그린다(속도를 잰 실행들).
  4. 학습 곡선의 그림을 그린다: 물리 엔진, 환경 수, 반복 수가 같은 실행(시드만 다른 것)을 한 묶음으로 본다.
  5. 환경 수만 다른 묶음들을 한 그림에 나란히 놓는다(반복, 스텝, 시간의 세 가지 가로축으로).
  6. 물리 엔진만 다른 묶음들을 한 그림에 나란히 놓는다.
  7. 기본 반복 수보다 길게 돌린 학습에서, 반복 300번까지의 값과 그 뒤의 값을 찍는다.
  8. 환경 수만 다른 묶음들을 같은 스텝 수에서 견준다(스텝이 가장 적은 묶음이 끝난 스텝에서).
  9. 묶음마다 학습률이 어디까지 올라갔고 끝에 얼마였는지, 정책의 표준편차가 끝에 얼마였는지를 찍는다.

그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

사용:  python look_at_the_isaaclab_trainings.py --runs-folder <runs 폴더> --output-folder <폴더>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from isaaclab_runs import (
    KIND_OF_RUN_SPEED,
    KIND_OF_RUN_TRAINING,
    KINDS_OF_RUNS,
    PHYSICS_NEWTON,
    PHYSICS_PHYSX,
    RunOfIsaacLab,
    first_iteration_with_success,
    middle_of,
    read_the_runs,
    seconds_until_the_iteration,
    steady_steps_per_second,
    steps_until_the_iteration,
)
from matplotlib.axes import Axes

SHARE_THAT_COUNTS_AS_LEARNED = 0.99
# 같은 스텝 수에서 견줄 때 함께 찍는 선: 성공으로 끝난 몫의 가운데값이 처음 절반을 넘은 때.
SHARE_AT_THE_HALF = 0.5
NAME_OF_THE_TABLE = "isaaclab_runs.csv"
NAME_OF_THE_PICTURE_OF_THE_SPEED = "isaaclab_speed_by_environments.png"
NAME_OF_THE_PICTURE_OF_THE_ENVIRONMENTS = "isaaclab_environments_side_by_side.png"
NAME_OF_THE_PICTURE_OF_THE_PHYSICS = "isaaclab_physics_side_by_side.png"
# 나란히 놓는 묶음들의 반복 수와, 물리 엔진을 견줄 때의 환경 수(과제의 기본 설정).
ITERATIONS_OF_THE_GROUPS_SIDE_BY_SIDE = 300
ENVIRONMENTS_OF_THE_GROUPS_OF_PHYSICS = 4096
ITERATIONS_AT_THE_END_TO_LOOK_AT = 50
ITERATIONS_TO_LOOK_AT_IN_A_LONGER_TRAINING = (100, 200, 300, 500, 1000)
FEWEST_GROUPS_TO_PUT_SIDE_BY_SIDE = 2
DOTS_PER_INCH = 160
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#00b894"
YELLOW = "#f2a600"
COLORS_IN_ORDER = (BLUE, ORANGE, GREEN, YELLOW)
INK = "#191919"
GRAY_OF_THE_GRID = "#dddddd"
WIDTH_OF_A_THIN_LINE = 0.8
WIDTH_OF_A_THICK_LINE = 2.2
OPACITY_OF_A_THIN_LINE = 0.55
OPACITY_OF_A_BAND = 0.15
# 나란히 놓는 그림에서 범례를 두는 높이와, 칸들이 차지하는 높이(그림 전체가 1).
HEIGHT_OF_THE_LEGEND = 0.965
HEIGHT_BELOW_THE_LEGEND = 0.93
ROOM_BELOW_THE_LOWEST_POINT = 0.6
# 색만으로 가르지 않게 선의 모양도 묶음마다 다르게 한다.
STYLES_OF_LINES_IN_ORDER = ("-", "--", "-.", ":")
WORDS_OF_THE_PHYSICS = {PHYSICS_NEWTON: "Newton (MuJoCo Warp)", PHYSICS_PHYSX: "PhysX (ovphysx)"}

# 물리 엔진, 환경 수, 반복 수. 이 셋이 같고 시드만 다른 실행이 한 묶음이다.
KeyOfAGroup = tuple[str, int, int]


@dataclass
class GroupSideBySide:
    """나란히 놓을 묶음 하나: 그림에 적을 이름과 그 묶음의 실행들(시드만 다르다)."""

    label: str
    runs: list[RunOfIsaacLab]


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Lab 학습 기록의 표와 그림")
    parser.add_argument("--runs-folder", type=Path, required=True, help="실행마다의 폴더가 든 runs 폴더")
    parser.add_argument("--output-folder", type=Path, required=True, help="표와 그림을 저장할 폴더")
    return parser.parse_args()


def words_of_the_first_success(run: RunOfIsaacLab) -> tuple[str, str, str]:
    """성공의 몫이 처음 0.99 이상이 된 반복, 그때까지의 스텝 수, 그때까지의 시간. 못 미쳤으면 '-'."""
    number = first_iteration_with_success(run, SHARE_THAT_COUNTS_AS_LEARNED)
    if number is None:
        return "-", "-", "-"
    return str(number), f"{steps_until_the_iteration(run, number):,}", f"{seconds_until_the_iteration(run, number):.1f}"


def row_of_the_run(run: RunOfIsaacLab) -> list[str]:
    final_success = "-"
    final_length = "-"
    if len(run.iterations) > 0:
        final_success = f"{run.iterations[-1].share_ended_by_success:.4f}"
        final_length = f"{run.iterations[-1].mean_episode_length:.2f}"
    iteration, steps, seconds = words_of_the_first_success(run)
    return [
        run.name,
        run.physics,
        str(run.environments),
        str(run.iterations_asked),
        str(run.seed),
        str(run.exit_code),
        str(run.seconds),
        f"{steady_steps_per_second(run):.0f}",
        str(run.most_gpu_memory_mib),
        f"{run.middle_gpu_utilization_percent:.0f}",
        final_success,
        final_length,
        iteration,
        steps,
        seconds,
    ]


def place_of_the_run_in_the_table(run: RunOfIsaacLab) -> tuple[int, str, int, int, int]:
    """표에 놓는 순서: 확인, 속도, 학습의 순서로, 그 안에서는 물리 엔진, 환경 수, 반복 수, 시드의 순서로."""
    return (KINDS_OF_RUNS.index(run.kind), run.physics, run.environments, run.iterations_asked, run.seed)


def print_and_save_the_table(runs: list[RunOfIsaacLab], file_of_the_table: Path) -> None:
    header = [
        "run",
        "physics",
        "environments",
        "iterations",
        "seed",
        "exit_code",
        "seconds",
        "steps_per_second",
        "most_gpu_memory_mib",
        "middle_gpu_utilization_percent",
        "final_share_ended_by_success",
        "final_mean_episode_length",
        "first_iteration_with_success_0.99",
        "steps_until_it",
        "seconds_until_it",
    ]
    rows = []
    for run in sorted(runs, key=place_of_the_run_in_the_table):
        rows.append(row_of_the_run(run))
    with file_of_the_table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[표] 실행 {len(runs)}개")
    print(f"  '처음'은 성공의 몫이 처음 {SHARE_THAT_COUNTS_AS_LEARNED} 이상이 된 반복이다.")
    print("  '스텝'과 '초'는 그 반복까지의 스텝 수와 걸린 시간이다.")
    print("  'GPU %'는 GPU 메모리가 가장 컸던 때(학습이 도는 동안)에 2초마다 적힌 사용률의 가운데값이다.")
    print(
        "  실행 | 환경 | 반복 | 시드 | 걸린 시간 | 초당 스텝 | GPU MiB | GPU %"
        " | 끝의 성공 몫 | 끝의 길이 | 처음 | 스텝 | 초"
    )
    for row in rows:
        print(
            f"  {row[0]} | {row[2]} | {row[3]} | {row[4]} | {row[6]}초 | {int(row[7]):,} | {row[8]} | {row[9]}"
            f" | {row[10]} | {row[11]} | {row[12]} | {row[13]} | {row[14]}"
        )
    print(f"[표] 저장: {file_of_the_table}")


def dress_the_panel(panel: Axes, title: str, label_of_x: str, label_of_y: str) -> None:
    panel.set_title(title, fontsize=11, color=INK, loc="left")
    panel.set_xlabel(label_of_x, fontsize=9, color=INK)
    panel.set_ylabel(label_of_y, fontsize=9, color=INK)
    panel.grid(visible=True, color=GRAY_OF_THE_GRID, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8, colors=INK)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def runs_that_measured_the_speed(runs: list[RunOfIsaacLab]) -> list[RunOfIsaacLab]:
    """속도를 잰 실행 가운데 반복이 둘 이상 찍힌 것(첫 반복은 속도에서 빼기 때문이다)."""
    measured = []
    for run in runs:
        if run.kind == KIND_OF_RUN_SPEED and len(run.iterations) > 1:
            measured.append(run)
    return measured


def middle_seconds_of_collection_and_learning(run: RunOfIsaacLab) -> tuple[float, float]:
    """첫 반복을 뺀 반복들에서, 모으는 시간의 가운데값과 고치는 시간의 가운데값."""
    collections = []
    learnings = []
    for iteration in run.iterations[1:]:
        collections.append(iteration.seconds_of_collection)
        learnings.append(iteration.seconds_of_learning)
    return middle_of(collections), middle_of(learnings)


def print_the_speed(runs: list[RunOfIsaacLab]) -> None:
    """속도를 잰 실행을 환경 수가 적은 것부터 한 줄씩. 끝의 두 칸은 환경이 가장 적은 실행에 견준 배수다."""
    measured = sorted(runs_that_measured_the_speed(runs), key=place_of_the_run_in_the_table)
    print(f"[속도] 속도를 잰 실행 {len(measured)}개 (첫 반복을 뺀 값. 시간은 반복 하나의 가운데값)")
    print("  환경 | 초당 스텝 | 모으는 초 | 고치는 초 | GPU MiB | 환경의 배수 | 초당 스텝의 배수")
    for run in measured:
        seconds_of_collection, seconds_of_learning = middle_seconds_of_collection_and_learning(run)
        times_the_environments = run.environments / measured[0].environments
        times_the_speed = steady_steps_per_second(run) / steady_steps_per_second(measured[0])
        print(
            f"  {run.environments:,} | {steady_steps_per_second(run):,.0f} | {seconds_of_collection:.3f}"
            f" | {seconds_of_learning:.3f} | {run.most_gpu_memory_mib} | {times_the_environments:.0f}"
            f" | {times_the_speed:.1f}"
        )


def save_the_picture_of_the_speed(runs: list[RunOfIsaacLab], file_of_the_picture: Path) -> None:
    """환경 수에 따른 초당 스텝 수와, 반복 하나에서 모으는 시간과 고치는 시간."""
    environments = []
    speeds = []
    seconds_of_collection = []
    seconds_of_learning = []
    for run in runs_that_measured_the_speed(runs):
        environments.append(run.environments)
        speeds.append(steady_steps_per_second(run))
        collection, learning = middle_seconds_of_collection_and_learning(run)
        seconds_of_collection.append(collection)
        seconds_of_learning.append(learning)
    # 환경 수가 적은 것부터 놓는다(묶은 줄은 첫 값인 환경 수의 순서로 놓인다).
    rows = sorted(zip(environments, speeds, seconds_of_collection, seconds_of_learning, strict=True))
    environments = [row[0] for row in rows]
    speeds = [row[1] for row in rows]
    seconds_of_collection = [row[2] for row in rows]
    seconds_of_learning = [row[3] for row in rows]

    figure, (left, right) = pyplot.subplots(1, 2, figsize=(10.0, 4.0), dpi=DOTS_PER_INCH)
    left.plot(environments, speeds, color=BLUE, linewidth=WIDTH_OF_A_THICK_LINE, marker="o", markersize=7)
    for number_of_environments, speed in zip(environments, speeds, strict=True):
        left.annotate(
            f"{speed:,.0f}", (number_of_environments, speed), textcoords="offset points", xytext=(6, -12), fontsize=8
        )
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    # 가장 아래 점의 숫자가 가로축과 겹치지 않게 아래를 비운다.
    left.set_ylim(bottom=min(speeds) * ROOM_BELOW_THE_LOWEST_POINT)
    left.set_xticks(environments)
    left.set_xticklabels([f"{value:,}" for value in environments])
    dress_the_panel(left, "Environment steps per second", "parallel environments", "steps per second")

    right.plot(
        environments, seconds_of_collection, color=BLUE, linewidth=WIDTH_OF_A_THICK_LINE, marker="o", markersize=7
    )
    right.plot(
        environments, seconds_of_learning, color=ORANGE, linewidth=WIDTH_OF_A_THICK_LINE, marker="s", markersize=7
    )
    right.annotate(
        "collecting 24 steps of every environment",
        (environments[0], seconds_of_collection[0]),
        textcoords="offset points",
        xytext=(4, 8),
        fontsize=8,
        color=INK,
    )
    right.annotate(
        "updating the networks",
        (environments[0], seconds_of_learning[0]),
        textcoords="offset points",
        xytext=(4, 8),
        fontsize=8,
        color=INK,
    )
    right.set_xscale("log", base=2)
    right.set_xticks(environments)
    right.set_xticklabels([f"{value:,}" for value in environments])
    right.set_ylim(bottom=0.0)
    dress_the_panel(right, "Seconds of one iteration", "parallel environments", "seconds")
    figure.tight_layout()
    figure.savefig(file_of_the_picture)
    pyplot.close(figure)


def groups_of_the_trainings(runs: list[RunOfIsaacLab]) -> dict[KeyOfAGroup, list[RunOfIsaacLab]]:
    """끝까지 간 학습을 묶는다. 묶음 안은 시드의 순서다."""
    groups: dict[KeyOfAGroup, list[RunOfIsaacLab]] = {}
    for run in runs:
        finished = run.exit_code == 0 and len(run.iterations) == run.iterations_asked
        if run.kind == KIND_OF_RUN_TRAINING and finished:
            groups.setdefault((run.physics, run.environments, run.iterations_asked), []).append(run)
    for group in groups.values():
        group.sort(key=seed_of_the_run)
    return groups


def seed_of_the_run(run: RunOfIsaacLab) -> int:
    return run.seed


def shares_of_success(run: RunOfIsaacLab) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.share_ended_by_success)
    return values


def lengths_of_the_episodes(run: RunOfIsaacLab) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.mean_episode_length)
    return values


def learning_rates(run: RunOfIsaacLab) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.learning_rate)
    return values


def stds_of_the_policy(run: RunOfIsaacLab) -> list[float]:
    values = []
    for iteration in run.iterations:
        values.append(iteration.mean_policy_std)
    return values


def middle_of_the_runs(curves: list[list[float]]) -> list[float]:
    """반복마다, 시드들의 값의 가운데값."""
    middles = []
    for values_of_one_iteration in zip(*curves, strict=True):
        middles.append(middle_of(list(values_of_one_iteration)))
    return middles


def name_of_the_group(key: KeyOfAGroup) -> str:
    physics, environments, iterations = key
    return f"{physics}_{environments}_envs_{iterations}_iterations"


def draw_the_seeds_and_their_middle(panel: Axes, numbers: list[int], curves: list[list[float]], color: str) -> None:
    """가는 선이 시드 하나, 굵은 선이 시드들의 가운데값이다."""
    for curve in curves:
        panel.plot(numbers, curve, color=color, linewidth=WIDTH_OF_A_THIN_LINE, alpha=OPACITY_OF_A_THIN_LINE)
    panel.plot(numbers, middle_of_the_runs(curves), color=color, linewidth=WIDTH_OF_A_THICK_LINE)


def save_the_picture_of_a_group(key: KeyOfAGroup, group: list[RunOfIsaacLab], file_of_the_picture: Path) -> None:
    """한 묶음의 학습 곡선 넷: 성공으로 끝난 몫, 에피소드의 길이, 학습률, 정책의 표준편차."""
    physics, environments, iterations = key
    numbers = list(range(1, iterations + 1))
    curves_of_success = []
    curves_of_length = []
    curves_of_learning_rate = []
    curves_of_std = []
    for run in group:
        curves_of_success.append(shares_of_success(run))
        curves_of_length.append(lengths_of_the_episodes(run))
        curves_of_learning_rate.append(learning_rates(run))
        curves_of_std.append(stds_of_the_policy(run))

    figure, panels = pyplot.subplots(2, 2, figsize=(10.0, 7.0), dpi=DOTS_PER_INCH)
    upper_left = panels[0][0]
    upper_right = panels[0][1]
    lower_left = panels[1][0]
    lower_right = panels[1][1]

    draw_the_seeds_and_their_middle(upper_left, numbers, curves_of_success, BLUE)
    upper_left.axhline(SHARE_THAT_COUNTS_AS_LEARNED, color=INK, linewidth=0.8, linestyle="--")
    upper_left.annotate(
        f"{SHARE_THAT_COUNTS_AS_LEARNED}",
        (iterations, SHARE_THAT_COUNTS_AS_LEARNED),
        textcoords="offset points",
        xytext=(-22, -11),
        fontsize=8,
        color=INK,
    )
    upper_left.set_ylim(0.0, 1.03)
    dress_the_panel(upper_left, "Share ended by success", "iteration", "share (1.0 = every environment)")

    draw_the_seeds_and_their_middle(upper_right, numbers, curves_of_length, ORANGE)
    upper_right.set_yscale("log")
    dress_the_panel(upper_right, "Mean length of an episode", "iteration", "steps (30 steps = 1 second)")

    draw_the_seeds_and_their_middle(lower_left, numbers, curves_of_learning_rate, GREEN)
    lower_left.set_yscale("log")
    dress_the_panel(lower_left, "Learning rate (the library adapts it)", "iteration", "learning rate")

    draw_the_seeds_and_their_middle(lower_right, numbers, curves_of_std, YELLOW)
    lower_right.set_ylim(bottom=0.0)
    dress_the_panel(
        lower_right, "Mean standard deviation of the policy", "iteration", "standard deviation of the action"
    )

    words_of_the_seeds = f"{len(group)} seeds: thin lines are seeds, the thick line is the median"
    if len(group) == 1:
        words_of_the_seeds = "1 seed"
    figure.suptitle(
        f"{WORDS_OF_THE_PHYSICS[physics]}, {environments:,} environments, {words_of_the_seeds}",
        fontsize=9,
        color=INK,
    )
    figure.tight_layout()
    figure.savefig(file_of_the_picture)
    pyplot.close(figure)


def seconds_at_the_iterations(run: RunOfIsaacLab) -> list[float]:
    """반복마다, 첫 반복부터 그 반복이 끝날 때까지 걸린 시간."""
    seconds = []
    seconds_so_far = 0.0
    for iteration in run.iterations:
        seconds_so_far += iteration.seconds_of_the_iteration
        seconds.append(seconds_so_far)
    return seconds


def steps_at_the_iterations(run: RunOfIsaacLab) -> list[float]:
    """반복마다, 그 반복이 끝날 때까지 모은 스텝 수(환경 전체)."""
    steps = []
    for iteration in run.iterations:
        steps.append(float(steps_until_the_iteration(run, iteration.number)))
    return steps


def lowest_of_the_runs(curves: list[list[float]]) -> list[float]:
    lowest = []
    for values_of_one_iteration in zip(*curves, strict=True):
        lowest.append(min(values_of_one_iteration))
    return lowest


def highest_of_the_runs(curves: list[list[float]]) -> list[float]:
    highest = []
    for values_of_one_iteration in zip(*curves, strict=True):
        highest.append(max(values_of_one_iteration))
    return highest


def groups_that_differ_in_environments(groups: dict[KeyOfAGroup, list[RunOfIsaacLab]]) -> list[GroupSideBySide]:
    """Newton으로 같은 수만큼 반복한 묶음들을 환경 수가 적은 것부터."""
    side_by_side = []
    for key in sorted(groups):
        physics, environments, iterations = key
        if physics == PHYSICS_NEWTON and iterations == ITERATIONS_OF_THE_GROUPS_SIDE_BY_SIDE:
            side_by_side.append(GroupSideBySide(label=f"{environments:,} environments", runs=groups[key]))
    return side_by_side


def groups_that_differ_in_physics(groups: dict[KeyOfAGroup, list[RunOfIsaacLab]]) -> list[GroupSideBySide]:
    """환경 수와 반복 수가 과제의 기본 설정인 묶음들을 Newton, PhysX의 순서로."""
    side_by_side = []
    for physics in (PHYSICS_NEWTON, PHYSICS_PHYSX):
        key = (physics, ENVIRONMENTS_OF_THE_GROUPS_OF_PHYSICS, ITERATIONS_OF_THE_GROUPS_SIDE_BY_SIDE)
        if key in groups:
            side_by_side.append(GroupSideBySide(label=WORDS_OF_THE_PHYSICS[physics], runs=groups[key]))
    return side_by_side


def draw_the_groups_on_a_panel(
    panel: Axes, side_by_side: list[GroupSideBySide], places: list[list[float]], curves: list[list[list[float]]]
) -> None:
    """묶음마다 시드들의 가운데값을 굵은 선으로, 가장 작은 값과 가장 큰 값 사이를 옅은 띠로 그린다."""
    for number, group in enumerate(side_by_side):
        color = COLORS_IN_ORDER[number]
        panel.fill_between(
            places[number],
            lowest_of_the_runs(curves[number]),
            highest_of_the_runs(curves[number]),
            color=color,
            alpha=OPACITY_OF_A_BAND,
            linewidth=0.0,
        )
        panel.plot(
            places[number],
            middle_of_the_runs(curves[number]),
            color=color,
            linewidth=WIDTH_OF_A_THICK_LINE,
            linestyle=STYLES_OF_LINES_IN_ORDER[number],
            label=group.label,
        )


def save_the_picture_side_by_side(side_by_side: list[GroupSideBySide], title: str, file_of_the_picture: Path) -> None:
    """묶음들을 한 그림에. 윗줄은 성공으로 끝난 몫, 아랫줄은 에피소드의 길이. 가로축은 반복, 스텝, 시간."""
    iterations = []
    steps = []
    seconds = []
    curves_of_success = []
    curves_of_length = []
    for group in side_by_side:
        iterations.append([float(number) for number in range(1, len(group.runs[0].iterations) + 1)])
        steps.append(steps_at_the_iterations(group.runs[0]))
        seconds_of_the_seeds = []
        success_of_the_seeds = []
        length_of_the_seeds = []
        for run in group.runs:
            seconds_of_the_seeds.append(seconds_at_the_iterations(run))
            success_of_the_seeds.append(shares_of_success(run))
            length_of_the_seeds.append(lengths_of_the_episodes(run))
        seconds.append(middle_of_the_runs(seconds_of_the_seeds))
        curves_of_success.append(success_of_the_seeds)
        curves_of_length.append(length_of_the_seeds)

    figure, panels = pyplot.subplots(2, 3, figsize=(13.0, 7.0), dpi=DOTS_PER_INCH)
    places_and_labels = (
        (iterations, "iteration"),
        (steps, "environment steps (all environments together)"),
        (seconds, "seconds of training"),
    )
    for column, (places, label_of_x) in enumerate(places_and_labels):
        upper = panels[0][column]
        lower = panels[1][column]
        draw_the_groups_on_a_panel(upper, side_by_side, places, curves_of_success)
        upper.axhline(SHARE_THAT_COUNTS_AS_LEARNED, color=INK, linewidth=0.8, linestyle="--")
        upper.set_ylim(0.0, 1.03)
        dress_the_panel(upper, "Share ended by success", label_of_x, "share (1.0 = every environment)")
        draw_the_groups_on_a_panel(lower, side_by_side, places, curves_of_length)
        lower.set_yscale("log")
        dress_the_panel(lower, "Mean length of an episode", label_of_x, "steps (30 steps = 1 second)")
    for row in (0, 1):
        panels[row][1].set_xscale("log")
    figure.suptitle(
        f"{title}: the line is the median of the seeds, the band runs from the lowest seed to the highest",
        fontsize=9,
        color=INK,
    )
    # 범례는 곡선을 가리지 않게 그림의 위쪽, 제목 아래에 한 줄로 둔다.
    lines_of_the_legend, labels_of_the_legend = panels[0][0].get_legend_handles_labels()
    figure.legend(
        lines_of_the_legend,
        labels_of_the_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, HEIGHT_OF_THE_LEGEND),
        ncol=len(labels_of_the_legend),
        fontsize=9,
        frameon=False,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, HEIGHT_BELOW_THE_LEGEND))
    figure.savefig(file_of_the_picture)
    pyplot.close(figure)


def words_of_the_middle_and_the_range(values: list[float], digits: int) -> str:
    """'가운데값(가장 작은 값~가장 큰 값)'. 값이 없으면 '-'."""
    if len(values) == 0:
        return "-"
    return f"{middle_of(values):,.{digits}f}({min(values):,.{digits}f}~{max(values):,.{digits}f})"


def print_the_groups_side_by_side(side_by_side: list[GroupSideBySide], title: str) -> None:
    print(f"[나란히] {title} (값은 시드들의 가운데값(가장 작은 값~가장 큰 값))")
    print(f"  '반복', '스텝', '초'는 성공의 몫이 처음 {SHARE_THAT_COUNTS_AS_LEARNED} 이상이 된 때의 값이다.")
    print("  거기에 이르지 못한 시드는 그 세 칸에서 뺀다.")
    print("  '모으는 초'와 '고치는 초'는 반복 하나에서 경험을 모으는 시간과 신경망을 고치는 시간이다.")
    print(
        "  묶음 | 시드 | 초당 스텝 | GPU MiB | GPU % | 반복 하나의 초 | 모으는 초 | 고치는 초"
        " | 이른 시드 | 반복 | 스텝 | 초 | 끝의 길이"
    )
    for group in side_by_side:
        speeds = []
        memories = []
        utilizations = []
        seconds_of_an_iteration = []
        seconds_of_collection = []
        seconds_of_learning = []
        iterations_of_the_first = []
        steps_of_the_first = []
        seconds_of_the_first = []
        final_lengths = []
        for run in group.runs:
            speeds.append(steady_steps_per_second(run))
            memories.append(float(run.most_gpu_memory_mib))
            utilizations.append(run.middle_gpu_utilization_percent)
            collection, learning = middle_seconds_of_collection_and_learning(run)
            seconds_of_collection.append(collection)
            seconds_of_learning.append(learning)
            times = []
            for iteration in run.iterations[1:]:
                times.append(iteration.seconds_of_the_iteration)
            seconds_of_an_iteration.append(middle_of(times))
            final_lengths.append(run.iterations[-1].mean_episode_length)
            number = first_iteration_with_success(run, SHARE_THAT_COUNTS_AS_LEARNED)
            if number is not None:
                iterations_of_the_first.append(float(number))
                steps_of_the_first.append(float(steps_until_the_iteration(run, number)))
                seconds_of_the_first.append(seconds_until_the_iteration(run, number))
        print(
            f"  {group.label} | {len(group.runs)} | {words_of_the_middle_and_the_range(speeds, 0)}"
            f" | {words_of_the_middle_and_the_range(memories, 0)}"
            f" | {words_of_the_middle_and_the_range(utilizations, 0)}"
            f" | {words_of_the_middle_and_the_range(seconds_of_an_iteration, 3)}"
            f" | {words_of_the_middle_and_the_range(seconds_of_collection, 3)}"
            f" | {words_of_the_middle_and_the_range(seconds_of_learning, 3)}"
            f" | {len(iterations_of_the_first)} | {words_of_the_middle_and_the_range(iterations_of_the_first, 0)}"
            f" | {words_of_the_middle_and_the_range(steps_of_the_first, 0)}"
            f" | {words_of_the_middle_and_the_range(seconds_of_the_first, 1)}"
            f" | {words_of_the_middle_and_the_range(final_lengths, 2)}"
        )


def place_nearest_to_the_steps(steps_of_the_iterations: list[float], steps: float) -> int:
    """스텝 수가 주어진 값에 가장 가까운 반복의 자리(0부터)."""
    nearest = 0
    for place, steps_of_one_iteration in enumerate(steps_of_the_iterations):
        if abs(steps_of_one_iteration - steps) < abs(steps_of_the_iterations[nearest] - steps):
            nearest = place
    return nearest


def first_place_at_or_above(values: list[float], line: float) -> int | None:
    """값이 처음으로 그 선 이상이 된 자리(0부터). 끝까지 못 미쳤으면 None."""
    for place, value in enumerate(values):
        if value >= line:
            return place
    return None


def place_of_the_highest(values: list[float]) -> int:
    """가장 큰 값의 자리(0부터). 같은 값이 여럿이면 처음 것."""
    highest = 0
    for place, value in enumerate(values):
        if value > values[highest]:
            highest = place
    return highest


def middle_shares_of_the_group(group: GroupSideBySide) -> list[float]:
    """반복마다, 그 묶음의 시드들의 성공으로 끝난 몫의 가운데값."""
    curves = []
    for run in group.runs:
        curves.append(shares_of_success(run))
    return middle_of_the_runs(curves)


def print_the_shares_at_the_same_steps(side_by_side: list[GroupSideBySide]) -> None:
    """환경 수가 다른 묶음들을 같은 스텝 수에서 견준다. 스텝이 가장 적은 묶음이 끝난 스텝을 기준으로 삼는다.

    반복 수가 같으면 환경이 적은 묶음은 스텝도 적게 쓴다. 그 묶음이 덜 배운 것이 스텝이 적어서인지를 보려면
    다른 묶음들이 같은 스텝을 썼을 때 어디까지 갔는지를 봐야 한다.
    """
    fewest_steps = steps_at_the_iterations(side_by_side[0].runs[0])[-1]
    for group in side_by_side:
        fewest_steps = min(fewest_steps, steps_at_the_iterations(group.runs[0])[-1])
    print(
        f"[같은 스텝에서] 스텝이 가장 적은 묶음이 끝난 {fewest_steps:,.0f}스텝에서 견준다 (성공 몫은 시드들의 가운데값)"
    )
    print(f"  '절반'은 성공 몫의 가운데값이 처음 {SHARE_AT_THE_HALF} 이상이 된 때다. 못 미쳤으면 '-'.")
    print("  묶음 | 견준 반복 | 그때의 스텝 | 그때의 성공 몫 | 가장 높았던 성공 몫(반복) | 절반의 반복 | 절반의 스텝")
    for group in side_by_side:
        steps = steps_at_the_iterations(group.runs[0])
        shares = middle_shares_of_the_group(group)
        numbers = []
        for iteration in group.runs[0].iterations:
            numbers.append(iteration.number)
        place = place_nearest_to_the_steps(steps, fewest_steps)
        highest = place_of_the_highest(shares)
        half = first_place_at_or_above(shares, SHARE_AT_THE_HALF)
        iteration_of_the_half = "-"
        steps_of_the_half = "-"
        if half is not None:
            iteration_of_the_half = str(numbers[half])
            steps_of_the_half = f"{steps[half]:,.0f}"
        print(
            f"  {group.label} | {numbers[place]} | {steps[place]:,.0f} | {shares[place]:.4f}"
            f" | {shares[highest]:.4f}({numbers[highest]}) | {iteration_of_the_half} | {steps_of_the_half}"
        )


def mean_of_the_last_iterations_until(values: list[float], number_of_iterations: int) -> float:
    """그 반복까지의 값 가운데 끝의 50개의 평균. 반복 하나의 값은 흔들려서 여러 개를 평균해 견준다."""
    until = values[:number_of_iterations]
    last = until[-ITERATIONS_AT_THE_END_TO_LOOK_AT:]
    return sum(last) / len(last)


def print_the_longer_trainings(groups: dict[KeyOfAGroup, list[RunOfIsaacLab]]) -> None:
    """기본 반복 수보다 길게 돌린 학습에서, 반복 300번까지와 그 뒤의 값을 견준다."""
    for key in sorted(groups):
        iterations = key[2]
        if iterations <= ITERATIONS_OF_THE_GROUPS_SIDE_BY_SIDE:
            continue
        print(f"[더 긴 학습] {name_of_the_group(key)} (그 반복까지의 끝 {ITERATIONS_AT_THE_END_TO_LOOK_AT}번의 평균)")
        print("  시드 | 반복 | 에피소드의 길이 | 성공으로 끝난 몫 | 정책의 표준편차 | 학습률")
        for run in groups[key]:
            for number_of_iterations in ITERATIONS_TO_LOOK_AT_IN_A_LONGER_TRAINING:
                if number_of_iterations > iterations:
                    continue
                print(
                    f"  {run.seed} | {number_of_iterations}"
                    f" | {mean_of_the_last_iterations_until(lengths_of_the_episodes(run), number_of_iterations):.2f}"
                    f" | {mean_of_the_last_iterations_until(shares_of_success(run), number_of_iterations):.4f}"
                    f" | {mean_of_the_last_iterations_until(stds_of_the_policy(run), number_of_iterations):.3f}"
                    f" | {mean_of_the_last_iterations_until(learning_rates(run), number_of_iterations):.6f}"
                )


def print_the_groups(groups: dict[KeyOfAGroup, list[RunOfIsaacLab]]) -> None:
    print(f"[묶음] 시드만 다른 학습의 묶음 {len(groups)}개 (값은 시드들의 가운데값과 범위)")
    for key in sorted(groups):
        group = groups[key]
        iterations_of_first_success = []
        seconds_of_first_success = []
        final_lengths = []
        final_shares = []
        lowest_shares_at_the_end = []
        for run in group:
            final_shares.append(run.iterations[-1].share_ended_by_success)
            final_lengths.append(run.iterations[-1].mean_episode_length)
            lowest_shares_at_the_end.append(min(shares_of_success(run)[-ITERATIONS_AT_THE_END_TO_LOOK_AT:]))
            number = first_iteration_with_success(run, SHARE_THAT_COUNTS_AS_LEARNED)
            if number is not None:
                iterations_of_first_success.append(float(number))
                seconds_of_first_success.append(seconds_until_the_iteration(run, number))
        words = f"  {name_of_the_group(key)}: 시드 {len(group)}개"
        words += f" | 끝의 성공 몫 {middle_of(final_shares):.4f}({min(final_shares):.4f}~{max(final_shares):.4f})"
        words += (
            f" | 끝의 에피소드 길이 {middle_of(final_lengths):.2f}({min(final_lengths):.2f}~{max(final_lengths):.2f})"
        )
        if len(iterations_of_first_success) > 0:
            words += (
                f" | 처음 {SHARE_THAT_COUNTS_AS_LEARNED}에 이른 시드 {len(iterations_of_first_success)}개"
                f": 반복 {middle_of(iterations_of_first_success):.0f}"
                f"({min(iterations_of_first_success):.0f}~{max(iterations_of_first_success):.0f})"
                f", {middle_of(seconds_of_first_success):.1f}초"
                f"({min(seconds_of_first_success):.1f}~{max(seconds_of_first_success):.1f})"
            )
        else:
            words += f" | {SHARE_THAT_COUNTS_AS_LEARNED}에 이른 시드 없음"
        words += (
            f" | 끝의 {ITERATIONS_AT_THE_END_TO_LOOK_AT}번에서 가장 낮은 성공 몫 {min(lowest_shares_at_the_end):.4f}"
        )
        print(words)


def print_the_learning_rates_and_the_stds(groups: dict[KeyOfAGroup, list[RunOfIsaacLab]]) -> None:
    """묶음마다, 학습 라이브러리가 스스로 바꾼 학습률과 정책의 표준편차가 어디까지 갔는지를 찍는다."""
    print("[학습률과 표준편차] 학습률은 반복마다 시드들의 가운데값을 낸 곡선에서 읽는다")
    print(
        "  묶음 | 가장 높았던 학습률(반복)"
        f" | 끝의 {ITERATIONS_AT_THE_END_TO_LOOK_AT}번의 평균 학습률 | 끝의 표준편차(시드들의 범위)"
    )
    for key in sorted(groups):
        group = groups[key]
        curves_of_the_learning_rate = []
        final_stds = []
        numbers = []
        for run in group:
            curves_of_the_learning_rate.append(learning_rates(run))
            final_stds.append(run.iterations[-1].mean_policy_std)
        for iteration in group[0].iterations:
            numbers.append(iteration.number)
        middle_learning_rates = middle_of_the_runs(curves_of_the_learning_rate)
        highest = place_of_the_highest(middle_learning_rates)
        mean_at_the_end = mean_of_the_last_iterations_until(middle_learning_rates, len(middle_learning_rates))
        print(
            f"  {name_of_the_group(key)} | {middle_learning_rates[highest]:.6f}({numbers[highest]})"
            f" | {mean_at_the_end:.6f} | {words_of_the_middle_and_the_range(final_stds, 3)}"
        )


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    runs = read_the_runs(arguments.runs_folder)
    print_and_save_the_table(runs, arguments.output_folder / NAME_OF_THE_TABLE)

    if len(runs_that_measured_the_speed(runs)) > 0:
        print_the_speed(runs)
        file_of_the_speed = arguments.output_folder / NAME_OF_THE_PICTURE_OF_THE_SPEED
        save_the_picture_of_the_speed(runs, file_of_the_speed)
        print(f"[그림] 저장: {file_of_the_speed}")
    else:
        print("[그림] 속도를 잰 실행이 없어 속도의 그림은 그리지 않습니다.")

    groups = groups_of_the_trainings(runs)
    print_the_groups(groups)
    print_the_learning_rates_and_the_stds(groups)
    print_the_longer_trainings(groups)
    for key in sorted(groups):
        file_of_the_group = arguments.output_folder / f"isaaclab_curves_{name_of_the_group(key)}.png"
        save_the_picture_of_a_group(key, groups[key], file_of_the_group)
        print(f"[그림] 저장: {file_of_the_group}")

    comparisons = (
        (groups_that_differ_in_environments(groups), "Newton, 환경 수만 다름", NAME_OF_THE_PICTURE_OF_THE_ENVIRONMENTS),
        (groups_that_differ_in_physics(groups), "환경 4096개, 물리 엔진만 다름", NAME_OF_THE_PICTURE_OF_THE_PHYSICS),
    )
    titles_of_the_pictures = {
        NAME_OF_THE_PICTURE_OF_THE_ENVIRONMENTS: "Newton, 300 iterations, the number of environments differs",
        NAME_OF_THE_PICTURE_OF_THE_PHYSICS: "4,096 environments, 300 iterations, the physics engine differs",
    }
    for side_by_side, title, name_of_the_picture in comparisons:
        if len(side_by_side) < FEWEST_GROUPS_TO_PUT_SIDE_BY_SIDE:
            print(f"[나란히] {title}: 견줄 묶음이 {len(side_by_side)}개라 그리지 않습니다.")
            continue
        print_the_groups_side_by_side(side_by_side, title)
        if name_of_the_picture == NAME_OF_THE_PICTURE_OF_THE_ENVIRONMENTS:
            print_the_shares_at_the_same_steps(side_by_side)
        file_of_the_picture = arguments.output_folder / name_of_the_picture
        save_the_picture_side_by_side(side_by_side, titles_of_the_pictures[name_of_the_picture], file_of_the_picture)
        print(f"[그림] 저장: {file_of_the_picture}")


if __name__ == "__main__":
    main()
