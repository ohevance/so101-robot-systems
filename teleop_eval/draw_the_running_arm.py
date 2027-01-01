"""ROS 2로 돌린 팔에서 잰 것을 그림 두 장으로 그린다.

  success_by_delay.png   지연이 길어지면 성공률과 걸리는 시간이 어떻게 되는가. 앞을 내다보면 얼마나 막는가
  block_pushed.png       같은 시도에서 블록이 집히기 전에 얼마나 밀려났는가

실행: PYTHONPATH=reinforcement_learning python teleop_eval/draw_the_running_arm.py --delays <delay_summary.csv의 폴더>
          --before <지연을 모르는 정책으로 돌린 폴더> --after <앞을 내다보는 정책으로 돌린 폴더>
          --trial 16 --folder <그림을 둘 폴더>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy
from draw_the_passing_of_pictures import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    SIZE_OF_THE_SMALL_WORDS,
    SIZE_OF_THE_WORDS,
    empty_chart,
    save,
    use_a_korean_font,
    write_a_note,
)
from matplotlib.axes import Axes
from measure_the_delay_the_policy_bears import LOOKS_AHEAD, SEES_THE_MOMENT
from motion_of_a_trial import load_the_motion, places_of_the_block, pushed_distances_cm
from so101_table_environment import build_the_model_of_the_environment
from trials_on_the_running_arm import LEAST_SHARE_OF_SUCCESSES

COLORS_OF_THE_POLICIES = {SEES_THE_MOMENT: "#f47230", LOOKS_AHEAD: "#257de0"}
NAMES_OF_THE_POLICIES = {SEES_THE_MOMENT: "찍힌 순간의 팔을 봄", LOOKS_AHEAD: "앞을 내다봄"}
PERCENT_IN_ONE = 100.0
ROOM_FOR_THE_NAMES_MS = 26.0
ROOM_FOR_THE_NAMES_SECONDS = 0.9
SECONDS_TO_SHOW = 4.0
# 왼쪽, 아래, 너비, 높이(그림의 크기를 1로 본 것).
PLACE_OF_THE_UPPER_PANEL = (0.07, 0.62, 0.9, 0.62)
PLACE_OF_THE_LOWER_PANEL = (0.07, 0.12, 0.9, 0.34)


@dataclass(frozen=True)
class RunOnTheArm:
    """ROS 2로 돌린 한 번의 시험(시도 여러 개)."""

    policy: str
    share_of_successes: float
    median_delay_ms: float


def rows_in(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def run_in(folder: Path, policy: str) -> RunOnTheArm:
    trials = rows_in(folder / "trials.csv")
    successes = sum(trial["is_success"] == "True" for trial in trials)
    delays_ms = [float(row["picture_to_motor_ms"]) for row in rows_in(folder / "pictures_to_motors.csv")]
    return RunOnTheArm(policy, successes / len(trials), float(numpy.median(delays_ms)))


def draw_the_success_by_delay(delays: Path, runs: Sequence[RunOnTheArm], picture: Path) -> None:
    """위 칸은 성공률, 아래 칸은 성공한 시도에 걸린 시간이다. 가로(지연)는 함께 쓴다."""
    figure, share_panel = empty_chart("블록을 상자에 넣은 비율(%)")
    share_panel.set_position(PLACE_OF_THE_UPPER_PANEL)
    time_panel = figure.add_axes(PLACE_OF_THE_LOWER_PANEL, sharex=share_panel)
    time_panel.set_title(
        "성공한 시도에 걸린 시간(초)", loc="left", fontsize=SIZE_OF_THE_WORDS + 1.5, color=COLOR_OF_THE_TEXT, pad=12
    )
    time_panel.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    time_panel.set_axisbelow(True)
    time_panel.spines[["top", "right", "left"]].set_visible(False)
    time_panel.spines["bottom"].set_color(COLOR_OF_THE_SECONDARY_TEXT)
    time_panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=SIZE_OF_THE_SMALL_WORDS, length=0)
    rows = rows_in(delays / "delay_summary.csv")
    every_delay_ms = sorted({float(row["delay_ms"]) for row in rows})
    longest_delay_ms = every_delay_ms[-1]
    longest_seconds = max(float(row["mean_seconds_of_the_successes"]) for row in rows)
    for policy, color in COLORS_OF_THE_POLICIES.items():
        rows_of_the_policy = [row for row in rows if row["way"] == policy]
        delays_ms = [float(row["delay_ms"]) for row in rows_of_the_policy]
        percents = [float(row["share_of_successes"]) * PERCENT_IN_ONE for row in rows_of_the_policy]
        seconds = [float(row["mean_seconds_of_the_successes"]) for row in rows_of_the_policy]
        for panel, values in ((share_panel, percents), (time_panel, seconds)):
            panel.plot(delays_ms, values, color=color, linewidth=2, marker="o", markersize=7, zorder=3)
            write_a_name(panel, (longest_delay_ms + 1.5, values[-1]), NAMES_OF_THE_POLICIES[policy])
    for run in runs:
        share_panel.scatter(
            [run.median_delay_ms],
            [run.share_of_successes * PERCENT_IN_ONE],
            marker="D",
            s=90,
            color=COLORS_OF_THE_POLICIES[run.policy],
            edgecolors="white",
            linewidths=1.6,
            zorder=4,
        )
    least_percent = LEAST_SHARE_OF_SUCCESSES * PERCENT_IN_ONE
    share_panel.axhline(least_percent, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.0, linestyle=(0, (4, 3)))
    write_a_name(share_panel, (-1.5, least_percent - 6.0), f"기준 {least_percent:.0f}%")
    share_panel.set_xlim(-2.0, longest_delay_ms + ROOM_FOR_THE_NAMES_MS)
    share_panel.set_ylim(0.0, 105.0)
    share_panel.set_xticks(every_delay_ms)
    time_panel.set_ylim(0.0, longest_seconds * 1.15)
    time_panel.set_xlabel(
        "그림이 찍힌 때부터 목표가 나갈 때까지의 지연(ms)",
        color=COLOR_OF_THE_SECONDARY_TEXT,
        fontsize=SIZE_OF_THE_SMALL_WORDS,
    )
    write_a_note(figure, "동그라미: 지연만 넣은 과제 환경. 마름모: ROS 2로 실제 시간에 돌린 팔")
    save(figure, picture)


def write_a_name(panel: Axes, place: tuple[float, float], name: str) -> None:
    panel.text(
        *place,
        name,
        va="center",
        fontsize=SIZE_OF_THE_WORDS,
        color=COLOR_OF_THE_TEXT,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        zorder=5,
    )


def draw_the_pushed_block(files_of_the_motions: dict[str, Path], picture: Path) -> None:
    figure, panel = empty_chart("같은 자리의 블록이 집히기 전에 밀려난 거리")
    model = build_the_model_of_the_environment()
    for policy, file in files_of_the_motions.items():
        motion = load_the_motion(file)
        distances_cm = pushed_distances_cm(places_of_the_block(model, motion))
        is_shown = (motion.seconds <= SECONDS_TO_SHOW) & numpy.isfinite(distances_cm)
        seconds = motion.seconds[is_shown]
        color = COLORS_OF_THE_POLICIES[policy]
        panel.plot(seconds, distances_cm[is_shown], color=color, linewidth=2.2, zorder=3)
        ending = "끝내 집지 못함"
        if motion.second_of_the_success() is not None:
            ending = "여기서 들어 올림"
            panel.scatter(seconds[-1:], distances_cm[is_shown][-1:], s=60, color=color, zorder=4)
        place_of_the_name = (seconds[-1] + 0.08, distances_cm[is_shown][-1])
        write_a_name(panel, place_of_the_name, f"{NAMES_OF_THE_POLICIES[policy]}: {ending}")
    panel.set_xlim(0.0, SECONDS_TO_SHOW + ROOM_FOR_THE_NAMES_SECONDS)
    panel.set_ylim(bottom=0.0)
    panel.set_xlabel("정책이 깨어난 뒤의 시간(초)", color=COLOR_OF_THE_SECONDARY_TEXT, fontsize=SIZE_OF_THE_SMALL_WORDS)
    panel.set_ylabel("cm", color=COLOR_OF_THE_SECONDARY_TEXT, rotation=0, labelpad=14)
    write_a_note(figure, "ROS 2로 돌린 팔의 기록(MCAP). 블록은 한 변이 3cm다")
    save(figure, picture)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2로 돌린 팔에서 잰 것을 그린다")
    parser.add_argument("--delays", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--trial", type=int, required=True, help="두 폴더에 motion_<번호>.npz로 있는 시도")
    parser.add_argument("--folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.folder.mkdir(parents=True, exist_ok=True)
    use_a_korean_font()
    runs = [run_in(arguments.before, SEES_THE_MOMENT), run_in(arguments.after, LOOKS_AHEAD)]
    draw_the_success_by_delay(arguments.delays, runs, arguments.folder / "success_by_delay.png")
    name_of_the_motion = f"motion_{arguments.trial}.npz"
    motions = {
        SEES_THE_MOMENT: arguments.before / name_of_the_motion,
        LOOKS_AHEAD: arguments.after / name_of_the_motion,
    }
    draw_the_pushed_block(motions, arguments.folder / "block_pushed.png")


if __name__ == "__main__":
    main()
