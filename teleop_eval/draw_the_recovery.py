"""고장을 내고 잰 것, 블록을 여러 개 넣은 결과, publish()가 걸린 시간을 그림 세 장으로 그린다.

  times_after_a_fault.png   고장마다 명령이 멈춘 때, 팔이 멈춘 때, 감독이 알아챈 때, 다시 준비된 때
  blocks_and_attempts.png   블록을 몇 번 만에 넣었는가: 고장이 없을 때와 있을 때, 약한 정책일 때
  time_to_publish.png       노드가 들고 나는 동안 그림을 내는 데 걸린 시간: 미들웨어 둘

실행: PYTHONPATH=reinforcement_learning python teleop_eval/draw_the_recovery.py --faults <faults.csv>
          --task <고장을 내며 블록을 넣은 폴더> --task-of-the-weaker-policy <지연을 모르는 정책으로 넣은 폴더>
          --publishing-fast-dds <time_the_publishing.py의 표> --publishing-cyclone-dds <위와 같음>
          --folder <그림을 둘 폴더>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy
from draw_the_passing_of_pictures import (
    COLOR_OF_A_PROBLEM,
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
from faults_on_the_running_arm import LONGEST_TIME_TO_STOP_THE_ARM_MS, LONGEST_TIME_TO_STOP_THE_COMMAND_MS
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from outcomes_of_the_blocks import (
    NAME_OF_THE_TABLE_OF_THE_BLOCKS,
    NAME_OF_THE_TABLE_OF_THE_FAULTS,
    OutcomeOfABlock,
    blocks_with_a_fault,
    read_the_outcomes,
)

NAMES_OF_THE_FAULTS = {
    "policy_dies": "정책이 갑자기 죽음",
    "policy_freezes": "정책이 굳음",
    "top_camera_stops": "위쪽 카메라가 1초 끊김",
    "wrist_camera_stops": "손목 카메라가 1초 끊김",
    "motor_falls_silent": "모터 하나가 1초 조용함",
    "cable_is_pulled": "케이블이 2초 빠짐",
    "motor_gets_hot": "모터가 2초 뜨거움",
}
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
# 넣기까지 정책이 움직인 횟수가 많을수록 짙다. 못 넣은 것은 문제의 색이다.
COLORS_OF_THE_ATTEMPTS = {1: "#9fc5f0", 2: "#4a93dd", 3: "#1b5ba6"}
HEIGHT_OF_A_FAULT = 1.0
LONGEST_TIME_IN_THE_LEFT_PANEL_MS = 480.0
LONGEST_TIME_IN_THE_RIGHT_PANEL_S = 8.0
SECONDS_IN_A_MINUTE = 60.0
MILLISECONDS_OF_A_PICTURE = 1000 / 30


@dataclass(frozen=True)
class KindOfTime:
    """고장 뒤에 잰 시간 하나: 표의 열, 이름, 색, 줄에서 위아래로 비킨 거리."""

    column: str
    name: str
    color: str
    offset: float


KINDS_OF_TIMES = (
    KindOfTime("time_to_stop_the_command_ms", "명령이 멈춤", BLUE, -0.24),
    KindOfTime("time_to_stop_the_arm_ms", "팔이 멈춤", ORANGE, 0.0),
    KindOfTime("time_to_notice_ms", "감독이 알아챔", GREEN, 0.24),
)


def rows_in(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def draw_the_times_after_a_fault(faults: Path, picture: Path) -> None:
    figure, left = empty_chart("")
    write_the_title(figure, "고장이 난 뒤에 걸린 시간", 1.09)
    figure.set_size_inches(9.6, 5.4)
    left.set_position((0.17, 0.12, 0.47, 0.78))
    right = figure.add_axes((0.70, 0.12, 0.28, 0.78), sharey=left)
    rows = rows_in(faults)
    for place, fault in enumerate(NAMES_OF_THE_FAULTS):
        of_this_fault = [row for row in rows if row["fault"] == fault]
        for kind in KINDS_OF_TIMES:
            values_ms = [float(row[kind.column]) for row in of_this_fault]
            draw_the_dots(left, values_ms, place * HEIGHT_OF_A_FAULT + kind.offset, kind.color)
        recoveries_s = [float(row["time_to_be_ready_s"]) for row in of_this_fault if row["time_to_be_ready_s"] != ""]
        draw_the_dots(right, recoveries_s, place * HEIGHT_OF_A_FAULT, COLOR_OF_THE_SECONDARY_TEXT)
    for panel in (left, right):
        panel.grid(axis="y", visible=False)
        panel.grid(axis="x", color=COLOR_OF_THE_GRID, linewidth=0.8)
    left.set_yticks([place * HEIGHT_OF_A_FAULT for place in range(len(NAMES_OF_THE_FAULTS))])
    left.set_yticklabels(NAMES_OF_THE_FAULTS.values(), fontsize=SIZE_OF_THE_WORDS, color=COLOR_OF_THE_TEXT)
    left.invert_yaxis()
    left.set_xlim(-8.0, LONGEST_TIME_IN_THE_LEFT_PANEL_MS)
    right.set_xlim(0.0, LONGEST_TIME_IN_THE_RIGHT_PANEL_S)
    right.tick_params(labelleft=False, colors=COLOR_OF_THE_SECONDARY_TEXT, length=0, labelsize=SIZE_OF_THE_SMALL_WORDS)
    right.spines[["top", "right", "left"]].set_visible(False)
    right.set_title("다시 준비되기까지(초)", loc="left", fontsize=SIZE_OF_THE_WORDS, color=COLOR_OF_THE_TEXT)
    left.set_xlabel("ms", color=COLOR_OF_THE_SECONDARY_TEXT)
    right.set_xlabel("초", color=COLOR_OF_THE_SECONDARY_TEXT)
    limits = ((LONGEST_TIME_TO_STOP_THE_COMMAND_MS, BLUE, "명령"), (LONGEST_TIME_TO_STOP_THE_ARM_MS, ORANGE, "팔"))
    for limit_ms, color, name in limits:
        left.axvline(limit_ms, color=color, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        left.annotate(
            f"{name}의 기준\n{limit_ms:.0f}ms",
            (limit_ms, -0.62),
            fontsize=SIZE_OF_THE_SMALL_WORDS,
            color=COLOR_OF_THE_SECONDARY_TEXT,
            ha="center",
            va="bottom",
            annotation_clip=False,
        )
    handles = [left.scatter([], [], s=34, color=kind.color, label=kind.name) for kind in KINDS_OF_TIMES]
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.075),
        ncols=len(handles),
        frameon=False,
        fontsize=SIZE_OF_THE_WORDS,
    )
    times_of_each = len(rows) // len(NAMES_OF_THE_FAULTS)
    write_a_note(figure, f"점 하나가 고장 한 번이다(고장마다 {times_of_each}번). 시뮬레이션의 팔")
    save(figure, picture)


def write_the_title(figure: Figure, title: str, height: float) -> None:
    figure.text(0.01, height, title, fontsize=SIZE_OF_THE_WORDS + 1.5, color=COLOR_OF_THE_TEXT, va="center")


def draw_the_dots(panel: Axes, values: Sequence[float], height: float, color: str) -> None:
    panel.scatter(values, [height] * len(values), s=34, color=color, alpha=0.75, edgecolors="white", linewidths=0.6)


def draw_the_blocks(task: Path, task_of_the_weaker_policy: Path, picture: Path) -> None:
    outcomes = read_the_outcomes(task / NAME_OF_THE_TABLE_OF_THE_BLOCKS)
    broken_blocks = blocks_with_a_fault(task / NAME_OF_THE_TABLE_OF_THE_FAULTS)
    groups = {
        "고장이 없던 블록": [outcome for outcome in outcomes if outcome.block not in broken_blocks],
        "도중에 고장이 난 블록": [outcome for outcome in outcomes if outcome.block in broken_blocks],
        "지연을 모르는 정책": read_the_outcomes(task_of_the_weaker_policy / NAME_OF_THE_TABLE_OF_THE_BLOCKS),
    }
    figure, panel = empty_chart("블록을 몇 번 만에 상자에 넣었는가(블록의 비율, %)")
    figure.set_size_inches(9.6, 3.3)
    panel.grid(axis="y", visible=False)
    panel.grid(axis="x", color=COLOR_OF_THE_GRID, linewidth=0.8)
    for place, group in enumerate(groups.values()):
        draw_a_bar(panel, place, group)
    panel.set_yticks(range(len(groups)))
    names = [f"{name} ({len(group)}개)" for name, group in groups.items()]
    panel.set_yticklabels(names, fontsize=SIZE_OF_THE_WORDS, color=COLOR_OF_THE_TEXT)
    panel.invert_yaxis()
    panel.set_xlim(0.0, 100.0)
    write_a_note(figure, "세 번까지 다시 한다. 고장은 첫 시도의 도중에 냈다. 시뮬레이션의 팔")
    save(figure, picture)


def draw_a_bar(panel: Axes, place: int, outcomes: Sequence[OutcomeOfABlock]) -> None:
    left = 0.0
    parts = [(f"{attempts}번 만에", color, attempts) for attempts, color in COLORS_OF_THE_ATTEMPTS.items()]
    for name, color, attempts in parts:
        blocks = sum(outcome.is_in_the_box and outcome.attempts == attempts for outcome in outcomes)
        left = draw_a_part(panel, (left, place), share_of(blocks, outcomes), color, f"{name} {blocks}개")
    failures = sum(not outcome.is_in_the_box for outcome in outcomes)
    draw_a_part(panel, (left, place), share_of(failures, outcomes), COLOR_OF_A_PROBLEM, f"못 넣음 {failures}개")


def share_of(blocks: int, outcomes: Sequence[OutcomeOfABlock]) -> float:
    return 100.0 * blocks / len(outcomes)


def draw_a_part(panel: Axes, start: tuple[float, int], width: float, color: str, words: str) -> float:
    """막대의 한 토막. 끝난 자리를 돌려준다."""
    left, place = start
    if width == 0.0:
        return left
    panel.barh(place, width, left=left, height=0.56, color=color, edgecolor="white", linewidth=2.0)
    color_of_the_words = "white"
    if color == COLORS_OF_THE_ATTEMPTS[1]:
        color_of_the_words = COLOR_OF_THE_TEXT
    panel.text(
        left + width / 2, place, words, ha="center", va="center", fontsize=SIZE_OF_THE_WORDS, color=color_of_the_words
    )
    return left + width


def draw_the_time_to_publish(tables: dict[str, Path], picture: Path) -> None:
    figure, first = empty_chart("")
    write_the_title(figure, "노드가 죽고 새로 켜지는 동안, 그림 한 장을 내는 데 걸린 시간", 0.98)
    figure.set_size_inches(9.6, 5.2)
    first.set_position((0.09, 0.56, 0.88, 0.32))
    second = figure.add_axes((0.09, 0.12, 0.88, 0.32), sharex=first, sharey=first)
    for panel, (name, table) in zip((first, second), tables.items(), strict=True):
        draw_one_middleware(panel, name, numpy.array([float(row["publish_ms"]) for row in rows_in(table)]))
    first.tick_params(labelbottom=False)
    second.set_xlabel("잰 지 지난 시간(분)", color=COLOR_OF_THE_SECONDARY_TEXT, fontsize=SIZE_OF_THE_SMALL_WORDS)
    second.spines[["top", "right", "left"]].set_visible(False)
    second.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=SIZE_OF_THE_SMALL_WORDS, length=0)
    second.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    write_a_note(figure, "점 하나가 publish() 한 번이다. 빨강은 한 장면의 시간(33ms)보다 오래 선 것")
    save(figure, picture)


def draw_one_middleware(panel: Axes, name: str, milliseconds: NDArray[numpy.float64]) -> None:
    # 그림 셋을 1초에 30번 낸다.
    minutes = numpy.arange(len(milliseconds)) / (3 * 30 * SECONDS_IN_A_MINUTE)
    is_a_stall = milliseconds > MILLISECONDS_OF_A_PICTURE
    panel.set_yscale("log")
    panel.set_ylim(0.05, 3000.0)
    panel.set_yticks([0.1, 1, 10, 100, 1000], ["0.1ms", "1ms", "10ms", "0.1초", "1초"])
    panel.axhline(MILLISECONDS_OF_A_PICTURE, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.0, linestyle=(0, (4, 3)))
    panel.scatter(minutes[~is_a_stall], milliseconds[~is_a_stall], s=2, color=BLUE, alpha=0.35, linewidths=0)
    panel.scatter(minutes[is_a_stall], milliseconds[is_a_stall], s=60, color=COLOR_OF_A_PROBLEM, zorder=4)
    panel.minorticks_off()
    panel.margins(x=0.01)
    stalls = int(numpy.sum(is_a_stall))
    words = f"{name}: {len(milliseconds):,}번 가운데 오래 선 것 {stalls}번, 가장 긴 것 {max(milliseconds):.0f}ms"
    panel.text(0.0, 1.03, words, transform=panel.transAxes, fontsize=SIZE_OF_THE_WORDS, color=COLOR_OF_THE_TEXT)


def main() -> None:
    parser = argparse.ArgumentParser(description="고장 처리와 행동 트리에서 잰 것을 그린다")
    parser.add_argument("--faults", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--task-of-the-weaker-policy", type=Path, required=True)
    parser.add_argument("--publishing-fast-dds", type=Path, required=True)
    parser.add_argument("--publishing-cyclone-dds", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.folder.mkdir(parents=True, exist_ok=True)
    use_a_korean_font()
    draw_the_times_after_a_fault(arguments.faults, arguments.folder / "times_after_a_fault.png")
    draw_the_blocks(arguments.task, arguments.task_of_the_weaker_policy, arguments.folder / "blocks_and_attempts.png")
    tables = {
        "Fast DDS(ROS 2의 기본)": arguments.publishing_fast_dds,
        "CycloneDDS": arguments.publishing_cyclone_dds,
    }
    draw_the_time_to_publish(tables, arguments.folder / "time_to_publish.png")


if __name__ == "__main__":
    main()
