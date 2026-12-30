"""장면을 넘기는 세 방법을 잰 기록을 그림 세 장으로 그린다.

  time_to_pass_a_picture.png      장면의 크기에 따라 넘기는 시간이 어떻게 달라지는가(p50과 p99)
  camera_with_a_slow_reader.png   읽는 쪽이 느릴 때 카메라가 제때 장면을 내는가
  pictures_the_readers_saw.png    지키지 않고 읽은 그림과 빌려 읽은 그림

실행: PYTHONPATH=reinforcement_learning python teleop_eval/draw_the_passing_of_pictures.py
          --seen <본 장면의 폴더> --measured <잰 기록의 폴더> --folder <그림을 둘 폴더>
"""

from __future__ import annotations

import argparse
from operator import itemgetter
from pathlib import Path

import matplotlib
import numpy
from explained_video import REGULAR_FONTS, first_font_on_this_pc
from explanation_of_the_passed_pictures import NAMES_OF_THE_WAYS, strips_of, verdict_of_a_picture
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from measure_the_passing_of_pictures import MIDDLE_SIZE, SIZES, SLOW_RECEIVER, WAYS
from read_pictures_with_and_without_borrowing import BORROWING, WITHOUT_PROTECTION, PicturesSeen, pictures_seen_in
from summary_of_the_passing_of_pictures import (
    LONGEST_HANDOVER_MS,
    NANOSECONDS_IN_A_SECOND,
    PICTURES_PER_SECOND_OF_THE_CAMERA,
    SENDER,
    RunsOfTheMeasurement,
    Summary,
    latency_in,
    summary_of,
)

DOTS_PER_INCH = 160
SIZE_OF_A_CHART_IN_INCHES = (8.6, 4.8)
SIZE_OF_THE_SHEET_IN_INCHES = (7.2, 8.4)
COLORS_OF_THE_WAYS = {"borrowing": "#257de0", "copying": "#f47230", "socket": "#00b894"}
COLOR_OF_THE_TEXT = "#191919"
COLOR_OF_THE_SECONDARY_TEXT = "#666666"
COLOR_OF_THE_GRID = "#e6e6e6"
COLOR_OF_A_PROBLEM = "#c82828"
COLOR_OF_NORMAL = "#18874a"
SIZE_OF_THE_WORDS = 10.5
SIZE_OF_THE_SMALL_WORDS = 9.5
BYTES_IN_A_MEGABYTE = 1e6
BYTES_PER_PIXEL = 3
# 두 줄이 겹치지 않게 옆으로 조금씩 옮겨 그린다(MB).
SHIFT_OF_THE_WAYS_MB = {"borrowing": 0.0, "copying": -0.05, "socket": 0.05}
ROOM_FOR_THE_NAMES_MB = 2.3
PART_OF_THE_HEIGHT_FOR_A_NAME = 0.065
PICTURES_ON_THE_SHEET = (0, 3, 6)


def use_a_korean_font() -> None:
    font_file = first_font_on_this_pc(REGULAR_FONTS, size=10).path
    font_manager.fontManager.addfont(font_file)
    matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=font_file).get_name()


def empty_chart(title: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=SIZE_OF_A_CHART_IN_INCHES, dpi=DOTS_PER_INCH, facecolor="white")
    panel = figure.add_subplot()
    panel.set_title(title, loc="left", fontsize=SIZE_OF_THE_WORDS + 1.5, color=COLOR_OF_THE_TEXT, pad=12)
    panel.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.spines[["top", "right", "left"]].set_visible(False)
    panel.spines["bottom"].set_color(COLOR_OF_THE_SECONDARY_TEXT)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=SIZE_OF_THE_SMALL_WORDS, length=0)
    return figure, panel


def draw_the_time_to_pass(summary: Summary, picture: Path) -> None:
    figure, panel = empty_chart("장면 하나를 넘기는 시간: 다 쓴 때부터 다른 프로세스가 읽을 수 있을 때까지")
    megabytes = numpy.array([size.height * size.width * BYTES_PER_PIXEL for size in SIZES]) / BYTES_IN_A_MEGABYTE
    last_values_ms = {}
    for way in WAYS:
        latencies = [latency_in(summary, way, size) for size in SIZES]
        middle_ms = [latency.until_it_may_read_p50_ms for latency in latencies]
        late_ms = [latency.until_it_may_read_p99_ms for latency in latencies]
        places = megabytes + SHIFT_OF_THE_WAYS_MB[way]
        color = COLORS_OF_THE_WAYS[way]
        panel.plot(places, middle_ms, color=color, linewidth=2, marker="o", markersize=7, zorder=3)
        panel.vlines(places, middle_ms, late_ms, color=color, linewidth=1.4, zorder=2)
        panel.scatter(places, late_ms, marker="_", s=110, color=color, linewidths=1.8, zorder=3)
        last_values_ms[way] = middle_ms[-1]
    panel.axhline(LONGEST_HANDOVER_MS, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.0, linestyle=(0, (4, 3)))
    names = [f"{size.width}x{size.height}\n{value:.1f}MB" for size, value in zip(SIZES, megabytes, strict=True)]
    panel.set_xticks(megabytes, names)
    panel.set_xlim(megabytes[0] - 0.4, megabytes[-1] + ROOM_FOR_THE_NAMES_MB)
    panel.set_ylim(bottom=0.0)
    panel.set_ylabel("ms", color=COLOR_OF_THE_SECONDARY_TEXT, rotation=0, labelpad=14)
    write_the_names_at_the_ends(panel, megabytes[-1], last_values_ms)
    write_a_note(figure, "점은 가운데값(p50), 위의 짧은 줄은 100장 가운데 99장이 들어오는 시간(p99)")
    save(figure, picture)


def write_the_names_at_the_ends(panel: Axes, last_place: float, last_values_ms: dict[str, float]) -> None:
    """줄의 끝에 이름과 값을 적는다. 값이 비슷한 줄의 글이 겹치지 않게, 아래에서부터 간격을 두고 올려 놓는다."""
    smallest_distance = panel.get_ylim()[1] * PART_OF_THE_HEIGHT_FOR_A_NAME
    words = {f"기준 {LONGEST_HANDOVER_MS:.3f}ms(한 주기의 1%)": LONGEST_HANDOVER_MS}
    for way, value_ms in last_values_ms.items():
        words[f"{NAMES_OF_THE_WAYS[way]} {value_ms:.2f}ms"] = value_ms
    lowest_free_height = 0.0
    for name, value_ms in sorted(words.items(), key=itemgetter(1)):
        height = max(value_ms, lowest_free_height)
        panel.text(
            last_place + 0.25,
            height,
            name,
            va="center",
            fontsize=SIZE_OF_THE_WORDS,
            color=COLOR_OF_THE_TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
        lowest_free_height = height + smallest_distance


def write_a_note(figure: Figure, note: str) -> None:
    figure.text(0.125, -0.02, note, fontsize=SIZE_OF_THE_SMALL_WORDS, color=COLOR_OF_THE_SECONDARY_TEXT)


def draw_the_camera(measured: Path, picture: Path) -> None:
    runs = RunsOfTheMeasurement(measured)
    figure, panel = empty_chart("읽는 쪽이 한 장에 0.1초를 쓸 때, 카메라가 낸 장면의 수")
    for way in WAYS:
        condition = (SLOW_RECEIVER.name, way, MIDDLE_SIZE.height, SENDER)
        numbers = runs.values(*condition, "number")[: SLOW_RECEIVER.pictures_in_a_run]
        lateness_ns = runs.values(*condition, "lateness_of_the_camera_ns")[: SLOW_RECEIVER.pictures_in_a_run]
        seconds = (numbers - 1) / PICTURES_PER_SECOND_OF_THE_CAMERA + lateness_ns / NANOSECONDS_IN_A_SECOND
        # 링의 두 방법은 줄이 겹친다. 넓은 줄 위에 좁은 줄을 그려 둘 다 보이게 한다.
        width = 2.2
        if way == "borrowing":
            width = 6.0
        panel.plot(seconds, numbers, color=COLORS_OF_THE_WAYS[way], linewidth=width, label=NAMES_OF_THE_WAYS[way])
    panel.set_xlabel("시작한 뒤의 시간(초)", color=COLOR_OF_THE_SECONDARY_TEXT, fontsize=SIZE_OF_THE_SMALL_WORDS)
    panel.set_ylabel("장", color=COLOR_OF_THE_SECONDARY_TEXT, rotation=0, labelpad=14)
    panel.set_ylim(bottom=0)
    panel.set_xlim(left=0)
    panel.legend(frameon=False, fontsize=SIZE_OF_THE_WORDS, loc="lower right")
    save(figure, picture)


def draw_the_pictures(without_protection: PicturesSeen, borrowing: PicturesSeen, picture: Path) -> None:
    figure = Figure(figsize=SIZE_OF_THE_SHEET_IN_INCHES, dpi=DOTS_PER_INCH, facecolor="white")
    panels = figure.subplots(len(PICTURES_ON_THE_SHEET), 2)
    for row, index in enumerate(PICTURES_ON_THE_SHEET):
        draw_a_picture(panels[row][0], without_protection, index)
        draw_a_picture(panels[row][1], borrowing, index)
    panels[0][0].text(0, -90, "지키지 않고 읽은 그림", fontsize=SIZE_OF_THE_WORDS + 1.5, color=COLOR_OF_THE_TEXT)
    panels[0][1].text(0, -90, "빌려 읽은 그림", fontsize=SIZE_OF_THE_WORDS + 1.5, color=COLOR_OF_THE_TEXT)
    figure.subplots_adjust(wspace=0.05, hspace=0.18)
    save(figure, picture)


def draw_a_picture(panel: Axes, seen: PicturesSeen, index: int) -> None:
    numbers_of_the_rows = seen.numbers_of_the_rows[index]
    strips = strips_of(numbers_of_the_rows)
    color = COLOR_OF_NORMAL
    if len(strips) > 1:
        color = COLOR_OF_A_PROBLEM
    panel.imshow(seen.pictures[index])
    for strip in strips[1:]:
        panel.axhline(strip.first_row, color=color, linewidth=1.4)
    panel.set_title(
        verdict_of_a_picture(numbers_of_the_rows).words, loc="left", fontsize=SIZE_OF_THE_WORDS, color=color, pad=5
    )
    panel.axis("off")


def save(figure: Figure, picture: Path) -> None:
    figure.savefig(picture, bbox_inches="tight", facecolor="white")
    print(f"그림: {picture}")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="장면을 넘기는 세 방법을 잰 기록을 그린다.")
    parser.add_argument("--seen", type=Path, required=True, help="read_pictures_with_and_without_borrowing.py의 폴더")
    parser.add_argument("--measured", type=Path, required=True, help="measure_the_passing_of_pictures.py의 폴더")
    parser.add_argument("--folder", type=Path, required=True, help="그림을 둘 폴더. 없으면 만든다")
    return parser.parse_args()


def main() -> None:
    arguments = parsed_arguments()
    arguments.folder.mkdir(parents=True, exist_ok=True)
    use_a_korean_font()
    draw_the_time_to_pass(summary_of(arguments.measured), arguments.folder / "time_to_pass_a_picture.png")
    draw_the_camera(arguments.measured, arguments.folder / "camera_with_a_slow_reader.png")
    without_protection = pictures_seen_in(arguments.seen / f"{WITHOUT_PROTECTION}.npz")
    borrowing = pictures_seen_in(arguments.seen / f"{BORROWING}.npz")
    draw_the_pictures(without_protection, borrowing, arguments.folder / "pictures_the_readers_saw.png")


if __name__ == "__main__":
    main()
