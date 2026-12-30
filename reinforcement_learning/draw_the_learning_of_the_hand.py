"""손이 정육면체 돌리기를 배우는 과정과, 배운 뒤의 결과를 한 장에 그린다.

- 왼쪽: 학습한 스텝에 따른, 25초에 돌린 바퀴 수. 가는 선은 시드 하나, 굵은 선은 시드의 가운데값이다.
- 가운데: 그때 떨어뜨린 비율. 왼쪽과 가운데는 배우는 도중에 가끔 잡음 없이 128번 돌려 본 것이다. 마찰과 무게와
  모터의 값이 저마다 다른 손들이다.
- 오른쪽: 배운 뒤 여러 번씩 돌린 결과. 점은 가운데값, 선은 10%에서 90%까지다. 점선은 재기 전에 정한 기준(2바퀴)이다.
파랑은 정육면체를 보지 않고 배운 것, 주황은 카메라로 본 만큼 받고 배운 것이다.

실행: python draw_the_learning_of_the_hand.py --results <결과 폴더> --picture <그림 파일>
"""

import argparse
import csv
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    DOTS_PER_INCH,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from train_a_hand_with_ppo import NAME_OF_THE_LOG
from try_the_hand_policies import (
    CONDITION_AS_IT_IS,
    LEAST_TURNS,
    NAME_OF_THE_TABLE,
)

BLUE = "#2a78d6"
ORANGE = "#eb6834"
MILLION = 1_000_000
PERCENT = 100.0
# 정책 폴더의 이름은 <방법>_seed_<번호>다. 방법마다 그림에 적을 말과 색.
WAYS = {
    "by_feel": ("does not see the cube", BLUE),
    "by_sight": ("sees the cube", ORANGE),
}


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def dress(panel: Axes, title: str, words_below: str) -> None:
    panel.set_title(title, fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    panel.set_xlabel(words_below, fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
    for name, line in panel.spines.items():
        line.set_visible(name in ("left", "bottom"))
        line.set_color(COLOR_OF_THE_GRID)
    panel.grid(color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)


def way_of(name_of_the_policy: str) -> str:
    return name_of_the_policy.rsplit("_seed_", 1)[0]


def curve_of(log: list[dict[str, str]], column: str) -> numpy.ndarray:
    return numpy.array([float(row[column]) for row in log])


def draw_the_learning(panel: Axes, results: Path, column: str, times: float) -> None:
    for way, (_, color) in WAYS.items():
        logs = [rows_of(folder / NAME_OF_THE_LOG) for folder in sorted((results / "policies").glob(f"{way}_seed_*"))]
        if not logs:
            continue
        curves = numpy.array([curve_of(log, column) for log in logs]) * times
        steps = [int(row["steps"]) / MILLION for row in logs[0]]
        for curve in curves:
            panel.plot(steps, curve, color=color, linewidth=0.9, alpha=0.4)
        panel.plot(steps, numpy.median(curves, axis=0), color=color, linewidth=2.2)


def draw_the_results(panel: Axes, results: Path) -> None:
    rows = [row for row in rows_of(results / NAME_OF_THE_TABLE) if row["condition"] == CONDITION_AS_IT_IS]
    names = []
    for place, row in enumerate(rows):
        color = COLOR_OF_THE_SECONDARY_TEXT
        name = row["policy"]
        if way_of(name) in WAYS:
            color = WAYS[way_of(name)][1]
            name = "seed " + name.rsplit("_seed_", 1)[1]
        lowest, middle, highest = (
            float(row[column])
            for column in ("tenth_percentile_of_the_turns", "median_turns", "ninetieth_percentile_of_the_turns")
        )
        panel.plot([lowest, highest], [place, place], color=color, linewidth=2.0, solid_capstyle="round")
        panel.plot([middle], [place], color=color, marker="o", markersize=7)
        dropped = float(row["share_of_drops"]) * PERCENT
        words = f"drops {dropped:.0f}%"
        panel.annotate(
            words, (highest, place), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
            color=COLOR_OF_THE_TEXT,
        )  # fmt: skip
        names.append(name)
    panel.axvline(LEAST_TURNS, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
    panel.set_yticks(range(len(names)), names, fontsize=9, color=COLOR_OF_THE_TEXT)
    panel.invert_yaxis()
    panel.margins(x=0.18)
    dress(panel, f"After learning, {int(rows[0]['trials']):,} trials each", "turns of the cube in 25 s")


def main() -> None:
    parser = argparse.ArgumentParser(description="손이 배우는 과정과 배운 뒤의 결과를 그린다.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--picture", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=(12.6, 4.4), layout="constrained")
    left, middle, right = figure.subplots(1, 3)
    draw_the_learning(left, arguments.results, "median_turns_without_noise", 1.0)
    dress(left, "Turns of the cube in 25 s, 128 trials", "steps (million)")
    draw_the_learning(middle, arguments.results, "share_of_drops_without_noise", PERCENT)
    dress(middle, "Drops (%), 128 trials", "steps (million)")
    draw_the_results(right, arguments.results)
    signs = [Line2D([], [], color=color, linewidth=2.2, label=words) for words, color in WAYS.values()]
    figure.legend(handles=signs, loc="outside lower center", ncols=len(signs), fontsize=9, frameon=False)
    figure.savefig(arguments.picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.picture}")


if __name__ == "__main__":
    main()
