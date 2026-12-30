"""배운 방법마다, 세 팔에서의 성공 비율을 막대로 그린다. 막대는 평균이고 점은 정책 하나하나다."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy

NAMES_OF_THE_ARMS = ("arm of the robot file", "arm from the real records", "a different arm in every trial")
WIDTH_OF_A_GROUP = 0.8
SHARE_OF_THE_WIDTH_THAT_IS_FILLED = 0.92
ROOM_ABOVE_THE_HIGHEST_POINT = 2.5
HIGHEST_VALUE_SHOWN = 112.0
COLOR_OF_THE_POINTS = "#191919"
NAME_THAT_IS_NOT_SHOWN = "_nolegend_"


@dataclass(frozen=True)
class GroupOfBars:
    """배운 방법 하나: 이름, 색, 팔마다의 백분율(정책 하나에 값 하나)."""

    name: str
    color: str
    percents_of_the_arms: Sequence[Sequence[float]]


def draw_the_bars(groups: Sequence[GroupOfBars], words_of_the_axis: str, criterion: float, path: Path) -> None:
    """팔마다 방법들의 막대를 나란히 세우고, 기준을 점선으로 긋는다."""
    figure, panel = pyplot.subplots(figsize=(10.0, 4.8))
    width = WIDTH_OF_A_GROUP / len(groups)
    for index, group in enumerate(groups):
        name = group.name
        for place, percents in enumerate(group.percents_of_the_arms):
            if not percents:
                continue
            middle = place + (index - (len(groups) - 1) / 2) * width
            mean = float(numpy.mean(percents))
            panel.bar(middle, mean, width * SHARE_OF_THE_WIDTH_THAT_IS_FILLED, color=group.color, label=name)
            panel.scatter([middle] * len(percents), percents, s=16, color=COLOR_OF_THE_POINTS, zorder=3)
            # 숫자는 막대가 아니라 가장 높은 점의 위에 적는다. 그래야 점에 가리지 않는다.
            height = max(percents) + ROOM_ABOVE_THE_HIGHEST_POINT
            panel.text(middle, height, f"{mean:.0f}", ha="center", fontsize=9)
            name = NAME_THAT_IS_NOT_SHOWN
    panel.axhline(criterion, color=COLOR_OF_THE_POINTS, linewidth=1.0, linestyle="--")
    panel.set_xticks(range(len(NAMES_OF_THE_ARMS)), NAMES_OF_THE_ARMS)
    panel.set_ylim(0.0, HIGHEST_VALUE_SHOWN)
    panel.set_ylabel(words_of_the_axis)
    panel.grid(axis="y", color="#dddddd", linewidth=0.6)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
    figure.legend(frameon=False, loc="upper center", ncol=len(groups), fontsize=9)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    figure.savefig(path, dpi=140)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")
