"""학습한 방법마다, 세 팔에서의 성공률을 막대그래프로 그린다. 막대는 평균이고 점은 정책 하나하나의 값이다."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy

ARM_NAMES = ("robot model arm", "arm matched to records", "different arm every episode")
GROUP_WIDTH = 0.8
BAR_FILL_RATIO = 0.92
LABEL_GAP_PERCENT = 2.5
MAX_AXIS_PERCENT = 112.0
POINT_COLOR = "#191919"
HIDDEN_LEGEND_NAME = "_nolegend_"


@dataclass(frozen=True)
class BarGroup:
    """학습한 방법 하나: 이름, 색, 팔마다의 성공률(%). 정책 하나에 값이 하나씩 있다."""

    name: str
    color: str
    arm_percents: Sequence[Sequence[float]]


def draw_bars(groups: Sequence[BarGroup], axis_label: str, criterion: float, path: Path) -> None:
    """팔마다 방법들의 막대를 나란히 그리고, 합격 기준을 점선으로 긋는다."""
    figure, panel = pyplot.subplots(figsize=(10.0, 4.8))
    width = GROUP_WIDTH / len(groups)
    for index, group in enumerate(groups):
        name = group.name
        for position, percentages in enumerate(group.arm_percents):
            if not percentages:
                continue
            group_center = position + (index - (len(groups) - 1) / 2) * width
            mean = float(numpy.mean(percentages))
            panel.bar(group_center, mean, width * BAR_FILL_RATIO, color=group.color, label=name)
            panel.scatter([group_center] * len(percentages), percentages, s=16, color=POINT_COLOR, zorder=3)
            # 숫자는 막대가 아니라 가장 높은 점의 위에 적는다. 그래야 숫자가 점에 가리지 않는다.
            height = max(percentages) + LABEL_GAP_PERCENT
            panel.text(group_center, height, f"{mean:.0f}", ha="center", fontsize=9)
            name = HIDDEN_LEGEND_NAME
    panel.axhline(criterion, color=POINT_COLOR, linewidth=1.0, linestyle="--")
    panel.set_xticks(range(len(ARM_NAMES)), ARM_NAMES)
    panel.set_ylim(0.0, MAX_AXIS_PERCENT)
    panel.set_ylabel(axis_label)
    panel.grid(axis="y", color="#dddddd", linewidth=0.6)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
    figure.legend(frameon=False, loc="upper center", ncol=len(groups), fontsize=9)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    figure.savefig(path, dpi=140)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")
