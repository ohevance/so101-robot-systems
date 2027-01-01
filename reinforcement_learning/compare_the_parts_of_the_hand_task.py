"""손의 과제에서 하나만 바꾸고 배운 정책들을, 그대로 배운 정책들과 견준다. 무엇이 얼마나 도왔는지 보는 일이다.

바꾼 것 넷(train_a_hand_with_ppo.py의 옵션):
  - no_curriculum: 처음부터 마찰과 무게와 모터의 값을 전체 범위에서 바꾼다.
  - no_beat: 1초에 한 바퀴 도는 박자를 정책에게 주지 않는다.
  - no_penalty: 떨어뜨려도 벌이 없다. 거기서 끝나기만 한다.
  - read_speed: 실제로 돌아간 각도 대신, 공개된 과제처럼 스텝의 끝에 읽은 도는 빠르기를 보상으로 센다.

폴더의 짜임은 두 쪽이 같다. 그대로 배운 정책의 방법은 by_feel(정육면체를 보지 않음)이다.
  <결과 폴더>/<손>/hand_policies.csv
  <결과 폴더>/<손>/policies/<방법>_seed_<번호>/training_log.csv

바퀴 수는 어느 보상으로 배웠든 실제로 돌아간 것이다. '기준에 닿은 스텝'은 배우는 도중에 잡음 없이 128번 돌려 본 결과가
처음으로 기준(가운데값 2바퀴 이상, 떨어뜨림 10% 이하)을 지킨 때다. 시드마다 재어 가운데값을 적는다. 끝까지 닿지 못한
시드가 절반이 넘으면 비워 둔다.

실행: python compare_the_parts_of_the_hand_task.py --as-it-is <결과 폴더> --changed <결과 폴더> --output <폴더>
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import COLOR_OF_THE_SECONDARY_TEXT, COLOR_OF_THE_TEXT, DOTS_PER_INCH
from draw_the_learning_of_the_hand import BLUE, MILLION, ORANGE, PERCENT, curve_of, dress, rows_of, way_of
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from train_a_hand_with_ppo import NAME_OF_THE_LOG
from try_the_hand_policies import (
    CONDITION_AS_IT_IS,
    CONDITION_FINER_PHYSICS,
    CONDITION_RANDOMIZED,
    LARGEST_SHARE_OF_DROPS,
    LEAST_TURNS,
    NAME_OF_THE_TABLE,
)

HANDS = {"leap": "LEAP", "allex": "ALLEX"}
AS_IT_IS = "by_feel"
CHANGES = {
    "no_curriculum": "No curriculum",
    "no_beat": "No beat",
    "no_penalty": "No penalty for a drop",
    "read_speed": "Reward from the speed it reads",
}
NAME_OF_THE_COMPARISON = "parts_of_the_hand_task.csv"
NAME_OF_THE_PICTURE = "parts_of_the_hand_task.png"


@dataclass(frozen=True)
class RowOfTheComparison:
    """한 손에서 한 가지로 배운 시드들의 가운데값. 떨어뜨린 비율은 가장 나쁜 시드의 것이다."""

    hand: str
    way: str
    seeds: int
    seeds_that_pass: int
    turns: float
    turns_with_finer_physics: float
    turns_with_other_values: float
    worst_share_of_drops: float
    million_steps_until_the_criteria: float | None
    # 위의 숫자는 남긴 정책의 것이다. 학습은 떨어뜨린 비율이 기준 안인 정책 가운데 가장 많이 돌린 것을 남기므로,
    # 끝까지 기준을 지키지 못한 방법에서는 남긴 정책이 초반의 것이다. 끝까지 배운 정책의 숫자를 따로 적는다.
    turns_at_the_end: float
    worst_share_of_drops_at_the_end: float


@dataclass(frozen=True)
class ResultsOfAWay:
    """한 가지로 배운 정책들: 배우는 동안의 기록과, 배운 뒤에 잰 표의 줄들."""

    logs: list[list[dict[str, str]]]
    rows: list[dict[str, str]]

    def turns_in(self, condition: str) -> float:
        return float(numpy.median([float(row["median_turns"]) for row in self.rows if row["condition"] == condition]))

    def worst_share_of_drops(self) -> float:
        return max(float(row["share_of_drops"]) for row in self.rows)

    def turns_at_the_end(self) -> float:
        """끝까지 배운 정책들이 돌린 바퀴의 가운데값. 배우는 동안 잡음 없이 잰 마지막 값이다."""
        return float(numpy.median([float(log[-1]["median_turns_without_noise"]) for log in self.logs]))

    def worst_share_of_drops_at_the_end(self) -> float:
        return max(float(log[-1]["share_of_drops_without_noise"]) for log in self.logs)

    def number_that_pass(self) -> int:
        names = {row["policy"] for row in self.rows}
        return sum(self.passes(name) for name in names)

    def passes(self, name: str) -> bool:
        judged = [
            row["passes"] == str(True)
            for row in self.rows
            if row["policy"] == name and row["condition"] in (CONDITION_AS_IT_IS, CONDITION_FINER_PHYSICS)
        ]
        return all(judged)

    def million_steps_until_the_criteria(self) -> float | None:
        """시드마다 처음으로 기준을 지킨 때의 가운데값. 절반이 넘게 닿지 못했으면 없다."""
        moments = sorted(first_moment_within_the_criteria(log) for log in self.logs)
        middle = moments[len(moments) // 2]
        if numpy.isinf(middle):
            return None
        return round(middle, 1)


def first_moment_within_the_criteria(log: list[dict[str, str]]) -> float:
    """처음으로 기준을 지킨 때(백만 스텝). 끝까지 지키지 못했으면 무한대다."""
    for row in log:
        turns_enough = float(row["median_turns_without_noise"]) >= LEAST_TURNS
        drops_little = float(row["share_of_drops_without_noise"]) <= LARGEST_SHARE_OF_DROPS
        if turns_enough and drops_little:
            return int(row["steps"]) / MILLION
    return float("inf")


def results_of(folder_of_the_hand: Path, way: str) -> ResultsOfAWay | None:
    """그 방법으로 배운 정책이 하나도 없으면 None이다."""
    folders = sorted((folder_of_the_hand / "policies").glob(f"{way}_seed_*"))
    if not folders:
        return None
    rows = [row for row in rows_of(folder_of_the_hand / NAME_OF_THE_TABLE) if way_of(row["policy"]) == way]
    return ResultsOfAWay([rows_of(folder / NAME_OF_THE_LOG) for folder in folders], rows)


def row_of(hand: str, way: str, results: ResultsOfAWay) -> RowOfTheComparison:
    return RowOfTheComparison(
        hand=hand,
        way=way,
        seeds=len(results.logs),
        seeds_that_pass=results.number_that_pass(),
        turns=round(results.turns_in(CONDITION_AS_IT_IS), 2),
        turns_with_finer_physics=round(results.turns_in(CONDITION_FINER_PHYSICS), 2),
        turns_with_other_values=round(results.turns_in(CONDITION_RANDOMIZED), 2),
        worst_share_of_drops=results.worst_share_of_drops(),
        million_steps_until_the_criteria=results.million_steps_until_the_criteria(),
        turns_at_the_end=round(results.turns_at_the_end(), 2),
        worst_share_of_drops_at_the_end=results.worst_share_of_drops_at_the_end(),
    )


def say_the_row(row: RowOfTheComparison) -> None:
    moment = "닿지 못함"
    if row.million_steps_until_the_criteria is not None:
        moment = f"{row.million_steps_until_the_criteria:.1f}M 스텝"
    print(
        f"  {HANDS[row.hand]:5s} {row.way:13s} 통과 {row.seeds_that_pass}/{row.seeds} | 25초에 {row.turns:5.2f}바퀴, "
        f"물리를 두 배 촘촘하게 {row.turns_with_finer_physics:5.2f}, 값을 바꿔 {row.turns_with_other_values:5.2f} | "
        f"가장 많이 떨어뜨린 비율 {row.worst_share_of_drops * PERCENT:.1f}% | 기준에 닿은 때 {moment} | "
        f"끝까지 배운 정책은 {row.turns_at_the_end:5.2f}바퀴, "
        f"떨어뜨린 비율 {row.worst_share_of_drops_at_the_end * PERCENT:.1f}%"
    )


def save_the_comparison(rows: list[RowOfTheComparison], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        names = [field.name for field in fields(RowOfTheComparison)]
        writer = csv.DictWriter(file, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def draw_the_curves(panel: Axes, results: ResultsOfAWay, color: str) -> None:
    """가는 선은 시드 하나, 굵은 선은 시드의 가운데값이다. 일찍 멈춘 시드가 있으면 모두 배운 데까지만 그린다."""
    shortest = min(len(log) for log in results.logs)
    curves = numpy.array([curve_of(log[:shortest], "median_turns_without_noise") for log in results.logs])
    steps = [int(row["steps"]) / MILLION for row in results.logs[0][:shortest]]
    for curve in curves:
        panel.plot(steps, curve, color=color, linewidth=0.9, alpha=0.4)
    panel.plot(steps, numpy.median(curves, axis=0), color=color, linewidth=2.2)


def draw_the_picture(everything: dict[tuple[str, str], ResultsOfAWay], path: Path) -> None:
    """손마다 한 줄, 바꾼 것마다 한 칸. 칸마다 그대로 배운 것(파랑)과 바꾼 것(주황)을 겹친다."""
    hands = [hand for hand in HANDS if (hand, AS_IT_IS) in everything]
    ways_that_were_tried = {way for _, way in everything}
    changes = [change for change in CHANGES if change in ways_that_were_tried]
    figure = Figure(figsize=(3.2 * len(changes), 2.9 * len(hands) + 0.5), layout="constrained")
    panels = figure.subplots(len(hands), len(changes), squeeze=False, sharex=True, sharey="row")
    for hand, panels_of_the_hand in zip(hands, panels, strict=True):
        for change, panel in zip(changes, panels_of_the_hand, strict=True):
            draw_the_curves(panel, everything[hand, AS_IT_IS], BLUE)
            if (hand, change) in everything:
                draw_the_curves(panel, everything[hand, change], ORANGE)
            panel.axhline(LEAST_TURNS, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
            dress(panel, f"{HANDS[hand]}: {CHANGES[change]}", "steps (million)")
        panels_of_the_hand[0].set_ylabel("turns in 25 s", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    signs = [
        Line2D([], [], color=BLUE, linewidth=2.2, label="as it is"),
        Line2D([], [], color=ORANGE, linewidth=2.2, label="with the one change"),
        Line2D([], [], color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--", label="criterion (2 turns)"),
    ]
    figure.legend(handles=signs, loc="outside lower center", ncols=len(signs), fontsize=9, frameon=False)
    figure.savefig(path, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="손의 과제에서 하나씩 바꾸고 배운 것을 그대로 배운 것과 견준다.")
    parser.add_argument("--as-it-is", type=Path, required=True, help="그대로 배운 결과의 폴더")
    parser.add_argument("--changed", type=Path, required=True, help="하나씩 바꾸고 배운 결과의 폴더")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    everything = {}
    for hand in HANDS:
        for way, folder in ((AS_IT_IS, arguments.as_it_is), *((change, arguments.changed) for change in CHANGES)):
            results = results_of(folder / hand, way)
            if results is not None:
                everything[hand, way] = results
    rows = [row_of(hand, way, results) for (hand, way), results in everything.items()]
    print("[견줌] 시드의 가운데값")
    for row in rows:
        say_the_row(row)
    save_the_comparison(rows, arguments.output / NAME_OF_THE_COMPARISON)
    draw_the_picture(everything, arguments.output / NAME_OF_THE_PICTURE)


if __name__ == "__main__":
    main()
