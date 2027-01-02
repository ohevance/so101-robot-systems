"""손의 과제에서 하나만 바꿔서 학습한 정책들을, 바꾸지 않고 학습한 정책들과 비교한다. 무엇이 얼마나 도움이 됐는지
확인하려는 것이다.

바꾼 것 4가지(train_cube_rotation_with_ppo.py의 옵션):
  - no_curriculum: 처음부터 마찰과 무게와 모터의 값을 전체 범위에서 바꾼다.
  - no_beat: 1초마다 반복되는 주기 신호(phase)를 정책에게 주지 않는다.
  - no_penalty: 떨어뜨려도 벌점을 주지 않는다. 에피소드만 끝난다.
  - read_speed: 실제로 돌아간 각도 대신, 공개된 과제처럼 스텝이 끝날 때 센서로 읽은 회전 속도를 보상으로 쓴다.

두 결과 폴더의 구조는 같다. 바꾸지 않고 학습한 정책의 이름은 by_feel(정육면체를 보지 않음)이다.
  <결과 폴더>/<손>/hand_policies.csv
  <결과 폴더>/<손>/policies/<학습 방법>_seed_<번호>/training_log.csv

바퀴 수는 어떤 보상으로 학습했든 실제로 돌아간 것이다. '기준을 통과한 스텝'은 학습 도중에 무작위 변화를 넣지 않고
에피소드 128개로 평가한 결과가 처음으로 기준(중앙값 2바퀴 이상, 떨어뜨린 비율 10% 이하)을 통과한 시점이다. 시드마다
구해서 중앙값을 적는다. 끝까지 통과하지 못한 시드가 절반이 넘으면 비워 둔다.

실행: python compare_cube_rotation_ablations.py --baseline <결과 폴더> --ablations <결과 폴더> --output <폴더>
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import COLOR_OF_THE_SECONDARY_TEXT, COLOR_OF_THE_TEXT, DOTS_PER_INCH
from evaluate_cube_rotation_policies import (
    CONDITION_FINER_PHYSICS,
    CONDITION_NOMINAL,
    CONDITION_RANDOMIZED,
    MAX_DROP_RATE,
    MIN_REVOLUTIONS,
    RESULTS_TABLE_NAME,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from plot_cube_rotation_learning import (
    BLUE,
    MILLION,
    ORANGE,
    PERCENT,
    get_variant_name,
    read_log_column,
    read_rows,
    style_axes,
)
from train_cube_rotation_with_ppo import TRAINING_LOG_NAME

HAND_LABELS = {"leap": "LEAP", "allex": "ALLEX"}
BASELINE_VARIANT = "by_feel"
ABLATION_LABELS = {
    "no_curriculum": "No curriculum",
    "no_beat": "No phase",
    "no_penalty": "No penalty for a drop",
    "read_speed": "Reward from angular velocity",
}
COMPARISON_TABLE_NAME = "parts_of_the_hand_task.csv"
COMPARISON_FIGURE_NAME = "parts_of_the_hand_task.png"


@dataclass(frozen=True)
class ComparisonRow:
    """한 손에서 한 가지 방법으로 학습한 시드들의 중앙값. 떨어뜨린 비율은 가장 나쁜 시드의 값이다."""

    hand: str
    variant: str
    seed_count: int
    passing_seed_count: int
    median_revolutions: float
    median_revolutions_finer_physics: float
    median_revolutions_randomized: float
    max_drop_rate: float
    million_steps_to_criteria: float | None
    # 위의 숫자는 저장한 정책의 것이다. 학습할 때는 떨어뜨린 비율이 기준 이하인 정책 가운데 가장 많이 돌린 것을
    # 저장한다. 그래서 끝까지 기준을 통과하지 못한 방법에서는 학습 초반의 정책이 저장된다. 학습을 마쳤을 때의 정책의
    # 숫자를 아래에 따로 적는다.
    final_median_revolutions: float
    final_max_drop_rate: float


@dataclass(frozen=True)
class VariantResults:
    """한 가지 방법으로 학습한 정책들의 기록: 학습하는 동안의 기록과, 학습한 뒤에 평가한 표의 행들."""

    logs: list[list[dict[str, str]]]
    rows: list[dict[str, str]]

    def compute_median_revolutions(self, condition: str) -> float:
        return float(
            numpy.median([float(row["median_revolutions"]) for row in self.rows if row["condition"] == condition])
        )

    def compute_max_drop_rate(self) -> float:
        return max(float(row["drop_rate"]) for row in self.rows)

    def compute_final_median_revolutions(self) -> float:
        """학습을 마쳤을 때의 정책들이 돌린 바퀴 수의 중앙값. 학습 도중에 무작위 변화 없이 평가한 마지막 값이다."""
        return float(numpy.median([float(log[-1]["evaluation_median_revolutions"]) for log in self.logs]))

    def compute_final_max_drop_rate(self) -> float:
        return max(float(log[-1]["evaluation_drop_rate"]) for log in self.logs)

    def count_passing_policies(self) -> int:
        names = {row["policy"] for row in self.rows}
        return sum(self.meets_criteria(name) for name in names)

    def meets_criteria(self, name: str) -> bool:
        judged_results = [
            row["meets_criteria"] == str(True)
            for row in self.rows
            if row["policy"] == name and row["condition"] in (CONDITION_NOMINAL, CONDITION_FINER_PHYSICS)
        ]
        return all(judged_results)

    def compute_million_steps_to_criteria(self) -> float | None:
        """시드마다 처음으로 기준을 통과한 시점의 중앙값. 절반이 넘는 시드가 통과하지 못했으면 None이다."""
        first_passing_steps = sorted(find_first_passing_million_steps(log) for log in self.logs)
        median_step = first_passing_steps[len(first_passing_steps) // 2]
        if numpy.isinf(median_step):
            return None
        return round(median_step, 1)


def find_first_passing_million_steps(log: list[dict[str, str]]) -> float:
    """처음으로 기준을 통과한 시점(단위: 100만 스텝). 끝까지 통과하지 못했으면 무한대다."""
    for row in log:
        has_enough_revolutions = float(row["evaluation_median_revolutions"]) >= MIN_REVOLUTIONS
        has_few_drops = float(row["evaluation_drop_rate"]) <= MAX_DROP_RATE
        if has_enough_revolutions and has_few_drops:
            return int(row["environment_steps"]) / MILLION
    return float("inf")


def load_variant_results(hand_directory: Path, variant: str) -> VariantResults | None:
    """한 가지 방법으로 학습한 정책들의 결과를 읽는다. 정책이 하나도 없으면 None이다."""
    directories = sorted((hand_directory / "policies").glob(f"{variant}_seed_*"))
    if not directories:
        return None
    rows = [row for row in read_rows(hand_directory / RESULTS_TABLE_NAME) if get_variant_name(row["policy"]) == variant]
    return VariantResults([read_rows(directory / TRAINING_LOG_NAME) for directory in directories], rows)


def make_comparison_row(hand: str, variant: str, results: VariantResults) -> ComparisonRow:
    return ComparisonRow(
        hand=hand,
        variant=variant,
        seed_count=len(results.logs),
        passing_seed_count=results.count_passing_policies(),
        median_revolutions=round(results.compute_median_revolutions(CONDITION_NOMINAL), 2),
        median_revolutions_finer_physics=round(results.compute_median_revolutions(CONDITION_FINER_PHYSICS), 2),
        median_revolutions_randomized=round(results.compute_median_revolutions(CONDITION_RANDOMIZED), 2),
        max_drop_rate=results.compute_max_drop_rate(),
        million_steps_to_criteria=results.compute_million_steps_to_criteria(),
        final_median_revolutions=round(results.compute_final_median_revolutions(), 2),
        final_max_drop_rate=results.compute_final_max_drop_rate(),
    )


def print_comparison_row(row: ComparisonRow) -> None:
    first_pass_text = "통과하지 못함"
    if row.million_steps_to_criteria is not None:
        first_pass_text = f"{row.million_steps_to_criteria:.1f}M 스텝"
    print(
        f"  {HAND_LABELS[row.hand]:5s} {row.variant:13s} 통과 {row.passing_seed_count}/{row.seed_count} | "
        f"25초에 {row.median_revolutions:5.2f}바퀴, "
        f"물리 계산의 시간 간격을 절반으로 줄이면 {row.median_revolutions_finer_physics:5.2f}, "
        f"값을 바꾼 모델에서 {row.median_revolutions_randomized:5.2f} | "
        f"떨어뜨린 비율의 최댓값 {row.max_drop_rate * PERCENT:.1f}% | 처음으로 기준을 통과한 시점 {first_pass_text} | "
        f"학습을 마쳤을 때의 정책은 {row.final_median_revolutions:5.2f}바퀴, "
        f"떨어뜨린 비율 {row.final_max_drop_rate * PERCENT:.1f}%"
    )


def save_comparison_as_csv(rows: list[ComparisonRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        names = [field.name for field in fields(ComparisonRow)]
        writer = csv.DictWriter(file, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def plot_rotation_curves(panel: Axes, results: VariantResults, color: str) -> None:
    """가는 선은 시드 하나이고, 굵은 선은 시드들의 중앙값이다. 일찍 멈춘 시드가 있으면 모든 시드가 학습한 스텝까지만
    그린다."""
    min_log_length = min(len(log) for log in results.logs)
    curves = numpy.array(
        [read_log_column(log[:min_log_length], "evaluation_median_revolutions") for log in results.logs]
    )
    steps = [int(row["environment_steps"]) / MILLION for row in results.logs[0][:min_log_length]]
    for curve in curves:
        panel.plot(steps, curve, color=color, linewidth=0.9, alpha=0.4)
    panel.plot(steps, numpy.median(curves, axis=0), color=color, linewidth=2.2)


def plot_comparison(results_by_hand_and_variant: dict[tuple[str, str], VariantResults], path: Path) -> None:
    """손마다 한 행, 바꾼 것마다 한 열로 그린다. 칸마다 바꾸지 않은 것(파란색)과 바꾼 것(주황색)을 겹쳐서 그린다."""
    hands = [hand for hand in HAND_LABELS if (hand, BASELINE_VARIANT) in results_by_hand_and_variant]
    available_variants = {variant for _, variant in results_by_hand_and_variant}
    ablations = [ablation for ablation in ABLATION_LABELS if ablation in available_variants]
    figure = Figure(figsize=(3.2 * len(ablations), 2.9 * len(hands) + 0.5), layout="constrained")
    panels = figure.subplots(len(hands), len(ablations), squeeze=False, sharex=True, sharey="row")
    for hand, hand_panels in zip(hands, panels, strict=True):
        for ablation, panel in zip(ablations, hand_panels, strict=True):
            plot_rotation_curves(panel, results_by_hand_and_variant[hand, BASELINE_VARIANT], BLUE)
            if (hand, ablation) in results_by_hand_and_variant:
                plot_rotation_curves(panel, results_by_hand_and_variant[hand, ablation], ORANGE)
            panel.axhline(MIN_REVOLUTIONS, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
            style_axes(panel, f"{HAND_LABELS[hand]}: {ABLATION_LABELS[ablation]}", "steps (million)")
        hand_panels[0].set_ylabel("revolutions in 25 s", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    legend_handles = [
        Line2D([], [], color=BLUE, linewidth=2.2, label="baseline"),
        Line2D([], [], color=ORANGE, linewidth=2.2, label="ablation"),
        Line2D(
            [], [], color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--", label="criterion (2 revolutions)"
        ),
    ]
    figure.legend(
        handles=legend_handles, loc="outside lower center", ncols=len(legend_handles), fontsize=9, frameon=False
    )
    figure.savefig(path, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="손의 과제에서 하나만 바꿔서 학습한 정책과 바꾸지 않은 정책의 비교")
    parser.add_argument("--baseline", type=Path, required=True, help="바꾸지 않고 학습한 결과의 폴더")
    parser.add_argument("--ablations", type=Path, required=True, help="하나만 바꿔서 학습한 결과의 폴더")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    results_by_hand_and_variant = {}
    for hand in HAND_LABELS:
        for variant, directory in (
            (BASELINE_VARIANT, arguments.baseline),
            *((ablation, arguments.ablations) for ablation in ABLATION_LABELS),
        ):
            results = load_variant_results(directory / hand, variant)
            if results is not None:
                results_by_hand_and_variant[hand, variant] = results
    rows = [
        make_comparison_row(hand, variant, results) for (hand, variant), results in results_by_hand_and_variant.items()
    ]
    print("[비교] 시드들의 중앙값")
    for row in rows:
        print_comparison_row(row)
    save_comparison_as_csv(rows, arguments.output / COMPARISON_TABLE_NAME)
    plot_comparison(results_by_hand_and_variant, arguments.output / COMPARISON_FIGURE_NAME)


if __name__ == "__main__":
    main()
