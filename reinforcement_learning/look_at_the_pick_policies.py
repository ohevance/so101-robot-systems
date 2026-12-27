"""학습한 블록 집어 넣기 정책들을 과제 환경에서 300번씩 평가하고, 재기 전에 정한 기준으로 판정한다.

  1. 정책마다: 성공한 비율, 자리마다의 비율, 성공까지 걸린 시간, 실패한 시도가 어디까지 갔는지, 판정.
  2. pick_trials.csv: 시도마다 한 줄. pick_policies.csv: 정책마다 한 줄.
  3. pick_learning_curves.png: 학습하는 동안의 성공 비율. 중간 상태를 섞은 학습과 섞지 않은 학습을 나란히 놓는다.

그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

사용:  python look_at_the_pick_policies.py --folder <정책 폴더들이 든 폴더> --output-folder <폴더>
           [--noise-of-the-actions 0.3]
"""

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
from so101_pick_policy import (
    LEAST_SHARE_OF_SUCCESSES,
    LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE,
    NAME_OF_THE_POLICY_FILE,
    TRIALS_ON_EACH_PLACE,
    PolicyInTheTableEnvironment,
    ResultOfATrial,
    load_the_policy,
    passes,
    share_of_successes,
    shares_of_successes_by_place,
    trials_of_the_evaluation,
)

NAME_OF_THE_LOG = "training_log.csv"
PERCENT = 100.0
MILLION = 1_000_000
COLOR_WITH_THE_MIDDLE = "#257de0"
COLOR_WITHOUT_THE_MIDDLE = "#f47230"
INK = "#191919"
GRAY = "#dddddd"
SIZE_OF_THE_FIGURE_IN_INCHES = (8.0, 4.4)
DOTS_PER_INCH = 160


@dataclass(frozen=True)
class SummaryOfAPolicy:
    """정책 하나의 요약."""

    name: str
    seed: int
    steps: int
    share_of_the_starts_in_the_middle: float
    seconds_of_the_training: float
    share_of_successes: float
    lowest_share_of_a_place: float
    median_seconds_of_a_success: float | None
    passes: bool


def summary_of_a_policy(name: str, facts: dict[str, object], results: list[ResultOfATrial]) -> SummaryOfAPolicy:
    seconds = [result.seconds for result in results if result.is_success]
    median_seconds = None
    if len(seconds) > 0:
        median_seconds = float(numpy.median(seconds))
    return SummaryOfAPolicy(
        name=name,
        seed=int(facts["seed"]),
        steps=int(facts["steps"]),
        share_of_the_starts_in_the_middle=float(facts["share_of_the_starts_in_the_middle"]),
        seconds_of_the_training=float(facts["seconds"]),
        share_of_successes=share_of_successes(results),
        lowest_share_of_a_place=min(shares_of_successes_by_place(results).values()),
        median_seconds_of_a_success=median_seconds,
        passes=passes(results),
    )


def print_the_policy(summary: SummaryOfAPolicy, results: list[ResultOfATrial]) -> None:
    number_of_successes = sum(result.is_success for result in results)
    word = "떨어짐"
    if summary.passes:
        word = "통과"
    print(
        f"[{summary.name}] 중간 상태의 몫 {summary.share_of_the_starts_in_the_middle:.1f} | "
        f"{summary.steps / MILLION:.1f}M 스텝, 학습 {summary.seconds_of_the_training:.0f}초"
    )
    print(f"  성공 {number_of_successes} / {len(results)} ({summary.share_of_successes * PERCENT:.1f}%): {word}")
    words_of_the_places = []
    for number_of_the_place, share in shares_of_successes_by_place(results).items():
        words_of_the_places.append(f"{number_of_the_place}번 {share * PERCENT:.0f}%")
    print("  자리마다: " + ", ".join(words_of_the_places))
    if summary.median_seconds_of_a_success is not None:
        print(f"  성공까지: 가운데값 {summary.median_seconds_of_a_success:.1f}초(상자 안에 1초 있던 것까지)")
    ends = Counter(result.how_far for result in results)
    print("  어디까지: " + ", ".join(f"{how_far} {number}" for how_far, number in ends.most_common()))


def save_the_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def curve_of_the_evaluations(folder: Path) -> tuple[list[float], list[float]]:
    """학습하는 동안의 (백만 스텝, 처음부터 시작한 시도 50번의 성공 %)."""
    millions = []
    percents = []
    with (folder / NAME_OF_THE_LOG).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["share_of_successes_in_the_evaluation"] != "":
                millions.append(float(row["steps"]) / MILLION)
                percents.append(float(row["share_of_successes_in_the_evaluation"]) * PERCENT)
    return millions, percents


def draw_the_learning_curves(folder: Path, summaries: list[SummaryOfAPolicy], path: Path) -> None:
    figure, panel = pyplot.subplots(figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    names_in_the_legend = set()
    for summary in summaries:
        color = COLOR_WITHOUT_THE_MIDDLE
        name = "always from the start"
        if summary.share_of_the_starts_in_the_middle > 0.0:
            color = COLOR_WITH_THE_MIDDLE
            name = "half of the episodes start in the middle of the task"
        label = "_nolegend_"
        if name not in names_in_the_legend:
            label = name
            names_in_the_legend.add(name)
        panel.plot(*curve_of_the_evaluations(folder / summary.name), color=color, linewidth=1.5, label=label)
    criterion = LEAST_SHARE_OF_SUCCESSES * PERCENT
    panel.axhline(criterion, color=INK, linewidth=1.0, linestyle="--")
    panel.annotate(f"criterion {criterion:.0f}%", (0.01, criterion - 2.0), xycoords=("axes fraction", "data"), va="top")
    panel.set_ylim(-2.0, 102.0)
    panel.set_xlabel("million steps of the environments")
    panel.set_ylabel("success in 50 trials from the start (%)")
    panel.grid(visible=True, color=GRAY, linewidth=0.6)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    figure.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    figure.savefig(path, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책들을 300번씩 평가한다.")
    parser.add_argument("--folder", type=Path, required=True, help="정책 폴더들이 든 폴더")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--noise-of-the-actions", type=float, default=0.0, help="행동에 더할 잡음의 표준편차")
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    print(
        f"[기준] 재기 전에 정한 것: 전체 {LEAST_SHARE_OF_SUCCESSES * PERCENT:.0f}% 이상, "
        f"자리마다 {LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE * PERCENT:.0f}% 이상"
    )
    trials = trials_of_the_evaluation(TRIALS_ON_EACH_PLACE)
    summaries = []
    rows_of_the_trials = []
    for file_of_the_policy in sorted(arguments.folder.glob(f"*/{NAME_OF_THE_POLICY_FILE}")):
        policy, facts = load_the_policy(file_of_the_policy)
        runner = PolicyInTheTableEnvironment(policy, arguments.noise_of_the_actions)
        results = [runner.run(trial) for trial in trials]
        name = file_of_the_policy.parent.name
        summary = summary_of_a_policy(name, facts, results)
        print_the_policy(summary, results)
        summaries.append(summary)
        for result in results:
            rows_of_the_trials.append({"policy": name} | asdict(result))
    if len(summaries) == 0:
        raise SystemExit(f"정책이 없습니다: {arguments.folder}/*/{NAME_OF_THE_POLICY_FILE}")
    save_the_rows([asdict(summary) for summary in summaries], arguments.output_folder / "pick_policies.csv")
    save_the_rows(rows_of_the_trials, arguments.output_folder / "pick_trials.csv")
    draw_the_learning_curves(arguments.folder, summaries, arguments.output_folder / "pick_learning_curves.png")


if __name__ == "__main__":
    main()
