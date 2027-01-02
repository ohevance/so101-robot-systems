"""학습한 블록 집어 넣기 정책들을 과제 환경에서 300번씩 평가하고, 측정하기 전에 정한 합격 기준으로 판정한다.

  1. 정책마다: 성공률, 위치마다의 성공률, 성공까지 걸린 시간, 실패한 에피소드가 어느 단계까지 갔는지, 판정.
  2. pick_trials.csv: 에피소드마다 한 줄. pick_policies.csv: 정책마다 한 줄.
  3. pick_learning_curves.png: 학습하는 동안의 성공률. 과제의 중간 상태에서도 시작한 학습과 처음부터만 시작한 학습을
     비교한다.

그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림을 만들 수 있다).

실행: python evaluate_pick_policies.py --directory <정책 폴더들이 있는 폴더> --output-directory <폴더>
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
    EPISODES_PER_POSITION,
    MIN_SUCCESS_RATE,
    MIN_SUCCESS_RATE_PER_POSITION,
    NAME_OF_THE_POLICY_FILE,
    EpisodeResult,
    PolicyInTheTableEnvironment,
    compute_success_rate,
    compute_success_rates_by_position,
    load_the_policy,
    meets_criteria,
    trials_of_the_evaluation,
)

LOG_FILE_NAME = "training_log.csv"
PERCENT = 100.0
MILLION = 1_000_000
WITH_MID_TASK_COLOR = "#257de0"
WITHOUT_MID_TASK_COLOR = "#f47230"
INK = "#191919"
GRAY = "#dddddd"
FIGURE_SIZE_INCHES = (8.0, 4.4)
DOTS_PER_INCH = 160


@dataclass(frozen=True)
class PolicySummary:
    """정책 하나의 요약."""

    name: str
    seed: int
    environment_steps: int
    mid_task_start_fraction: float
    training_time_s: float
    success_rate: float
    min_position_success_rate: float
    median_success_time_s: float | None
    is_passing: bool


def summarize_policy(name: str, metadata: dict[str, object], results: list[EpisodeResult]) -> PolicySummary:
    durations_s = [result.duration_s for result in results if result.is_success]
    median_duration_s = None
    if len(durations_s) > 0:
        median_duration_s = float(numpy.median(durations_s))
    return PolicySummary(
        name=name,
        seed=int(metadata["seed"]),
        environment_steps=int(metadata["environment_steps"]),
        mid_task_start_fraction=float(metadata["mid_task_start_fraction"]),
        training_time_s=float(metadata["training_time_s"]),
        success_rate=compute_success_rate(results),
        min_position_success_rate=min(compute_success_rates_by_position(results).values()),
        median_success_time_s=median_duration_s,
        is_passing=meets_criteria(results),
    )


def print_policy_summary(summary: PolicySummary, results: list[EpisodeResult]) -> None:
    success_count = sum(result.is_success for result in results)
    verdict_text = "기준에 못 미침"
    if summary.is_passing:
        verdict_text = "통과"
    print(
        f"[{summary.name}] 중간 상태에서 시작한 비율 {summary.mid_task_start_fraction:.1f} | "
        f"{summary.environment_steps / MILLION:.1f}M 스텝, 학습 {summary.training_time_s:.0f}초"
    )
    print(f"  성공 {success_count} / {len(results)} ({summary.success_rate * PERCENT:.1f}%): {verdict_text}")
    position_texts = []
    for position_number, fraction in compute_success_rates_by_position(results).items():
        position_texts.append(f"{position_number}번 {fraction * PERCENT:.0f}%")
    print("  위치마다: " + ", ".join(position_texts))
    if summary.median_success_time_s is not None:
        print(f"  성공까지: 중앙값 {summary.median_success_time_s:.1f}초(상자 안에 1초 동안 있는 시간 포함)")
    outcomes = Counter(result.outcome for result in results)
    print(
        "  끝난 단계: " + ", ".join(f"{progress} {episode_count}" for progress, episode_count in outcomes.most_common())
    )


def save_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def read_evaluation_curve(directory: Path) -> tuple[list[float], list[float]]:
    """학습하는 동안의 (백만 스텝, 처음부터 시작한 에피소드 50번의 성공률 %)."""
    millions = []
    success_percentages = []
    with (directory / LOG_FILE_NAME).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["evaluation_success_rate"] != "":
                millions.append(float(row["environment_steps"]) / MILLION)
                success_percentages.append(float(row["evaluation_success_rate"]) * PERCENT)
    return millions, success_percentages


def draw_learning_curves(directory: Path, summaries: list[PolicySummary], path: Path) -> None:
    figure, panel = pyplot.subplots(figsize=FIGURE_SIZE_INCHES)
    legend_names = set()
    for summary in summaries:
        color = WITHOUT_MID_TASK_COLOR
        name = "always from the start"
        if summary.mid_task_start_fraction > 0.0:
            color = WITH_MID_TASK_COLOR
            name = "half of the episodes start in the middle of the task"
        label = "_nolegend_"
        if name not in legend_names:
            label = name
            legend_names.add(name)
        panel.plot(*read_evaluation_curve(directory / summary.name), color=color, linewidth=1.5, label=label)
    criterion = MIN_SUCCESS_RATE * PERCENT
    panel.axhline(criterion, color=INK, linewidth=1.0, linestyle="--")
    panel.annotate(f"criterion {criterion:.0f}%", (0.01, criterion - 2.0), xycoords=("axes fraction", "data"), va="top")
    panel.set_ylim(-2.0, 102.0)
    panel.set_xlabel("environment steps (millions)")
    panel.set_ylabel("success rate in 50 episodes (%)")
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
    parser.add_argument("--directory", type=Path, required=True, help="정책 폴더들이 있는 폴더")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--action-noise", type=float, default=0.0, help="명령(action)에 더할 잡음의 표준편차")
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    print(
        f"[기준] 측정하기 전에 정한 것: 전체 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상, "
        f"위치마다 {MIN_SUCCESS_RATE_PER_POSITION * PERCENT:.0f}% 이상"
    )
    episodes = trials_of_the_evaluation(EPISODES_PER_POSITION)
    summaries = []
    episode_rows = []
    for policy_file in sorted(arguments.directory.glob(f"*/{NAME_OF_THE_POLICY_FILE}")):
        policy, metadata = load_the_policy(policy_file)
        runner = PolicyInTheTableEnvironment(policy, arguments.action_noise)
        results = [runner.run(episode) for episode in episodes]
        name = policy_file.parent.name
        summary = summarize_policy(name, metadata, results)
        print_policy_summary(summary, results)
        summaries.append(summary)
        for result in results:
            episode_rows.append({"policy": name} | asdict(result))
    if len(summaries) == 0:
        raise SystemExit(f"정책이 없습니다: {arguments.directory}/*/{NAME_OF_THE_POLICY_FILE}")
    save_rows([asdict(summary) for summary in summaries], arguments.output_directory / "pick_policies.csv")
    save_rows(episode_rows, arguments.output_directory / "pick_trials.csv")
    draw_learning_curves(arguments.directory, summaries, arguments.output_directory / "pick_learning_curves.png")


if __name__ == "__main__":
    main()
