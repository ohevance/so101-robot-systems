"""블록 집어 넣기 정책들을 세 팔에서 300번씩 시험한다.

  1. 로봇 파일의 팔: 처음에 학습하고 평가한 팔이다.
  2. 기록의 팔: 모터의 값을 실제 팔의 기록에서 찾은 팔이다(identify_the_motors_of_the_so101.py).
     학습에 쓴 값과 시험에 쓰는 값은 서로 다른 기록에서 찾은 것이라야 한다. 그래야 외운 것을 다시 묻지 않는다.
  3. 시도마다 다른 팔: 기록의 팔을 가운데에 두고 값마다 1/1.5배에서 1.5배 사이로, 시도마다 새로 뽑는다.
     실제 팔의 값을 정확히 알 수 없는 것을 대신한다. 같은 번호의 시도는 어느 정책이든 같은 팔이다.

정책은 학습한 팔에 따라 넷으로 나눈다: 로봇 파일, 로봇 파일을 흔든 것, 기록, 기록을 흔든 것(흔듦 = 도메인 랜덤화).
판정은 기록의 팔에서 한다. 기준은 재기 전에 정한 것이고 첫 평가와 같다: 전체 85% 이상, 자리마다 70% 이상이면 통과다.
학습한 팔마다, 정책의 절반보다 많이 통과하면 그 방법은 된 것으로 본다.

실행: python try_the_pick_policies_on_three_arms.py --policies <정책 폴더> [<정책 폴더> ...]
      --motors <시험에 쓰는 모터 값의 json> --output-folder <폴더> [--workers 10]
"""

import argparse
import csv
import multiprocessing
import multiprocessing.pool
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
import torch
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorsOfTheTraining, MotorValues, load_the_motors
from so101_pick_policy import (
    HOW_FAR_DONE,
    HOW_FAR_GRASPED,
    HOW_FAR_LIFTED,
    HOW_FAR_NOTHING,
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

ARM_OF_THE_ROBOT_FILE = "robot file"
ARM_OF_THE_RECORDS = "records"
ARM_OF_EACH_TRIAL = "varied"
ARMS = (ARM_OF_THE_ROBOT_FILE, ARM_OF_THE_RECORDS, ARM_OF_EACH_TRIAL)
WORDS_OF_THE_ARMS = {
    ARM_OF_THE_ROBOT_FILE: "로봇 파일의 팔",
    ARM_OF_THE_RECORDS: "기록의 팔",
    ARM_OF_EACH_TRIAL: "시도마다 다른 팔",
}
WORDS_OF_THE_ENDS = {
    HOW_FAR_DONE: "넣음",
    HOW_FAR_LIFTED: "들었지만 못 넣음",
    HOW_FAR_GRASPED: "쥐었지만 못 듦",
    HOW_FAR_NOTHING: "못 쥠",
}
SPREAD_OF_THE_ARM_OF_EACH_TRIAL = 1.5
LONGEST_DELAY_OF_THE_ARM_OF_EACH_TRIAL = 8
SEED_OF_THE_ARMS = 20261229

TRAINED_ON_THE_ROBOT_FILE = "robot file"
TRAINED_ON_THE_ROBOT_FILE_SHAKEN = "robot file, randomized"
TRAINED_ON_THE_RECORDS = "records"
TRAINED_ON_THE_RECORDS_SHAKEN = "records, randomized"
CONDITIONS = (
    TRAINED_ON_THE_ROBOT_FILE,
    TRAINED_ON_THE_ROBOT_FILE_SHAKEN,
    TRAINED_ON_THE_RECORDS,
    TRAINED_ON_THE_RECORDS_SHAKEN,
)
WORDS_OF_THE_CONDITIONS = {
    TRAINED_ON_THE_ROBOT_FILE: "로봇 파일의 팔로 배움",
    TRAINED_ON_THE_ROBOT_FILE_SHAKEN: "로봇 파일의 팔을 바꿔 가며 배움",
    TRAINED_ON_THE_RECORDS: "기록의 팔로 배움",
    TRAINED_ON_THE_RECORDS_SHAKEN: "기록의 팔을 바꿔 가며 배움",
}
COLORS_OF_THE_CONDITIONS = ("#9a9a94", "#eda100", "#2a78d6", "#1baf7a")
NAME_OF_THE_TABLE = "policies_on_three_arms.csv"
NAME_OF_THE_TABLE_OF_THE_TRIALS = "trials_on_three_arms.csv"
NAME_OF_THE_PICTURE = "policies_on_three_arms.png"
PERCENT = 100.0


@dataclass(frozen=True)
class WorkOfAHelper:
    """일꾼 하나가 맡는 것: 정책 하나를 한 팔에서 300번."""

    file_of_the_policy: Path
    arm: str
    motors_of_the_records: MotorValues


@dataclass(frozen=True)
class ResultOfTheWork:
    policy: str
    trained_on: str
    arm: str
    results: list[ResultOfATrial]


@dataclass(frozen=True)
class RowOfTheTable:
    """정책 하나가 한 팔에서 낸 결과."""

    trained_on: str
    policy: str
    arm: str
    share_of_successes: float
    lowest_share_of_a_place: float
    median_seconds_of_a_success: float | None
    passes: bool


def condition_of(facts_of_the_training: dict[str, object]) -> str:
    """학습의 기록에서 학습한 팔을 읽는다. 모터가 적혀 있지 않은 정책은 로봇 파일의 팔로 학습한 것이다."""
    stiffness = facts_of_the_training.get("stiffness_of_the_motors", MOTORS_OF_THE_ROBOT_FILE.stiffness)
    is_shaken = float(facts_of_the_training.get("spread_of_the_motors", 1.0)) > 1.0
    if tuple(stiffness) == MOTORS_OF_THE_ROBOT_FILE.stiffness:
        if is_shaken:
            return TRAINED_ON_THE_ROBOT_FILE_SHAKEN
        return TRAINED_ON_THE_ROBOT_FILE
    if is_shaken:
        return TRAINED_ON_THE_RECORDS_SHAKEN
    return TRAINED_ON_THE_RECORDS


def motors_of_the_trials(arm: str, motors_of_the_records: MotorValues, number_of_trials: int) -> list[MotorValues]:
    """시도마다의 모터. 앞의 두 팔에서는 모두 같다."""
    if arm == ARM_OF_THE_ROBOT_FILE:
        return [MOTORS_OF_THE_ROBOT_FILE] * number_of_trials
    if arm == ARM_OF_THE_RECORDS:
        return [motors_of_the_records] * number_of_trials
    varied = MotorsOfTheTraining(
        motors_of_the_records, SPREAD_OF_THE_ARM_OF_EACH_TRIAL, LONGEST_DELAY_OF_THE_ARM_OF_EACH_TRIAL
    )
    random_numbers = numpy.random.default_rng(SEED_OF_THE_ARMS)
    return [varied.random_motors(random_numbers) for _ in range(number_of_trials)]


def try_a_policy(work: WorkOfAHelper) -> ResultOfTheWork:
    torch.set_num_threads(1)
    policy, facts = load_the_policy(work.file_of_the_policy)
    runner = PolicyInTheTableEnvironment(policy)
    trials = trials_of_the_evaluation(TRIALS_ON_EACH_PLACE)
    results = []
    for trial, motors in zip(
        trials, motors_of_the_trials(work.arm, work.motors_of_the_records, len(trials)), strict=True
    ):
        # 로봇 파일의 팔은 손대지 않은 모델 그대로 둔다. 그래야 앞의 평가와 같은 값이 나온다.
        if work.arm != ARM_OF_THE_ROBOT_FILE:
            runner.environment.use_the_motors(motors)
        results.append(runner.run(trial))
    return ResultOfTheWork(work.file_of_the_policy.parent.name, condition_of(facts), work.arm, results)


def row_of(done: ResultOfTheWork) -> RowOfTheTable:
    seconds = [result.seconds for result in done.results if result.is_success]
    median_seconds = None
    if seconds:
        median_seconds = float(numpy.median(seconds))
    return RowOfTheTable(
        trained_on=done.trained_on,
        policy=done.policy,
        arm=done.arm,
        share_of_successes=share_of_successes(done.results),
        lowest_share_of_a_place=min(shares_of_successes_by_place(done.results).values()),
        median_seconds_of_a_success=median_seconds,
        passes=passes(done.results),
    )


def say_a_result(row: RowOfTheTable, results: list[ResultOfATrial]) -> None:
    number_of_successes = sum(result.is_success for result in results)
    ends = Counter(result.how_far for result in results)
    words_of_the_ends = ", ".join(f"{WORDS_OF_THE_ENDS[how_far]} {number}" for how_far, number in ends.most_common())
    print(
        f"  {row.policy} | {WORDS_OF_THE_ARMS[row.arm]}: 성공 {number_of_successes} / {len(results)}"
        f"({row.share_of_successes * PERCENT:.1f}%), 가장 낮은 자리 {row.lowest_share_of_a_place * PERCENT:.0f}%"
        f" | {words_of_the_ends}",
        flush=True,
    )


def rows_of(rows: list[RowOfTheTable], condition: str, arm: str) -> list[RowOfTheTable]:
    chosen = []
    for row in rows:
        if row.trained_on == condition and row.arm == arm:
            chosen.append(row)
    return chosen


def word_of_the_judgment(rows_on_the_records: list[RowOfTheTable]) -> str:
    """정책의 절반보다 많이 통과했으면 그 방법은 된 것이다."""
    number_of_passes = sum(row.passes for row in rows_on_the_records)
    if number_of_passes > len(rows_on_the_records) / 2:
        return "됨"
    return "안 됨"


def say_the_judgment(rows: list[RowOfTheTable]) -> None:
    print(
        f"[판정] 기록의 팔에서, 전체 {LEAST_SHARE_OF_SUCCESSES * PERCENT:.0f}% 이상이고 "
        f"자리마다 {LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE * PERCENT:.0f}% 이상이면 통과"
    )
    for condition in CONDITIONS:
        words = []
        for arm in ARMS:
            of_the_arm = rows_of(rows, condition, arm)
            if of_the_arm:
                mean = numpy.mean([row.share_of_successes for row in of_the_arm])
                words.append(f"{WORDS_OF_THE_ARMS[arm]} {mean * PERCENT:.1f}%")
        on_the_records = rows_of(rows, condition, ARM_OF_THE_RECORDS)
        if on_the_records:
            number_of_passes = sum(row.passes for row in on_the_records)
            print(
                f"  {WORDS_OF_THE_CONDITIONS[condition]}: {', '.join(words)} (정책 {len(on_the_records)}개의 평균) | "
                f"통과 {number_of_passes} / {len(on_the_records)} → {word_of_the_judgment(on_the_records)}"
            )


def save_the_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def draw(rows: list[RowOfTheTable], path: Path) -> None:
    """팔마다, 학습한 팔 넷의 평균(막대)과 정책 하나하나(점)."""
    figure, panel = pyplot.subplots(figsize=(10.0, 4.8))
    width = 0.8 / len(CONDITIONS)
    for index, (condition, color) in enumerate(zip(CONDITIONS, COLORS_OF_THE_CONDITIONS, strict=True)):
        for place, arm in enumerate(ARMS):
            percents = [row.share_of_successes * PERCENT for row in rows_of(rows, condition, arm)]
            if not percents:
                continue
            label = "_nolegend_"
            if place == 0:
                label = f"trained on: {condition}"
            middle = place + (index - (len(CONDITIONS) - 1) / 2) * width
            panel.bar(middle, numpy.mean(percents), width * 0.92, color=color, label=label)
            panel.scatter([middle] * len(percents), percents, s=16, color="#191919", zorder=3)
            # 숫자는 막대가 아니라 가장 높은 점의 위에 적는다. 그래야 점에 가리지 않는다.
            panel.text(middle, max(percents) + 2.5, f"{numpy.mean(percents):.0f}", ha="center", fontsize=9)
    panel.axhline(LEAST_SHARE_OF_SUCCESSES * PERCENT, color="#191919", linewidth=1.0, linestyle="--")
    panel.set_xticks(
        range(len(ARMS)), ["arm of the robot file", "arm from the real records", "a different arm in every trial"]
    )
    panel.set_ylim(0.0, 112.0)
    panel.set_ylabel("success in 300 trials (%)")
    panel.grid(axis="y", color="#dddddd", linewidth=0.6)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
    figure.legend(frameon=False, loc="upper center", ncol=4, fontsize=9)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    figure.savefig(path, dpi=140)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책들을 세 팔에서 300번씩 시험한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책 폴더들")
    parser.add_argument("--motors", type=Path, required=True, help="기록의 팔에 쓰는 모터 값의 json")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)

    motors_of_the_records = load_the_motors(arguments.motors)
    works = []
    for folder in arguments.policies:
        for arm in ARMS:
            works.append(WorkOfAHelper(folder / NAME_OF_THE_POLICY_FILE, arm, motors_of_the_records))
    rows = []
    rows_of_the_trials = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers) as pool:
        for done in pool.imap(try_a_policy, works):
            row = row_of(done)
            rows.append(row)
            say_a_result(row, done.results)
            for result in done.results:
                rows_of_the_trials.append(
                    {"trained_on": done.trained_on, "policy": done.policy, "arm": done.arm} | asdict(result)
                )
    say_the_judgment(rows)
    save_the_rows([asdict(row) for row in rows], arguments.output_folder / NAME_OF_THE_TABLE)
    save_the_rows(rows_of_the_trials, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_TRIALS)
    draw(rows, arguments.output_folder / NAME_OF_THE_PICTURE)


if __name__ == "__main__":
    main()
