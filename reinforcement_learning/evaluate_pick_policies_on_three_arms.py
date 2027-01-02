"""블록 집어 넣기 정책들을 팔 3가지에서 300번씩 평가한다.

  1. 로봇 모델의 팔: 처음에 학습하고 평가한 팔이다.
  2. 기록에 맞춘 팔: 모터의 값을 실제 팔의 기록에서 찾은 팔이다(identify_so101_motors.py).
     학습에 쓴 값과 평가에 쓰는 값은 서로 다른 기록에서 찾아야 한다. 그래야 학습에 쓴 값에만 맞는 정책을 가려낼 수
     있다.
  3. 에피소드마다 다른 팔: 기록에 맞춘 팔을 중심으로 값마다 1/1.5배에서 1.5배 사이로, 에피소드마다 새로 무작위로 고른다.
     실제 팔의 값을 정확히 알 수 없다는 점을 반영한 것이다. 같은 번호의 에피소드는 어느 정책이든 같은 팔이다.

정책은 학습한 팔에 따라 4가지로 나눈다: 로봇 모델, 무작위로 바꾼 로봇 모델, 기록, 무작위로 바꾼 기록(도메인 랜덤화).
판정은 기록에 맞춘 팔에서 한다. 합격 기준은 측정하기 전에 정했고 첫 평가와 같다: 전체 85% 이상, 위치마다 70% 이상이면
통과다. 학습한 팔마다, 정책의 절반보다 많이 통과하면 그 방법은 기준을 통과한 것으로 본다.

실행: python evaluate_pick_policies_on_three_arms.py --policies <정책 폴더> [<정책 폴더> ...]
      --motors <평가에 쓰는 모터 값의 json> --output-directory <폴더> [--workers 10]
"""

import argparse
import csv
import multiprocessing
import multiprocessing.pool
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from draw_arm_comparison_bars import BarGroup, draw_bars
from motors_of_the_so101 import ROBOT_FILE_MOTORS, MotorValues, TrainingMotors, load_the_motors
from so101_pick_policy import (
    EPISODES_PER_POSITION,
    MIN_SUCCESS_RATE,
    MIN_SUCCESS_RATE_PER_POSITION,
    NAME_OF_THE_POLICY_FILE,
    OUTCOME_GRASPED,
    OUTCOME_LIFTED,
    OUTCOME_NOT_GRASPED,
    OUTCOME_SUCCESS,
    EpisodeResult,
    PolicyInTheTableEnvironment,
    compute_success_rate,
    compute_success_rates_by_position,
    load_the_policy,
    meets_criteria,
    trials_of_the_evaluation,
)

ROBOT_FILE_ARM = "robot file"
RECORDS_ARM = "records"
RANDOMIZED_ARM = "varied"
ARMS = (ROBOT_FILE_ARM, RECORDS_ARM, RANDOMIZED_ARM)
ARM_TEXTS = {
    ROBOT_FILE_ARM: "로봇 모델의 팔",
    RECORDS_ARM: "기록에 맞춘 팔",
    RANDOMIZED_ARM: "에피소드마다 다른 팔",
}
OUTCOME_TEXTS = {
    OUTCOME_SUCCESS: "넣음",
    OUTCOME_LIFTED: "들었지만 넣지 못함",
    OUTCOME_GRASPED: "쥐었지만 들지 못함",
    OUTCOME_NOT_GRASPED: "쥐지 못함",
}
RANDOMIZED_ARM_SPREAD = 1.5
RANDOMIZED_ARM_MAX_DELAY_PHYSICS_STEPS = 8
ARM_SEED = 20261229

TRAINED_ON_ROBOT_FILE = "robot file"
TRAINED_ON_RANDOMIZED_ROBOT_FILE = "robot file, randomized"
TRAINED_ON_RECORDS = "records"
TRAINED_ON_RANDOMIZED_RECORDS = "records, randomized"
CONDITIONS = (
    TRAINED_ON_ROBOT_FILE,
    TRAINED_ON_RANDOMIZED_ROBOT_FILE,
    TRAINED_ON_RECORDS,
    TRAINED_ON_RANDOMIZED_RECORDS,
)
CONDITION_TEXTS = {
    TRAINED_ON_ROBOT_FILE: "로봇 모델의 팔로 학습",
    TRAINED_ON_RANDOMIZED_ROBOT_FILE: "로봇 모델의 모터 값을 무작위로 바꾸면서 학습",
    TRAINED_ON_RECORDS: "기록에 맞춘 팔로 학습",
    TRAINED_ON_RANDOMIZED_RECORDS: "기록에 맞춘 팔의 모터 값을 무작위로 바꾸면서 학습",
}
CONDITION_COLORS = ("#9a9a94", "#eda100", "#2a78d6", "#1baf7a")
TABLE_NAME = "policies_on_three_arms.csv"
EPISODE_TABLE_NAME = "trials_on_three_arms.csv"
FIGURE_NAME = "policies_on_three_arms.png"
PERCENT = 100.0


@dataclass(frozen=True)
class WorkerTask:
    """작업 프로세스 하나가 맡는 일: 정책 하나를 한 팔에서 300번 평가한다."""

    policy_file: Path
    arm: str
    record_motors: MotorValues


@dataclass(frozen=True)
class TaskResult:
    policy: str
    trained_on: str
    arm: str
    results: list[EpisodeResult]


@dataclass(frozen=True)
class TableRow:
    """정책 하나를 한 팔에서 평가한 결과."""

    trained_on: str
    policy: str
    arm: str
    success_rate: float
    min_position_success_rate: float
    median_success_time_s: float | None
    is_passing: bool


def get_training_condition(training_facts: dict[str, object]) -> str:
    """학습 기록에서 어느 팔로 학습했는지 읽는다. 모터가 적혀 있지 않은 정책은 로봇 모델의 팔로 학습한 것이다."""
    stiffness = training_facts.get("motor_stiffness", ROBOT_FILE_MOTORS.stiffness)
    is_shaken = float(training_facts.get("motor_spread", 1.0)) > 1.0
    if tuple(stiffness) == ROBOT_FILE_MOTORS.stiffness:
        if is_shaken:
            return TRAINED_ON_RANDOMIZED_ROBOT_FILE
        return TRAINED_ON_ROBOT_FILE
    if is_shaken:
        return TRAINED_ON_RANDOMIZED_RECORDS
    return TRAINED_ON_RECORDS


def make_episode_motors(arm: str, record_motors: MotorValues, episode_count: int) -> list[MotorValues]:
    """에피소드마다의 모터 값. 앞의 두 팔에서는 모두 같다."""
    if arm == ROBOT_FILE_ARM:
        return [ROBOT_FILE_MOTORS] * episode_count
    if arm == RECORDS_ARM:
        return [record_motors] * episode_count
    randomized = TrainingMotors(record_motors, RANDOMIZED_ARM_SPREAD, RANDOMIZED_ARM_MAX_DELAY_PHYSICS_STEPS)
    random_generator = numpy.random.default_rng(ARM_SEED)
    return [randomized.sample_motors(random_generator) for _ in range(episode_count)]


def evaluate_policy(job: WorkerTask) -> TaskResult:
    torch.set_num_threads(1)
    policy, metadata = load_the_policy(job.policy_file)
    runner = PolicyInTheTableEnvironment(policy)
    episodes = trials_of_the_evaluation(EPISODES_PER_POSITION)
    results = []
    for episode, motors in zip(episodes, make_episode_motors(job.arm, job.record_motors, len(episodes)), strict=True):
        # 로봇 모델의 팔은 원래 모델을 바꾸지 않고 그대로 쓴다. 그래야 이전 평가와 같은 값이 나온다.
        if job.arm != ROBOT_FILE_ARM:
            runner.environment.apply_motors(motors)
        results.append(runner.run(episode))
    return TaskResult(job.policy_file.parent.name, get_training_condition(metadata), job.arm, results)


def make_row(done: TaskResult) -> TableRow:
    durations_s = [result.duration_s for result in done.results if result.is_success]
    median_duration_s = None
    if durations_s:
        median_duration_s = float(numpy.median(durations_s))
    return TableRow(
        trained_on=done.trained_on,
        policy=done.policy,
        arm=done.arm,
        success_rate=compute_success_rate(done.results),
        min_position_success_rate=min(compute_success_rates_by_position(done.results).values()),
        median_success_time_s=median_duration_s,
        is_passing=meets_criteria(done.results),
    )


def print_result(row: TableRow, results: list[EpisodeResult]) -> None:
    success_count = sum(result.is_success for result in results)
    outcomes = Counter(result.outcome for result in results)
    outcome_texts = ", ".join(f"{OUTCOME_TEXTS[progress]} {index}" for progress, index in outcomes.most_common())
    print(
        f"  {row.policy} | {ARM_TEXTS[row.arm]}: 성공 {success_count} / {len(results)}"
        f"({row.success_rate * PERCENT:.1f}%), 가장 낮은 위치 {row.min_position_success_rate * PERCENT:.0f}%"
        f" | {outcome_texts}",
        flush=True,
    )


def read_rows(rows: list[TableRow], condition: str, arm: str) -> list[TableRow]:
    chosen = []
    for row in rows:
        if row.trained_on == condition and row.arm == arm:
            chosen.append(row)
    return chosen


def get_verdict(records_rows: list[TableRow]) -> str:
    """정책의 절반보다 많이 통과했으면 그 방법은 기준을 통과한 것이다."""
    pass_count = sum(row.is_passing for row in records_rows)
    if pass_count > len(records_rows) / 2:
        return "통과"
    return "기준에 못 미침"


def print_verdict(rows: list[TableRow]) -> None:
    print(
        f"[판정] 기록에 맞춘 팔에서, 전체 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상이고 "
        f"위치마다 {MIN_SUCCESS_RATE_PER_POSITION * PERCENT:.0f}% 이상이면 통과"
    )
    for condition in CONDITIONS:
        text = []
        for arm in ARMS:
            arm_rows = read_rows(rows, condition, arm)
            if arm_rows:
                mean = numpy.mean([row.success_rate for row in arm_rows])
                text.append(f"{ARM_TEXTS[arm]} {mean * PERCENT:.1f}%")
        records_result = read_rows(rows, condition, RECORDS_ARM)
        if records_result:
            pass_count = sum(row.is_passing for row in records_result)
            print(
                f"  {CONDITION_TEXTS[condition]}: {', '.join(text)} (정책 {len(records_result)}개의 평균) | "
                f"통과한 정책 {pass_count} / {len(records_result)} → {get_verdict(records_result)}"
            )


def save_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def make_bar_groups(rows: list[TableRow]) -> list[BarGroup]:
    """학습한 팔마다 막대 한 묶음을 그린다: 세 팔에서의 성공률(정책 하나에 값 하나)."""
    bars = []
    for condition, color in zip(CONDITIONS, CONDITION_COLORS, strict=True):
        arm_percents = []
        for arm in ARMS:
            arm_percents.append([row.success_rate * PERCENT for row in read_rows(rows, condition, arm)])
        bars.append(BarGroup(f"trained on: {condition.replace('robot file', 'robot model')}", color, arm_percents))
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책들을 팔 3가지에서 300번씩 평가한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책 폴더들")
    parser.add_argument("--motors", type=Path, required=True, help="기록에 맞춘 팔에 쓰는 모터 값의 json")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    record_motors = load_the_motors(arguments.motors)
    jobs = []
    for directory in arguments.policies:
        for arm in ARMS:
            jobs.append(WorkerTask(directory / NAME_OF_THE_POLICY_FILE, arm, record_motors))
    rows = []
    episode_rows = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers) as pool:
        for done in pool.imap(evaluate_policy, jobs):
            row = make_row(done)
            rows.append(row)
            print_result(row, done.results)
            for result in done.results:
                episode_rows.append(
                    {"trained_on": done.trained_on, "policy": done.policy, "arm": done.arm} | asdict(result)
                )
    print_verdict(rows)
    save_rows([asdict(row) for row in rows], arguments.output_directory / TABLE_NAME)
    save_rows(episode_rows, arguments.output_directory / EPISODE_TABLE_NAME)
    draw_bars(
        make_bar_groups(rows),
        "success rate in 300 episodes (%)",
        MIN_SUCCESS_RATE * PERCENT,
        arguments.output_directory / FIGURE_NAME,
    )


if __name__ == "__main__":
    main()
