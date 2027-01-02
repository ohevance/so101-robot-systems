"""팔 뻗기 정책들을 팔 3가지에서 목표 300개로 평가한다. 실제 팔에서 쓸 정책을 고르기 위한 평가다.

  1. 로봇 모델의 팔: 지금까지의 평가와 같다. 관측의 관절 값은 시뮬레이터의 값 그대로다.
  2. 기록에 맞춘 팔: 모터의 값을 실제 팔의 기록에서 찾은 팔이다(identify_so101_motors.py). 학습할 때 쓴 것과 다른
     절반의 기록에서 찾은 값을 쓴다. 관측의 관절 값은 실제 팔에서 읽을 수 있는 것만 준다(각도는 센서의 최소 단위로
     반올림하고, 속도는 직전 스텝과의 차이로 계산한다).
  3. 에피소드마다 다른 팔: 2와 같고, 기록의 값을 에피소드마다 1/1.5배에서 1.5배 사이로 새로 무작위로 고른다.

판정은 기록에 맞춘 팔에서 한다. 합격 기준은 측정하기 전에 정했다: 목표 300개의 95% 이상이 1.5cm 안에서 끝나면 통과다.
학습한 방법마다, 정책의 절반보다 많이 통과하면 그 방법은 기준을 통과한 것으로 본다.
실제 팔에서 실행하기 전에 알아야 하는 2가지를 함께 센다: 팔이 책상에 닿은 목표와, 마지막 1초에도 관절이 빠르게 움직인
목표(떨림).

실행: python evaluate_reach_policies_on_three_arms.py --policies <정책 폴더> [<정책 폴더> ...]
      --motors <평가에 쓰는 모터 값의 json> --output-directory <폴더> [--workers 10]
"""

import argparse
import multiprocessing
import multiprocessing.pool
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from count_desk_contacts import MOVING_SPEED_THRESHOLD_RADPS, run_episode
from draw_arm_comparison_bars import BarGroup, draw_bars
from evaluate_pick_policies_on_three_arms import (
    ARM_SEED,
    ARM_TEXTS,
    ARMS,
    CONDITION_COLORS,
    RANDOMIZED_ARM,
    RANDOMIZED_ARM_MAX_DELAY_PHYSICS_STEPS,
    RANDOMIZED_ARM_SPREAD,
    RECORDS_ARM,
    ROBOT_FILE_ARM,
    TRAINED_ON_RANDOMIZED_RECORDS,
    TRAINED_ON_RECORDS,
    TRAINED_ON_ROBOT_FILE,
    get_training_condition,
    save_rows,
)
from motors_of_the_so101 import ROBOT_FILE_TRAINING_MOTORS, MotorValues, TrainingMotors, load_the_motors
from so101_reach_environment import SUCCESS_THRESHOLD_M, So101ReachEnvironment
from so101_reach_policy import (
    HIGH_PERCENTILE,
    NAME_OF_THE_POLICY_FILE,
    load_the_policy,
    make_environment_for_other_arm,
    targets_of_the_evaluation,
)

MIN_TARGET_SUCCESS_RATE = 0.95
EVALUATION_EPISODE_COUNT = 100
MEASURED = ", measured"
TRAINED_ON_MEASURED_VALUES = TRAINED_ON_RANDOMIZED_RECORDS + MEASURED
CONDITIONS = (
    TRAINED_ON_ROBOT_FILE,
    TRAINED_ON_RECORDS,
    TRAINED_ON_RANDOMIZED_RECORDS,
    TRAINED_ON_MEASURED_VALUES,
)
CONDITION_TEXTS = {
    TRAINED_ON_ROBOT_FILE: "로봇 모델의 팔로 학습",
    TRAINED_ON_RECORDS: "기록에 맞춘 팔로 학습",
    TRAINED_ON_RANDOMIZED_RECORDS: "기록에 맞춘 팔의 모터 값을 무작위로 바꾸면서 학습",
    TRAINED_ON_MEASURED_VALUES: "기록에 맞춘 팔의 모터 값을 무작위로 바꾸면서, 실제 팔과 같은 관측으로 학습",
}
TABLE_NAME = "reach_policies_on_three_arms.csv"
TARGET_TABLE_NAME = "reach_targets_on_three_arms.csv"
FIGURE_NAME = "reach_policies_on_three_arms.png"
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


@dataclass(frozen=True)
class WorkerTask:
    """작업 프로세스 하나가 맡는 일: 정책 하나를 한 팔에서 목표 300개로 평가한다."""

    policy_directory: Path
    arm: str
    record_motors: MotorValues


@dataclass(frozen=True)
class TaskResult:
    """정책 하나를 한 팔에서 평가할 때 목표마다 나온 값(run_episode가 만드는 줄)."""

    trained_on: str
    policy: str
    arm: str
    targets: list[dict[str, float]]


@dataclass(frozen=True)
class TableRow:
    """정책 하나를 한 팔에서 평가한 결과. 거리의 단위는 cm, 속도의 단위는 rad/s다."""

    trained_on: str
    policy: str
    arm: str
    target_success_rate: float
    mean_error_cm: float
    high_percentile_error_cm: float
    max_error_cm: float
    last_second_joint_speed_radps: float
    moving_target_count: int
    desk_contact_target_count: int
    is_passing: bool


def get_reach_training_condition(training_facts: dict[str, object]) -> str:
    """학습한 방법. 어느 팔로 학습했는지(로봇 모델, 기록, 무작위로 바꿨는지)와, 실제처럼 측정한 값으로 학습했는지를
    나타낸다."""
    condition = get_training_condition(training_facts)
    task = training_facts.get("task", {})
    if task.get("is_joint_measurement_realistic", False):
        condition += MEASURED
    return condition


def make_arm_environment(
    arm: str, training_facts: dict[str, object], record_motors: MotorValues
) -> So101ReachEnvironment:
    """평가하는 팔의 환경. 로봇 모델의 팔에서만 관절의 값을 시뮬레이터의 값 그대로 준다."""
    if arm == ROBOT_FILE_ARM:
        return make_environment_for_other_arm(training_facts, ROBOT_FILE_TRAINING_MOTORS, joints_are_measured=False)
    motors = TrainingMotors(record_motors)
    if arm == RANDOMIZED_ARM:
        motors = TrainingMotors(record_motors, RANDOMIZED_ARM_SPREAD, RANDOMIZED_ARM_MAX_DELAY_PHYSICS_STEPS)
    environment = make_environment_for_other_arm(training_facts, motors, joints_are_measured=True)
    # 시드를 정해 두면, 에피소드마다 다른 팔이 어느 정책에서나 같은 순서로 나온다.
    environment.reset(seed=ARM_SEED)
    return environment


def make_policy_name(directory: Path) -> str:
    """시드의 폴더 이름만으로는 어느 정책인지 알 수 없으므로, 그 위의 폴더 이름과 함께 적는다."""
    return f"{directory.parent.name}/{directory.name}"


def make_row(done: TaskResult) -> TableRow:
    distances = numpy.array([target["final_distance_m"] for target in done.targets])
    speeds = numpy.array([target["last_second_max_joint_speed_radps"] for target in done.targets])
    desk_contact_steps = numpy.array([target["desk_contact_steps"] for target in done.targets])
    target_success_rate = float(numpy.mean(distances <= SUCCESS_THRESHOLD_M))
    return TableRow(
        trained_on=done.trained_on,
        policy=done.policy,
        arm=done.arm,
        target_success_rate=target_success_rate,
        mean_error_cm=float(numpy.mean(distances)) * CENTIMETERS_PER_METER,
        high_percentile_error_cm=float(numpy.percentile(distances, HIGH_PERCENTILE)) * CENTIMETERS_PER_METER,
        max_error_cm=float(numpy.max(distances)) * CENTIMETERS_PER_METER,
        last_second_joint_speed_radps=float(numpy.median(speeds)),
        moving_target_count=int(numpy.sum(speeds > MOVING_SPEED_THRESHOLD_RADPS)),
        desk_contact_target_count=int(numpy.sum(desk_contact_steps > 0)),
        is_passing=target_success_rate >= MIN_TARGET_SUCCESS_RATE,
    )


def evaluate_policy(job: WorkerTask) -> TaskResult:
    torch.set_num_threads(1)
    policy, metadata = load_the_policy(job.policy_directory / NAME_OF_THE_POLICY_FILE)
    environment = make_arm_environment(job.arm, metadata, job.record_motors)
    targets = []
    for episode, positions in enumerate(targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)):
        targets.extend(run_episode(policy, environment, positions, episode))
    name = make_policy_name(job.policy_directory)
    return TaskResult(get_reach_training_condition(metadata), name, job.arm, targets)


def print_row(row: TableRow) -> None:
    print(
        f"  {row.policy} | {ARM_TEXTS[row.arm]}: 목표에 도착 {row.target_success_rate * PERCENT:.1f}%, "
        f"오차 평균 {row.mean_error_cm:.2f}cm, 95번째 백분위수 {row.high_percentile_error_cm:.2f}cm | "
        f"마지막 1초의 관절 속도 {row.last_second_joint_speed_radps:.2f}rad/s"
        f"(1rad/s를 넘은 목표 {row.moving_target_count}개) | "
        f"책상에 닿은 목표 {row.desk_contact_target_count}개",
        flush=True,
    )


def read_rows(rows: list[TableRow], condition: str, arm: str) -> list[TableRow]:
    chosen = []
    for row in rows:
        if row.trained_on == condition and row.arm == arm:
            chosen.append(row)
    return chosen


def print_verdict(rows: list[TableRow]) -> None:
    print(f"[판정] 기록에 맞춘 팔에서, 목표의 {MIN_TARGET_SUCCESS_RATE * PERCENT:.0f}% 이상이 1.5cm 안에서 끝나면 통과")
    for condition in CONDITIONS:
        records_result = read_rows(rows, condition, RECORDS_ARM)
        if not records_result:
            continue
        text = []
        for arm in ARMS:
            fractions = [row.target_success_rate for row in read_rows(rows, condition, arm)]
            text.append(f"{ARM_TEXTS[arm]} {numpy.mean(fractions) * PERCENT:.1f}%")
        pass_count = sum(row.is_passing for row in records_result)
        verdict = "기준에 못 미침"
        if pass_count > len(records_result) / 2:
            verdict = "통과"
        print(
            f"  {CONDITION_TEXTS[condition]}: {', '.join(text)} (정책 {len(records_result)}개의 평균) | "
            f"통과한 정책 {pass_count} / {len(records_result)} → {verdict}"
        )


def make_bar_groups(rows: list[TableRow]) -> list[BarGroup]:
    bars = []
    for condition, color in zip(CONDITIONS, CONDITION_COLORS, strict=True):
        arm_percents = []
        for arm in ARMS:
            fractions = [row.target_success_rate for row in read_rows(rows, condition, arm)]
            arm_percents.append([fraction * PERCENT for fraction in fractions])
        bars.append(BarGroup(f"trained on: {condition.replace('robot file', 'robot model')}", color, arm_percents))
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description="팔 뻗기 정책들을 팔 3가지에서 목표 300개로 평가한다.")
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
            jobs.append(WorkerTask(directory, arm, record_motors))
    rows = []
    target_rows = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers) as pool:
        for done in pool.imap(evaluate_policy, jobs):
            row = make_row(done)
            rows.append(row)
            print_row(row)
            names = {"trained_on": done.trained_on, "policy": done.policy, "arm": done.arm}
            target_rows.extend(names | target for target in done.targets)
    print_verdict(rows)
    save_rows([asdict(row) for row in rows], arguments.output_directory / TABLE_NAME)
    save_rows(target_rows, arguments.output_directory / TARGET_TABLE_NAME)
    draw_bars(
        make_bar_groups(rows),
        "targets reached within 1.5 cm (% of 300)",
        MIN_TARGET_SUCCESS_RATE * PERCENT,
        arguments.output_directory / FIGURE_NAME,
    )


if __name__ == "__main__":
    main()
