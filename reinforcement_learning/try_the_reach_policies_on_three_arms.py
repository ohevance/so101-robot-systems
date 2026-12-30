"""팔 뻗기 정책들을 세 팔에서 목표 300개로 시험한다. 실제 팔로 가져갈 정책을 고르는 시험이다.

  1. 로봇 파일의 팔: 지금까지의 평가와 같다. 관측의 관절 값은 시뮬레이터의 값 그대로다.
  2. 기록의 팔: 모터의 값을 실제 팔의 기록에서 찾은 팔이다(identify_the_motors_of_the_so101.py). 배울 때 쓴 것과 다른
     절반의 기록에서 찾은 값을 쓴다. 관측의 관절 값은 실제 팔에서 읽을 수 있는 것만 준다(각도는 센서의 한 칸으로 반올림,
     속도는 앞 스텝과의 차이).
  3. 시도마다 다른 팔: 2와 같고, 기록의 값을 에피소드마다 1/1.5배에서 1.5배 사이로 새로 뽑는다.

판정은 기록의 팔에서 한다. 기준은 재기 전에 정한 것이다: 목표 300개 가운데 95% 이상이 1.5cm 안에서 끝나면 통과다.
배운 방법마다, 정책의 절반보다 많이 통과하면 그 방법은 된 것으로 본다.
실제 팔에 올리기 전에 알아야 하는 둘을 함께 센다: 팔이 책상에 닿은 목표와, 끝의 1초에도 관절이 빨리 움직인 목표(떨림).

실행: python try_the_reach_policies_on_three_arms.py --policies <정책 폴더> [<정책 폴더> ...]
      --motors <시험에 쓰는 모터 값의 json> --output-folder <폴더> [--workers 10]
"""

import argparse
import multiprocessing
import multiprocessing.pool
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from bars_of_the_arms import GroupOfBars, draw_the_bars
from count_the_desk_contacts_of_the_reach_evaluation import SPEED_THAT_COUNTS_AS_STILL_MOVING, rows_of_one_episode
from motors_of_the_so101 import TRAINING_WITH_THE_ROBOT_FILE, MotorsOfTheTraining, MotorValues, load_the_motors
from so101_reach_environment import LARGEST_ERROR_OF_A_SUCCESS_IN_METERS, So101ReachEnvironment
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    PERCENT_OF_THE_HIGH_END,
    environment_on_another_arm,
    load_the_policy,
    targets_of_the_evaluation,
)
from try_the_pick_policies_on_three_arms import (
    ARM_OF_EACH_TRIAL,
    ARM_OF_THE_RECORDS,
    ARM_OF_THE_ROBOT_FILE,
    ARMS,
    COLORS_OF_THE_CONDITIONS,
    LONGEST_DELAY_OF_THE_ARM_OF_EACH_TRIAL,
    SEED_OF_THE_ARMS,
    SPREAD_OF_THE_ARM_OF_EACH_TRIAL,
    TRAINED_ON_THE_RECORDS,
    TRAINED_ON_THE_RECORDS_SHAKEN,
    TRAINED_ON_THE_ROBOT_FILE,
    WORDS_OF_THE_ARMS,
    condition_of,
    save_the_rows,
)

LEAST_SHARE_OF_THE_TARGETS = 0.95
EPISODES_OF_THE_EVALUATION = 100
MEASURED = ", measured"
TRAINED_ON_MEASURED_VALUES = TRAINED_ON_THE_RECORDS_SHAKEN + MEASURED
CONDITIONS = (
    TRAINED_ON_THE_ROBOT_FILE,
    TRAINED_ON_THE_RECORDS,
    TRAINED_ON_THE_RECORDS_SHAKEN,
    TRAINED_ON_MEASURED_VALUES,
)
WORDS_OF_THE_CONDITIONS = {
    TRAINED_ON_THE_ROBOT_FILE: "로봇 파일의 팔로 배움",
    TRAINED_ON_THE_RECORDS: "기록의 팔로 배움",
    TRAINED_ON_THE_RECORDS_SHAKEN: "기록의 팔을 바꿔 가며 배움",
    TRAINED_ON_MEASURED_VALUES: "기록의 팔을 바꿔 가며, 실제처럼 잰 값으로 배움",
}
NAME_OF_THE_TABLE = "reach_policies_on_three_arms.csv"
NAME_OF_THE_TABLE_OF_THE_TARGETS = "reach_targets_on_three_arms.csv"
NAME_OF_THE_PICTURE = "reach_policies_on_three_arms.png"
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


@dataclass(frozen=True)
class WorkOfAHelper:
    """일꾼 하나가 맡는 것: 정책 하나를 한 팔에서 목표 300개."""

    folder_of_the_policy: Path
    arm: str
    motors_of_the_records: MotorValues


@dataclass(frozen=True)
class ResultOfTheWork:
    """정책 하나가 한 팔에서 목표마다 낸 값(rows_of_one_episode가 만드는 줄)."""

    trained_on: str
    policy: str
    arm: str
    targets: list[dict[str, float]]


@dataclass(frozen=True)
class RowOfTheTable:
    """정책 하나가 한 팔에서 낸 결과. 거리의 단위는 cm, 속도의 단위는 rad/s다."""

    trained_on: str
    policy: str
    arm: str
    share_of_the_targets_reached: float
    mean_error: float
    high_end_of_the_error: float
    largest_error: float
    speed_of_the_joints_in_the_last_second: float
    targets_that_still_moved: int
    targets_that_touched_the_desk: int
    passes: bool


def condition_of_a_reach_policy(facts_of_the_training: dict[str, object]) -> str:
    """배운 방법. 팔(로봇 파일, 기록, 바꿨는가)에, 실제처럼 잰 값으로 배웠는가를 더한다."""
    condition = condition_of(facts_of_the_training)
    task = facts_of_the_training.get("task", {})
    if task.get("joints_are_measured_as_on_the_real_arm", False):
        condition += MEASURED
    return condition


def environment_of_the_arm(
    arm: str, facts_of_the_training: dict[str, object], motors_of_the_records: MotorValues
) -> So101ReachEnvironment:
    """시험하는 팔의 환경. 로봇 파일의 팔에서만 관절의 값을 시뮬레이터의 값 그대로 준다."""
    if arm == ARM_OF_THE_ROBOT_FILE:
        return environment_on_another_arm(
            facts_of_the_training, TRAINING_WITH_THE_ROBOT_FILE, joints_are_measured=False
        )
    motors = MotorsOfTheTraining(motors_of_the_records)
    if arm == ARM_OF_EACH_TRIAL:
        motors = MotorsOfTheTraining(
            motors_of_the_records, SPREAD_OF_THE_ARM_OF_EACH_TRIAL, LONGEST_DELAY_OF_THE_ARM_OF_EACH_TRIAL
        )
    environment = environment_on_another_arm(facts_of_the_training, motors, joints_are_measured=True)
    # 시드를 정해 두면 시도마다 다른 팔이 어느 정책에게나 같은 차례로 나온다.
    environment.reset(seed=SEED_OF_THE_ARMS)
    return environment


def name_of_the_policy(folder: Path) -> str:
    """시드의 폴더 이름만으로는 어느 것인지 알 수 없으므로, 그 위의 폴더 이름과 함께 적는다."""
    return f"{folder.parent.name}/{folder.name}"


def row_of(done: ResultOfTheWork) -> RowOfTheTable:
    distances = numpy.array([target["distance_at_the_end"] for target in done.targets])
    speeds = numpy.array([target["largest_speed_in_the_last_second"] for target in done.targets])
    steps_on_the_desk = numpy.array([target["steps_on_the_desk"] for target in done.targets])
    share_of_the_targets_reached = float(numpy.mean(distances <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS))
    return RowOfTheTable(
        trained_on=done.trained_on,
        policy=done.policy,
        arm=done.arm,
        share_of_the_targets_reached=share_of_the_targets_reached,
        mean_error=float(numpy.mean(distances)) * CENTIMETERS_PER_METER,
        high_end_of_the_error=float(numpy.percentile(distances, PERCENT_OF_THE_HIGH_END)) * CENTIMETERS_PER_METER,
        largest_error=float(numpy.max(distances)) * CENTIMETERS_PER_METER,
        speed_of_the_joints_in_the_last_second=float(numpy.median(speeds)),
        targets_that_still_moved=int(numpy.sum(speeds > SPEED_THAT_COUNTS_AS_STILL_MOVING)),
        targets_that_touched_the_desk=int(numpy.sum(steps_on_the_desk > 0)),
        passes=share_of_the_targets_reached >= LEAST_SHARE_OF_THE_TARGETS,
    )


def try_a_policy(work: WorkOfAHelper) -> ResultOfTheWork:
    torch.set_num_threads(1)
    policy, facts = load_the_policy(work.folder_of_the_policy / NAME_OF_THE_POLICY_FILE)
    environment = environment_of_the_arm(work.arm, facts, work.motors_of_the_records)
    targets = []
    for episode, positions in enumerate(targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)):
        targets.extend(rows_of_one_episode(policy, environment, positions, episode))
    name = name_of_the_policy(work.folder_of_the_policy)
    return ResultOfTheWork(condition_of_a_reach_policy(facts), name, work.arm, targets)


def say_a_row(row: RowOfTheTable) -> None:
    print(
        f"  {row.policy} | {WORDS_OF_THE_ARMS[row.arm]}: 닿음 {row.share_of_the_targets_reached * PERCENT:.1f}%, "
        f"오차 평균 {row.mean_error:.2f}cm, 95%가 {row.high_end_of_the_error:.2f}cm 안 | "
        f"끝의 1초에 관절 속도 {row.speed_of_the_joints_in_the_last_second:.2f}rad/s"
        f"(1rad/s를 넘은 목표 {row.targets_that_still_moved}개) | "
        f"책상에 닿은 목표 {row.targets_that_touched_the_desk}개",
        flush=True,
    )


def rows_of(rows: list[RowOfTheTable], condition: str, arm: str) -> list[RowOfTheTable]:
    chosen = []
    for row in rows:
        if row.trained_on == condition and row.arm == arm:
            chosen.append(row)
    return chosen


def say_the_judgment(rows: list[RowOfTheTable]) -> None:
    print(f"[판정] 기록의 팔에서, 목표의 {LEAST_SHARE_OF_THE_TARGETS * PERCENT:.0f}% 이상이 1.5cm 안에서 끝나면 통과")
    for condition in CONDITIONS:
        on_the_records = rows_of(rows, condition, ARM_OF_THE_RECORDS)
        if not on_the_records:
            continue
        words = []
        for arm in ARMS:
            shares = [row.share_of_the_targets_reached for row in rows_of(rows, condition, arm)]
            words.append(f"{WORDS_OF_THE_ARMS[arm]} {numpy.mean(shares) * PERCENT:.1f}%")
        number_of_passes = sum(row.passes for row in on_the_records)
        verdict = "안 됨"
        if number_of_passes > len(on_the_records) / 2:
            verdict = "됨"
        print(
            f"  {WORDS_OF_THE_CONDITIONS[condition]}: {', '.join(words)} (정책 {len(on_the_records)}개의 평균) | "
            f"통과 {number_of_passes} / {len(on_the_records)} → {verdict}"
        )


def bars_of(rows: list[RowOfTheTable]) -> list[GroupOfBars]:
    bars = []
    for condition, color in zip(CONDITIONS, COLORS_OF_THE_CONDITIONS, strict=True):
        percents_of_the_arms = []
        for arm in ARMS:
            shares = [row.share_of_the_targets_reached for row in rows_of(rows, condition, arm)]
            percents_of_the_arms.append([share * PERCENT for share in shares])
        bars.append(GroupOfBars(f"trained on: {condition}", color, percents_of_the_arms))
    return bars


def main() -> None:
    parser = argparse.ArgumentParser(description="팔 뻗기 정책들을 세 팔에서 목표 300개로 시험한다.")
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
            works.append(WorkOfAHelper(folder, arm, motors_of_the_records))
    rows = []
    rows_of_the_targets = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers) as pool:
        for done in pool.imap(try_a_policy, works):
            row = row_of(done)
            rows.append(row)
            say_a_row(row)
            names = {"trained_on": done.trained_on, "policy": done.policy, "arm": done.arm}
            rows_of_the_targets.extend(names | target for target in done.targets)
    say_the_judgment(rows)
    save_the_rows([asdict(row) for row in rows], arguments.output_folder / NAME_OF_THE_TABLE)
    save_the_rows(rows_of_the_targets, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_TARGETS)
    draw_the_bars(
        bars_of(rows),
        "targets reached within 1.5 cm (% of 300)",
        LEAST_SHARE_OF_THE_TARGETS * PERCENT,
        arguments.output_folder / NAME_OF_THE_PICTURE,
    )


if __name__ == "__main__":
    main()
