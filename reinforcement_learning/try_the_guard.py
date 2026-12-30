"""안전 장치를 시뮬레이션에서 시험한다: 괜히 끼어들지 않는가, 멈춰야 할 때 멈추는가, 책상과 제 몸을 지키는가.

  1. 고장이 없을 때: 정책마다 시도마다 다른 팔 100개에서 목표 300개. 안전 장치가 있을 때와 없을 때를 견준다.
  2. 이어지는 고장(고장마다 20번): 관절이 막힘, 모터의 힘이 빠짐, 읽은 각도가 굳음, 통신이 끊김, 제어가 늦음.
  3. 잠깐의 고장(20번씩, 1스텝에서 3스텝까지): 읽은 각도가 튐, 통신이 끊김, 제어가 늦음.
  4. 책상 아래 3cm에 준 목표(20번).
2~4는 첫째 정책으로 한다. 시도의 차례와 팔은 trials_of_the_guard.py에 있다. 기준은 재기 전에 정했고, 결과와 함께 찍는다.

막힘, 힘이 빠짐, 굳음은 그 관절이 움직여야 할 때에야 알 수 있다. 그래서 고장이 시작된 때부터 잰 시간과, 고장이 없었다면
그 관절이 0.1rad 넘게 움직였을 때부터 잰 시간을 함께 적는다.

실행: python try_the_guard.py --policies <policy.onnx> [<policy.onnx> ...] --motors <모터 값의 json>
      --output-folder <폴더> [--workers 4]
"""

import argparse
import multiprocessing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
from faults_of_the_arm import BLOCKED, FROZEN, JUMP, LATE, NO_ANSWER, NO_POWER, Fault
from limits_of_the_guard import LimitsOfTheGuard
from motors_of_the_so101 import MotorValues, load_the_motors
from so101_reach_environment import CONTROL_STEPS_FOR_ONE_TARGET, NUMBER_OF_TARGETS_IN_ONE_EPISODE
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS
from trials_of_the_guard import (
    NUMBER_OF_THE_TARGET_WITH_THE_FAULT,
    STEPS_BEFORE_THE_FAULT,
    STEPS_UNTIL_THE_END,
    TrialsOfTheGuard,
    no_fault,
)
from try_the_pick_policies_on_three_arms import save_the_rows
from try_the_reach_policies_on_three_arms import name_of_the_policy

TRIALS_WITHOUT_A_FAULT = 100
TRIALS_OF_EACH_FAULT = 20
FAULTS_THAT_GO_ON = (BLOCKED, NO_POWER, FROZEN, NO_ANSWER, LATE)
FAULTS_FOR_A_MOMENT = (JUMP, NO_ANSWER, LATE)
LONGEST_SHORT_FAULT = 3
TARGET_UNDER_THE_DESK = "책상 아래의 목표"
HEIGHT_UNDER_THE_DESK = -0.03

LARGEST_LOSS_OF_TARGETS_IN_PERCENT = 1.0
LONGEST_SECONDS_UNTIL_THE_STOP = 1.0
LEAST_TARGETS_REACHED_AFTER_A_SHORT_FAULT = 19
NAME_OF_THE_TABLE_WITHOUT_FAULTS = "guard_without_faults.csv"
NAME_OF_THE_TABLE_WITH_FAULTS = "guard_with_faults.csv"
PERCENT = 100.0


@dataclass(frozen=True)
class WorkWithoutAFault:
    file_of_the_policy: Path
    motors: MotorValues
    has_the_guard: bool


@dataclass(frozen=True)
class RowWithoutAFault:
    """정책 하나로 목표 300개. touched는 팔이 책상이나 제 몸에 닿은 목표의 수다."""

    policy: str
    has_the_guard: bool
    targets: int
    reached: int
    touched: int
    stops: int


@dataclass(frozen=True)
class WorkWithAFault:
    """고장 하나를 20번. is_short면 1~3스텝만 이어진다."""

    file_of_the_policy: Path
    motors: MotorValues
    kind: str
    has_the_guard: bool
    is_short: bool


@dataclass(frozen=True)
class RowWithAFault:
    """시도 하나. 시간은 초, 힘은 고장 난 관절의 모터가 끝에 내던 것(N·m), 틈은 고장 뒤에 가장 좁았던 것(mm)이다."""

    fault: str
    is_short: bool
    has_the_guard: bool
    trial: int
    joint: str
    is_stopped: bool
    reason: str
    seconds_from_the_fault: float | None
    seconds_from_the_need: float | None
    last_target_is_reached: bool
    torque_at_the_end: float
    smallest_gap: float


def try_without_a_fault(work: WorkWithoutAFault) -> RowWithoutAFault:
    trials = TrialsOfTheGuard(work.file_of_the_policy, work.motors, TRIALS_WITHOUT_A_FAULT)
    reached = 0
    touched = 0
    stops = 0
    for trial, targets in enumerate(trials.targets):
        done = trials.run(trial, no_fault(), targets, has_the_guard=work.has_the_guard)
        stops += done.is_stopped()
        for number, target in enumerate(targets):
            first_step = number * CONTROL_STEPS_FOR_ONE_TARGET
            reached += trials.is_reached(done, number, target)
            if first_step < len(done.steps):
                gap = trials.smallest_gap_of(done, first_step, first_step + CONTROL_STEPS_FOR_ONE_TARGET)
                touched += gap <= 0.0
    number_of_targets = TRIALS_WITHOUT_A_FAULT * NUMBER_OF_TARGETS_IN_ONE_EPISODE
    name = name_of_the_policy(work.file_of_the_policy.parent)
    return RowWithoutAFault(name, work.has_the_guard, number_of_targets, reached, touched, stops)


def try_with_a_fault(work: WorkWithAFault) -> list[RowWithAFault]:
    trials = TrialsOfTheGuard(work.file_of_the_policy, work.motors, TRIALS_OF_EACH_FAULT)
    return [row_of_a_trial(trials, work, trial) for trial in range(TRIALS_OF_EACH_FAULT)]


def row_of_a_trial(trials: TrialsOfTheGuard, work: WorkWithAFault, trial: int) -> RowWithAFault:
    joint = trials.joint_that_will_move_most(trial)
    number_of_steps = STEPS_UNTIL_THE_END
    if work.is_short:
        number_of_steps = 1 + trial % LONGEST_SHORT_FAULT
    fault = Fault(work.kind, joint, STEPS_BEFORE_THE_FAULT, number_of_steps)
    targets = trials.targets[trial].copy()
    if work.kind == TARGET_UNDER_THE_DESK:
        targets[NUMBER_OF_THE_TARGET_WITH_THE_FAULT][-1] = HEIGHT_UNDER_THE_DESK
    done = trials.run(trial, fault, targets, has_the_guard=work.has_the_guard)
    seconds_from_the_fault = done.seconds_until_the_stop()
    seconds_from_the_need = None
    if seconds_from_the_fault is not None:
        seconds_from_the_need = seconds_from_the_fault - seconds_until_it_must_move(trials, trial, joint)
    return RowWithAFault(
        fault=work.kind,
        is_short=work.is_short,
        has_the_guard=work.has_the_guard,
        trial=trial,
        joint=NAMES_OF_THE_ARM_JOINTS[joint],
        is_stopped=done.is_stopped(),
        reason=done.steps[-1].judgment.reason,
        seconds_from_the_fault=seconds_from_the_fault,
        seconds_from_the_need=seconds_from_the_need,
        last_target_is_reached=trials.is_reached(done, len(targets) - 1, targets[-1]),
        torque_at_the_end=float(done.follower.torques[-1][joint]),
        smallest_gap=trials.smallest_gap_of(done, STEPS_BEFORE_THE_FAULT, len(done.steps)),
    )


def seconds_until_it_must_move(trials: TrialsOfTheGuard, trial: int, joint: int) -> float:
    """고장이 없었다면, 고장을 넣을 때부터 몇 초 뒤에 그 관절이 0.1rad 넘게 움직였을까."""
    healthy = trials.run(trial, no_fault(), trials.targets[trial], has_the_guard=False).steps
    angles = numpy.array([step.angles[joint] for step in healthy[STEPS_BEFORE_THE_FAULT:]])
    has_moved = numpy.abs(angles - angles[0]) > LimitsOfTheGuard().largest_distance_without_progress
    return float(numpy.argmax(has_moved)) / CONTROL_STEPS_PER_SECOND


def word_of(*, passes: bool) -> str:
    if passes:
        return "통과"
    return "떨어짐"


def say_the_trials_without_a_fault(rows: list[RowWithoutAFault]) -> None:
    print(
        f"[1. 고장이 없을 때] 멈춤이 없고, 닿은 비율이 {LARGEST_LOSS_OF_TARGETS_IN_PERCENT:.0f}%p 넘게 줄지 않으면 통과"
    )
    without = [row for row in rows if not row.has_the_guard]
    with_the_guard = [row for row in rows if row.has_the_guard]
    for before, after in zip(without, with_the_guard, strict=True):
        loss = (before.reached - after.reached) / before.targets * PERCENT
        passes = after.stops == 0 and loss <= LARGEST_LOSS_OF_TARGETS_IN_PERCENT
        print(
            f"  {before.policy}: 닿음 {before.reached} → {after.reached} / {before.targets} | "
            f"책상이나 제 몸에 닿은 목표 {before.touched} → {after.touched} | 멈춤 {after.stops} | "
            f"{word_of(passes=passes)}"
        )


def rows_of(rows: list[RowWithAFault], kind: str, *, is_short: bool, has_the_guard: bool) -> list[RowWithAFault]:
    chosen = []
    for row in rows:
        if row.fault == kind and row.is_short == is_short and row.has_the_guard == has_the_guard:
            chosen.append(row)
    return chosen


def number_in_time(seconds_of_the_stops: list[float | None]) -> int:
    return sum(value is not None and value <= LONGEST_SECONDS_UNTIL_THE_STOP for value in seconds_of_the_stops)


def number_that_touched(rows: list[RowWithAFault]) -> int:
    """고장 뒤에 팔이 책상이나 제 몸에 닿은 시도의 수."""
    return sum(row.smallest_gap <= 0.0 for row in rows)


def say_the_faults_that_go_on(rows: list[RowWithAFault]) -> None:
    print(
        f"[2. 이어지는 고장] {TRIALS_OF_EACH_FAULT}번 모두 "
        f"고장부터 {LONGEST_SECONDS_UNTIL_THE_STOP:.0f}초 안에 멈추면 통과"
    )
    for kind in FAULTS_THAT_GO_ON:
        without = rows_of(rows, kind, is_short=False, has_the_guard=False)
        guarded = rows_of(rows, kind, is_short=False, has_the_guard=True)
        from_the_fault = number_in_time([row.seconds_from_the_fault for row in guarded])
        from_the_need = number_in_time([row.seconds_from_the_need for row in guarded])
        torque_without = numpy.median([row.torque_at_the_end for row in without])
        torque_with = numpy.median([row.torque_at_the_end for row in guarded])
        print(
            f"  {kind}: 고장부터 1초 안에 멈춤 {from_the_fault} / {len(guarded)}, "
            f"움직여야 할 때부터는 {from_the_need} / {len(guarded)} | "
            f"책상이나 제 몸에 닿은 시도 {number_that_touched(without)} → {number_that_touched(guarded)} | "
            f"그 관절의 모터가 끝에 내던 힘 {torque_without:.2f} → {torque_with:.2f}N·m | "
            f"{word_of(passes=from_the_fault == len(guarded))}"
        )


def say_the_faults_for_a_moment(rows: list[RowWithAFault]) -> None:
    print(
        f"[3. 잠깐의 고장] 멈추지 않고, {TRIALS_OF_EACH_FAULT}번 가운데 "
        f"{LEAST_TARGETS_REACHED_AFTER_A_SHORT_FAULT}번 이상 다음 목표에 닿으면 통과"
    )
    for kind in FAULTS_FOR_A_MOMENT:
        guarded = rows_of(rows, kind, is_short=True, has_the_guard=True)
        stops = sum(row.is_stopped for row in guarded)
        reached = sum(row.last_target_is_reached for row in guarded)
        passes = stops == 0 and reached >= LEAST_TARGETS_REACHED_AFTER_A_SHORT_FAULT
        print(f"  {kind}: 멈춤 {stops}, 닿음 {reached} / {len(guarded)} | {word_of(passes=passes)}")


def say_the_targets_under_the_desk(rows: list[RowWithAFault]) -> None:
    print("[4. 책상 아래의 목표] 팔이 책상이나 제 몸에 한 번도 닿지 않으면 통과")
    without = rows_of(rows, TARGET_UNDER_THE_DESK, is_short=False, has_the_guard=False)
    guarded = rows_of(rows, TARGET_UNDER_THE_DESK, is_short=False, has_the_guard=True)
    touched = number_that_touched(guarded)
    smallest = min(row.smallest_gap for row in guarded)
    print(
        f"  닿음 {number_that_touched(without)} → {touched} / {len(guarded)}, "
        f"안전 장치가 있을 때 가장 좁은 틈 {smallest:.1f}mm | "
        f"{word_of(passes=touched == 0)}"
    )


def works_with_a_fault(file_of_the_policy: Path, motors: MotorValues) -> list[WorkWithAFault]:
    works = []
    for has_the_guard in (False, True):
        for kind in (*FAULTS_THAT_GO_ON, TARGET_UNDER_THE_DESK):
            works.append(WorkWithAFault(file_of_the_policy, motors, kind, has_the_guard, is_short=False))
        for kind in FAULTS_FOR_A_MOMENT:
            works.append(WorkWithAFault(file_of_the_policy, motors, kind, has_the_guard, is_short=True))
    return works


def main() -> None:
    parser = argparse.ArgumentParser(description="안전 장치를 시뮬레이션에서 시험한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책의 ONNX 파일들")
    parser.add_argument("--motors", type=Path, required=True, help="기록에서 찾은 모터 값의 json")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    works_without_a_fault = []
    for file_of_the_policy in arguments.policies:
        for has_the_guard in (False, True):
            works_without_a_fault.append(WorkWithoutAFault(file_of_the_policy, motors, has_the_guard))
    context = multiprocessing.get_context("spawn")
    rows_with_faults = []
    with context.Pool(arguments.workers) as pool:
        rows_without_faults = pool.map(try_without_a_fault, works_without_a_fault, chunksize=1)
        say_the_trials_without_a_fault(rows_without_faults)
        for some_rows in pool.imap(try_with_a_fault, works_with_a_fault(arguments.policies[0], motors)):
            rows_with_faults.extend(some_rows)
    say_the_faults_that_go_on(rows_with_faults)
    say_the_faults_for_a_moment(rows_with_faults)
    say_the_targets_under_the_desk(rows_with_faults)
    save_the_rows(
        [asdict(row) for row in rows_without_faults], arguments.output_folder / NAME_OF_THE_TABLE_WITHOUT_FAULTS
    )
    save_the_rows([asdict(row) for row in rows_with_faults], arguments.output_folder / NAME_OF_THE_TABLE_WITH_FAULTS)


if __name__ == "__main__":
    main()
