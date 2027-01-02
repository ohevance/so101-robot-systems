"""안전 장치를 시뮬레이션에서 평가한다: 필요 없을 때 개입하지 않는지, 멈춰야 할 때 멈추는지, 책상과 자기 몸에 닿지
않는지.

  1. 고장이 없을 때: 정책마다, 에피소드마다 다른 팔 100개에서 목표 300개. 안전 장치가 있을 때와 없을 때를 비교한다.
  2. 계속되는 고장(고장마다 20번): 관절이 막힘, 모터의 힘이 빠짐, 읽은 각도가 바뀌지 않음, 통신이 끊김, 제어가 늦음.
  3. 잠깐의 고장(20번씩, 1스텝에서 3스텝까지): 읽은 각도가 튐, 통신이 끊김, 제어가 늦음.
  4. 책상 아래 3cm에 준 목표(20번).
2~4는 첫 번째 정책으로 한다. 에피소드의 순서와 팔은 guard_episodes.py에 있다. 합격 기준은 측정하기 전에 정했고, 결과와
함께 출력한다.

관절이 막히거나, 힘이 빠지거나, 읽은 각도가 바뀌지 않는 고장은 그 관절이 움직여야 할 때에야 알 수 있다. 그래서 고장이
시작된 시점부터 측정한 시간과, 고장이 없었다면 그 관절이 0.1rad 넘게 움직였을 시점부터 측정한 시간을 함께 적는다.

실행: python evaluate_guard.py --policies <policy.onnx> [<policy.onnx> ...] --motors <모터 값의 json>
      --output-directory <폴더> [--workers 4]
"""

import argparse
import multiprocessing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
from arm_faults import BLOCKED, FROZEN, JUMP, LATE, NO_ANSWER, NO_POWER, Fault
from evaluate_pick_policies_on_three_arms import save_rows
from evaluate_reach_policies_on_three_arms import make_policy_name
from guard_episodes import (
    FAULT_TARGET_INDEX,
    MAX_EPISODE_STEP_COUNT,
    STEPS_BEFORE_FAULT,
    GuardEpisodeRunner,
    make_no_fault,
)
from guard_limits import GuardLimits
from motors_of_the_so101 import MotorValues, load_the_motors
from so101_reach_environment import CONTROL_STEPS_PER_TARGET, NUMBER_OF_TARGETS_IN_ONE_EPISODE
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

FAULT_FREE_EPISODE_COUNT = 100
EPISODES_PER_FAULT = 20
PERMANENT_FAULTS = (BLOCKED, NO_POWER, FROZEN, NO_ANSWER, LATE)
TEMPORARY_FAULTS = (JUMP, NO_ANSWER, LATE)
MAX_TEMPORARY_FAULT_STEPS = 3
TARGET_UNDER_DESK = "책상 아래의 목표"
HEIGHT_UNDER_DESK_M = -0.03

MAX_TARGET_LOSS_PERCENT = 1.0
MAX_TIME_TO_STOP_S = 1.0
MIN_TARGETS_REACHED_AFTER_TEMPORARY_FAULT = 19
FAULT_FREE_TABLE_NAME = "guard_without_faults.csv"
FAULT_TABLE_NAME = "guard_with_faults.csv"
PERCENT = 100.0


@dataclass(frozen=True)
class FaultFreeTask:
    policy_file: Path
    motors: MotorValues
    has_guard: bool


@dataclass(frozen=True)
class FaultFreeRow:
    """정책 하나로 실행한 목표 300개의 결과. touched_count는 팔이 책상이나 자기 몸에 닿은 목표의 수다."""

    policy: str
    has_guard: bool
    target_count: int
    reached_count: int
    touched_count: int
    stop_count: int


@dataclass(frozen=True)
class FaultTask:
    """고장 하나를 20번 실행하는 일. is_short이면 고장이 1~3스텝만 계속된다."""

    policy_file: Path
    motors: MotorValues
    kind: str
    has_guard: bool
    is_short: bool


@dataclass(frozen=True)
class FaultRow:
    """에피소드 하나의 결과. 시간은 초, 토크는 고장 난 관절의 모터가 마지막에 내던 것(N·m), 틈은 고장 뒤에 가장 좁았던
    것(mm)이다."""

    fault: str
    is_short: bool
    has_guard: bool
    episode: int
    joint: str
    is_stopped: bool
    reason: str
    time_from_fault_s: float | None
    time_from_need_s: float | None
    is_last_target_reached: bool
    final_torque_nm: float
    min_gap_mm: float


def run_without_fault(job: FaultFreeTask) -> FaultFreeRow:
    episodes = GuardEpisodeRunner(job.policy_file, job.motors, FAULT_FREE_EPISODE_COUNT)
    reached = 0
    touched = 0
    stops = 0
    for episode, targets in enumerate(episodes.targets):
        done = episodes.run(episode, make_no_fault(), targets, has_guard=job.has_guard)
        stops += done.is_stopped()
        for target_index, target in enumerate(targets):
            first_step = target_index * CONTROL_STEPS_PER_TARGET
            reached += episodes.is_reached(done, target_index, target)
            if first_step < len(done.steps):
                gap = episodes.compute_min_gap(done, first_step, first_step + CONTROL_STEPS_PER_TARGET)
                touched += gap <= 0.0
    target_count = FAULT_FREE_EPISODE_COUNT * NUMBER_OF_TARGETS_IN_ONE_EPISODE
    name = make_policy_name(job.policy_file.parent)
    return FaultFreeRow(name, job.has_guard, target_count, reached, touched, stops)


def run_with_fault(job: FaultTask) -> list[FaultRow]:
    episodes = GuardEpisodeRunner(job.policy_file, job.motors, EPISODES_PER_FAULT)
    return [make_episode_row(episodes, job, episode) for episode in range(EPISODES_PER_FAULT)]


def make_episode_row(episodes: GuardEpisodeRunner, job: FaultTask, episode: int) -> FaultRow:
    joint = episodes.find_most_moving_joint(episode)
    step_count = MAX_EPISODE_STEP_COUNT
    if job.is_short:
        step_count = 1 + episode % MAX_TEMPORARY_FAULT_STEPS
    fault = Fault(job.kind, joint, STEPS_BEFORE_FAULT, step_count)
    targets = episodes.targets[episode].copy()
    if job.kind == TARGET_UNDER_DESK:
        targets[FAULT_TARGET_INDEX][-1] = HEIGHT_UNDER_DESK_M
    done = episodes.run(episode, fault, targets, has_guard=job.has_guard)
    time_from_fault_s = done.compute_time_to_stop_s()
    time_from_need_s = None
    if time_from_fault_s is not None:
        time_from_need_s = time_from_fault_s - compute_time_until_motion_s(episodes, episode, joint)
    return FaultRow(
        fault=job.kind,
        is_short=job.is_short,
        has_guard=job.has_guard,
        episode=episode,
        joint=NAMES_OF_THE_ARM_JOINTS[joint],
        is_stopped=done.is_stopped(),
        reason=done.steps[-1].judgment.reason,
        time_from_fault_s=time_from_fault_s,
        time_from_need_s=time_from_need_s,
        is_last_target_reached=episodes.is_reached(done, len(targets) - 1, targets[-1]),
        final_torque_nm=float(done.follower.torques[-1][joint]),
        min_gap_mm=episodes.compute_min_gap(done, STEPS_BEFORE_FAULT, len(done.steps)),
    )


def compute_time_until_motion_s(episodes: GuardEpisodeRunner, episode: int, joint: int) -> float:
    """고장이 없었다면, 고장을 일으킬 시점부터 몇 초 뒤에 그 관절이 0.1rad 넘게 움직였을지 계산한다."""
    healthy = episodes.run(episode, make_no_fault(), episodes.targets[episode], has_guard=False).steps
    angles = numpy.array([step.angles[joint] for step in healthy[STEPS_BEFORE_FAULT:]])
    has_moved = numpy.abs(angles - angles[0]) > GuardLimits().max_stalled_distance_rad
    return float(numpy.argmax(has_moved)) / CONTROL_STEPS_PER_SECOND


def format_verdict(*, is_passing: bool) -> str:
    if is_passing:
        return "통과"
    return "기준에 못 미침"


def print_fault_free_episodes(rows: list[FaultFreeRow]) -> None:
    print(f"[1. 고장이 없을 때] 멈춤이 없고, 닿은 비율이 {MAX_TARGET_LOSS_PERCENT:.0f}%p 넘게 줄지 않으면 통과")
    unguarded_rows = [row for row in rows if not row.has_guard]
    guarded_rows = [row for row in rows if row.has_guard]
    for before, after in zip(unguarded_rows, guarded_rows, strict=True):
        loss = (before.reached_count - after.reached_count) / before.target_count * PERCENT
        is_passing = after.stop_count == 0 and loss <= MAX_TARGET_LOSS_PERCENT
        print(
            f"  {before.policy}: 닿음 {before.reached_count} → {after.reached_count} / {before.target_count} | "
            f"책상이나 자기 몸에 닿은 목표 {before.touched_count} → {after.touched_count} | 멈춤 {after.stop_count} | "
            f"{format_verdict(is_passing=is_passing)}"
        )


def read_rows(rows: list[FaultRow], kind: str, *, is_short: bool, has_guard: bool) -> list[FaultRow]:
    chosen = []
    for row in rows:
        if row.fault == kind and row.is_short == is_short and row.has_guard == has_guard:
            chosen.append(row)
    return chosen


def count_stopped_in_time(stop_times_s: list[float | None]) -> int:
    return sum(value is not None and value <= MAX_TIME_TO_STOP_S for value in stop_times_s)


def count_contacts(rows: list[FaultRow]) -> int:
    """고장 뒤에 팔이 책상이나 자기 몸에 닿은 에피소드의 수."""
    return sum(row.min_gap_mm <= 0.0 for row in rows)


def print_permanent_faults(rows: list[FaultRow]) -> None:
    print(f"[2. 계속되는 고장] {EPISODES_PER_FAULT}번 모두 고장부터 {MAX_TIME_TO_STOP_S:.0f}초 안에 멈추면 통과")
    for kind in PERMANENT_FAULTS:
        unguarded_rows = read_rows(rows, kind, is_short=False, has_guard=False)
        guarded = read_rows(rows, kind, is_short=False, has_guard=True)
        after_fault = count_stopped_in_time([row.time_from_fault_s for row in guarded])
        after_need = count_stopped_in_time([row.time_from_need_s for row in guarded])
        torque_without_guard = numpy.median([row.final_torque_nm for row in unguarded_rows])
        torque_with_guard = numpy.median([row.final_torque_nm for row in guarded])
        print(
            f"  {kind}: 고장부터 1초 안에 멈춤 {after_fault} / {len(guarded)}, "
            f"움직여야 할 때부터는 {after_need} / {len(guarded)} | "
            f"책상이나 자기 몸에 닿은 에피소드 {count_contacts(unguarded_rows)} → {count_contacts(guarded)} | "
            f"그 관절의 모터가 마지막에 내던 힘 {torque_without_guard:.2f} → {torque_with_guard:.2f}N·m | "
            f"{format_verdict(is_passing=after_fault == len(guarded))}"
        )


def print_temporary_faults(rows: list[FaultRow]) -> None:
    print(
        f"[3. 잠깐의 고장] 멈추지 않고, {EPISODES_PER_FAULT}번 가운데 "
        f"{MIN_TARGETS_REACHED_AFTER_TEMPORARY_FAULT}번 이상 다음 목표에 닿으면 통과"
    )
    for kind in TEMPORARY_FAULTS:
        guarded = read_rows(rows, kind, is_short=True, has_guard=True)
        stops = sum(row.is_stopped for row in guarded)
        reached = sum(row.is_last_target_reached for row in guarded)
        is_passing = stops == 0 and reached >= MIN_TARGETS_REACHED_AFTER_TEMPORARY_FAULT
        print(
            f"  {kind}: 멈춤 {stops}, 목표에 도착 {reached} / {len(guarded)} | {format_verdict(is_passing=is_passing)}"
        )


def print_targets_under_desk(rows: list[FaultRow]) -> None:
    print("[4. 책상 아래의 목표] 팔이 책상이나 자기 몸에 한 번도 닿지 않으면 통과")
    unguarded_rows = read_rows(rows, TARGET_UNDER_DESK, is_short=False, has_guard=False)
    guarded = read_rows(rows, TARGET_UNDER_DESK, is_short=False, has_guard=True)
    touched = count_contacts(guarded)
    narrowest_gap_mm = min(row.min_gap_mm for row in guarded)
    print(
        f"  닿음 {count_contacts(unguarded_rows)} → {touched} / {len(guarded)}, "
        f"안전 장치가 있을 때 가장 좁은 틈 {narrowest_gap_mm:.1f}mm | "
        f"{format_verdict(is_passing=touched == 0)}"
    )


def make_fault_tasks(policy_file: Path, motors: MotorValues) -> list[FaultTask]:
    jobs = []
    for has_guard in (False, True):
        for kind in (*PERMANENT_FAULTS, TARGET_UNDER_DESK):
            jobs.append(FaultTask(policy_file, motors, kind, has_guard, is_short=False))
        for kind in TEMPORARY_FAULTS:
            jobs.append(FaultTask(policy_file, motors, kind, has_guard, is_short=True))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="안전 장치를 시뮬레이션에서 평가한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책의 ONNX 파일들")
    parser.add_argument("--motors", type=Path, required=True, help="기록에서 찾은 모터 값의 json")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    fault_free_tasks = []
    for policy_file in arguments.policies:
        for has_guard in (False, True):
            fault_free_tasks.append(FaultFreeTask(policy_file, motors, has_guard))
    context = multiprocessing.get_context("spawn")
    fault_rows = []
    with context.Pool(arguments.workers) as pool:
        fault_free_rows = pool.map(run_without_fault, fault_free_tasks, chunksize=1)
        print_fault_free_episodes(fault_free_rows)
        for some_rows in pool.imap(run_with_fault, make_fault_tasks(arguments.policies[0], motors)):
            fault_rows.extend(some_rows)
    print_permanent_faults(fault_rows)
    print_temporary_faults(fault_rows)
    print_targets_under_desk(fault_rows)
    save_rows([asdict(row) for row in fault_free_rows], arguments.output_directory / FAULT_FREE_TABLE_NAME)
    save_rows([asdict(row) for row in fault_rows], arguments.output_directory / FAULT_TABLE_NAME)


if __name__ == "__main__":
    main()
