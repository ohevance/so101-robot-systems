#!/usr/bin/env python3
"""정책이 블록을 집어 상자에 넣는지 여러 번 해 보고, 시도마다의 결과와 걸린 시간을 표로 남기는 노드.

시도 하나의 차례. 정책을 깨우고 쉬게 하는 일은 감독에게, 팔을 옮기는 일은 옮기는 노드에 부탁한다.
  정책을 쉬게 한다 → 팔을 시작 자세로 옮긴다 → 블록을 놓는다 → 정책을 깨운다
  → 블록이 상자 안에 1초 있으면 성공, 40초가 지나면 실패

실행: ros2 run so101_nodes run_the_trials.py --ros-args -p trials_on_each_place:=10 -p folder:=/결과를/둘/폴더
"""

import csv
import sys
from pathlib import Path

import numpy
import rclpy
from action_msgs.msg import GoalStatus
from node_that_asks_others import SECONDS_TO_WAIT_FOR_THE_OTHERS, NodeThatAsksOthers, WorkCannotGoOnError
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from so101_interfaces.action import MoveToTheStartPose
from so101_interfaces.msg import ArmReport, BlockJudgment, SupervisorState
from so101_interfaces.srv import PlaceTheBlock
from so101_pick_policy import TrialToRun, trials_of_the_evaluation
from so101_table_environment import SECONDS_OF_ONE_TRIAL, SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from std_srvs.srv import SetBool
from trials_on_the_running_arm import (
    LONGEST_CYCLE_IN_MS,
    NAME_OF_THE_SUMMARY,
    RecordOfATrial,
    summary_of,
    text_of_the_summary,
    write_the_records,
)
from what_the_messages_say import nanoseconds_of

MESSAGES_KEPT = 200
NANOSECONDS_IN_A_MILLISECOND = 1_000_000
FOR_THOSE_WHO_COME_LATER = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class TimesOfTheControl:
    """정책이 팔을 움직이는 동안의 시간을 팔의 보고에서 모은다."""

    def __init__(self) -> None:
        self.pictures_to_motors_ms: list[float] = []
        self.cycles_ms: list[float] = []
        self.reports_missed = 0
        self._last_report: ArmReport | None = None
        self._last_sequence = 0

    def look_at(self, report: ArmReport, *, is_of_the_policy: bool) -> None:
        if self._last_report is not None:
            self._look_at_the_cycle_between(self._last_report, report)
        self._last_report = report
        if is_of_the_policy and report.sequence != self._last_sequence:
            self._last_sequence = report.sequence
            time_from_the_picture_ns = nanoseconds_of(report.time_the_targets_were_sent) - nanoseconds_of(
                report.time_of_the_observation
            )
            self.pictures_to_motors_ms.append(time_from_the_picture_ns / NANOSECONDS_IN_A_MILLISECOND)

    def _look_at_the_cycle_between(self, before: ArmReport, after: ArmReport) -> None:
        """이웃한 두 주기의 보고가 모두 왔을 때만 간격을 잰다. 보고가 빠진 것을 늦은 주기로 세지 않으려는 것이다."""
        cycles_between = after.cycle - before.cycle
        if cycles_between == 1:
            time_between_ns = nanoseconds_of(after.header.stamp) - nanoseconds_of(before.header.stamp)
            self.cycles_ms.append(time_between_ns / NANOSECONDS_IN_A_MILLISECOND)
        else:
            self.reports_missed += cycles_between - 1


class RunnerOfTheTrials(NodeThatAsksOthers):
    """팔의 보고와 블록의 판정을 받아 두고, 다른 노드에 부탁한다."""

    def __init__(self) -> None:
        super().__init__("run_the_trials")
        self.trials_on_each_place = int(self.declare_parameter("trials_on_each_place", 10).value)
        self.folder = Path(self.declare_parameter("folder", "/tmp/so101_trials").value)
        self.report: ArmReport | None = None
        self.judgment: BlockJudgment | None = None
        self.state_of_the_system: SupervisorState | None = None
        self.highest_place_of_the_block = 0.0
        self.times: TimesOfTheControl | None = None
        self.time_the_policy_woke_ns = 0
        self.place_the_block = self.create_client(PlaceTheBlock, "/simulation/place_the_block")
        self.let_the_policy_drive = self.create_client(SetBool, "/supervisor_of_the_arm/let_the_policy_drive")
        self.move_to_the_start_pose = ActionClient(self, MoveToTheStartPose, "/mover_of_the_arm/move_to_the_start_pose")
        self.create_subscription(ArmReport, "/arm_controller/report", self._keep_the_report, MESSAGES_KEPT)
        self.create_subscription(
            SupervisorState, "/supervisor_of_the_arm/state", self._keep_the_state, FOR_THOSE_WHO_COME_LATER
        )
        self.create_subscription(BlockJudgment, "/simulation/judgment", self._keep_the_judgment, MESSAGES_KEPT)

    def system_is_ready(self) -> bool:
        return self.state_of_the_system is not None and self.state_of_the_system.state == SupervisorState.READY

    def _keep_the_report(self, report: ArmReport) -> None:
        self.report = report
        if self.times is not None:
            self.times.look_at(report, is_of_the_policy=report.session >= self.time_the_policy_woke_ns)

    def _keep_the_state(self, state: SupervisorState) -> None:
        self.state_of_the_system = state

    def _keep_the_judgment(self, judgment: BlockJudgment) -> None:
        self.judgment = judgment
        self.highest_place_of_the_block = max(self.highest_place_of_the_block, judgment.place_of_the_block.z)


def main() -> int:
    rclpy.init()
    runner = RunnerOfTheTrials()
    runner.folder.mkdir(parents=True, exist_ok=True)
    trials = trials_of_the_evaluation(runner.trials_on_each_place)
    records = []
    times_of_every_trial = []
    try:
        wait_until_the_system_is_ready(runner)
        for number, trial in enumerate(trials, start=1):
            record, times = run_one(runner, number, trial)
            records.append(record)
            times_of_every_trial.append(times)
            # 도중에 멈춰도 그때까지 잰 것은 남게, 시도가 끝날 때마다 새로 쓴다.
            write_what_was_measured(runner.folder, records, times_of_every_trial)
            print(line_about(record, len(trials)), flush=True)
        let_the_policy_rest(runner)
    except WorkCannotGoOnError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    finally:
        rclpy.try_shutdown()
    print((runner.folder / NAME_OF_THE_SUMMARY).read_text(encoding="utf-8"))
    return 0


def run_one(runner: RunnerOfTheTrials, number: int, trial: TrialToRun) -> tuple[RecordOfATrial, TimesOfTheControl]:
    let_the_policy_rest(runner)
    move_to_the_start_pose(runner)
    number_of_the_placement = place_the_block_for(runner, trial)
    report_at_the_start = runner.report
    runner.times = TimesOfTheControl()
    started_at = runner.seconds()
    wake_the_policy(runner)

    def block_has_stayed_in_the_box() -> bool:
        is_of_this_trial = runner.judgment.number_of_the_placement == number_of_the_placement
        has_stayed = runner.judgment.seconds_in_the_box >= SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX
        return is_of_this_trial and has_stayed

    is_success = runner.listen_until(block_has_stayed_in_the_box, SECONDS_OF_ONE_TRIAL)
    seconds = runner.seconds() - started_at
    times = runner.times
    runner.times = None
    record = record_of(runner, trial, times, report_at_the_start)
    return (
        RecordOfATrial(
            number=number,
            is_success=is_success,
            seconds=round(seconds, 3),
            **record,
        ),
        times,
    )


def record_of(
    runner: RunnerOfTheTrials, trial: TrialToRun, times: TimesOfTheControl, report_at_the_start: ArmReport
) -> dict[str, object]:
    """시도가 끝났을 때의 보고와 시작할 때의 보고의 차이."""
    report = runner.report
    late_cycles = 0
    for cycle in times.cycles_ms:
        if cycle > LONGEST_CYCLE_IN_MS:
            late_cycles += 1
    return {
        "number_of_the_place": trial.number_of_the_place,
        "forward": round(trial.forward, 4),
        "left": round(trial.left, 4),
        "turn_in_degrees": round(float(numpy.rad2deg(trial.turn)), 1),
        "highest_place_of_the_block": round(runner.highest_place_of_the_block, 4),
        "targets_followed": report.accepted - report_at_the_start.accepted,
        "targets_refused": number_refused(report) - number_refused(report_at_the_start),
        "times_it_stopped_following": report.times_it_stopped_following
        - report_at_the_start.times_it_stopped_following,
        "cycles": len(times.cycles_ms),
        "late_cycles": late_cycles,
        "longest_cycle_ms": round(max(times.cycles_ms), 3),
        "reports_missed": times.reports_missed,
    }


def wait_until_the_system_is_ready(runner: RunnerOfTheTrials) -> None:
    if not runner.listen_until(runner.system_is_ready, SECONDS_TO_WAIT_FOR_THE_OTHERS):
        why = "감독 노드가 없습니다"
        if runner.state_of_the_system is not None:
            why = f"{runner.state_of_the_system.why}. {', '.join(runner.state_of_the_system.troubles)}"
        raise WorkCannotGoOnError(f"시스템이 준비되지 않습니다: {why}")


def wake_the_policy(runner: RunnerOfTheTrials) -> None:
    wait_until_the_system_is_ready(runner)
    runner.time_the_policy_woke_ns = runner.now_ns()
    answer = runner.answer_from(runner.let_the_policy_drive, SetBool.Request(data=True))
    if not answer.success:
        raise WorkCannotGoOnError(f"감독이 정책에게 팔을 맡기지 않습니다: {answer.message}")


def let_the_policy_rest(runner: RunnerOfTheTrials) -> None:
    """이미 쉬고 있으면 감독은 아무것도 바꾸지 않는다."""
    runner.answer_from(runner.let_the_policy_drive, SetBool.Request(data=False))


def move_to_the_start_pose(runner: RunnerOfTheTrials) -> None:
    """옮기는 노드에 부탁하고 다 옮길 때까지 기다린다."""
    wait_until_the_system_is_ready(runner)
    if not runner.move_to_the_start_pose.wait_for_server(timeout_sec=SECONDS_TO_WAIT_FOR_THE_OTHERS):
        raise WorkCannotGoOnError("팔을 옮기는 노드가 없습니다")
    asked = runner.move_to_the_start_pose.send_goal_async(MoveToTheStartPose.Goal())
    if not runner.listen_until(asked.done, SECONDS_TO_WAIT_FOR_THE_OTHERS) or not asked.result().accepted:
        raise WorkCannotGoOnError("옮기는 노드가 받아 주지 않습니다")
    moved = asked.result().get_result_async()
    if not runner.listen_until(moved.done, SECONDS_TO_WAIT_FOR_THE_OTHERS):
        raise WorkCannotGoOnError("시작 자세로 옮기는 일이 끝나지 않습니다")
    outcome = moved.result()
    if outcome.status != GoalStatus.STATUS_SUCCEEDED:
        raise WorkCannotGoOnError(f"시작 자세에 닿지 못했습니다: {outcome.result.why_not}")
    if outcome.result.put_something_down:
        print("물고 있던 것을 내려놓고 왔습니다", flush=True)
    if outcome.result.small_movements > 0:
        print(f"팔이 걸려서 작은 움직임 {outcome.result.small_movements}번으로 뺐습니다", flush=True)


def place_the_block_for(runner: RunnerOfTheTrials, trial: TrialToRun) -> int:
    """블록을 놓고, 놓은 뒤의 판정이 올 때까지 기다린다."""
    request = PlaceTheBlock.Request(forward=trial.forward, left=trial.left, turn=trial.turn)
    answer = runner.answer_from(runner.place_the_block, request)
    if not answer.is_done:
        raise WorkCannotGoOnError(f"블록을 놓지 못했습니다: {answer.why_not}")

    def judgment_is_of_this_block() -> bool:
        return runner.judgment is not None and runner.judgment.number_of_the_placement == answer.number_of_the_placement

    if not runner.listen_until(judgment_is_of_this_block, SECONDS_TO_WAIT_FOR_THE_OTHERS):
        raise WorkCannotGoOnError("새로 놓은 블록의 판정이 오지 않습니다")
    runner.highest_place_of_the_block = runner.judgment.place_of_the_block.z
    return answer.number_of_the_placement


def number_refused(report: ArmReport) -> int:
    return (
        report.refused_as_too_old
        + report.refused_as_from_the_future
        + report.refused_as_not_newer
        + report.refused_as_not_finite
    )


def line_about(record: RecordOfATrial, number_of_trials: int) -> str:
    outcome = "실패"
    if record.is_success:
        outcome = "성공"
    return (
        f"{record.number}/{number_of_trials} 자리 {record.number_of_the_place}: {outcome} {record.seconds:.1f}초,"
        f" 목표 {record.targets_followed}번 따름, {record.targets_refused}번 버림"
    )


def write_what_was_measured(
    folder: Path, records: list[RecordOfATrial], times_of_every_trial: list[TimesOfTheControl]
) -> None:
    write_the_records(folder / "trials.csv", records)
    pictures_to_motors_ms = []
    with (folder / "pictures_to_motors.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["trial", "picture_to_motor_ms"])
        for record, times in zip(records, times_of_every_trial, strict=True):
            for time_in_ms in times.pictures_to_motors_ms:
                writer.writerow([record.number, round(time_in_ms, 3)])
                pictures_to_motors_ms.append(time_in_ms)
    summary = text_of_the_summary(records, summary_of(pictures_to_motors_ms))
    (folder / NAME_OF_THE_SUMMARY).write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
