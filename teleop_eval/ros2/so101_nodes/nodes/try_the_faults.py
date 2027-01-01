#!/usr/bin/env python3
"""정책이 블록을 집는 도중에 고장을 내고, 팔이 멈추고 되살아나 일을 마치는지 재는 노드.

고장 하나의 차례:
  시작 자세 → 블록을 놓음 → 정책을 깨움 → 0.5~2.0초 뒤에 고장 → 멈춤, 알아챔, 되살아남을 잼 → 처음부터 다시 해서 마침

실행: ros2 run so101_nodes try_the_faults.py --ros-args -p times:=10 -p folder:=/결과를/둘/폴더
고장 몇 가지만 하려면 -p faults:=[policy_dies,cable_is_pulled]처럼 준다. 이름은 ways_to_break_the_arm.py에 있다.
"""

import random
import sys
from collections.abc import Callable

import numpy
import rclpy
from faults_on_the_running_arm import (
    AnglesAtATime,
    RecordOfAFault,
    distance_the_hand_went_mm,
    text_of_the_faults,
    time_the_arm_stopped_ms,
    time_the_command_stopped_ms,
    write_the_faults,
)
from node_that_asks_others import NANOSECONDS_IN_A_SECOND, WorkCannotGoOnError
from numpy.typing import NDArray
from run_the_trials import (
    RunnerOfTheTrials,
    let_the_policy_rest,
    move_to_the_start_pose,
    place_the_block_for,
    wait_until_the_system_is_ready,
    wake_the_policy,
)
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_interfaces.msg import ArmReport, StateOfTheSimulation, SupervisorState
from so101_pick_policy import TrialToRun, trials_of_the_evaluation
from so101_table_environment import (
    SECONDS_OF_ONE_TRIAL,
    SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX,
    build_the_model_of_the_environment,
)
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS
from ways_to_break_the_arm import EARLIEST_FAULT_SECONDS, FAULTS, LATEST_FAULT_SECONDS, BreakerOfTheArm
from what_the_messages_say import nanoseconds_of

SECONDS_TO_NOTICE = 5.0
SECONDS_TO_COME_BACK = 60.0
SECONDS_TO_LISTEN_AFTER_THE_NOTICE = 0.5
NANOSECONDS_IN_A_MILLISECOND = 1_000_000
# 손끝의 자리는 집게를 벌린 정도와 상관없다.
GRIPPER_DOES_NOT_MATTER = 0.0
# 고장을 낼 때를 고르는 난수의 씨앗. 둘로 나누어 잴 때는 다른 것을 준다.
USUAL_SEED = 20261230


class RunnerOfTheFaults(RunnerOfTheTrials):
    def __init__(self) -> None:
        super().__init__()
        self.times_of_each_fault = int(self.declare_parameter("times", 10).value)
        self.faults = list(self.declare_parameter("faults", list(FAULTS)).value)
        self.seed = int(self.declare_parameter("seed", USUAL_SEED).value)
        self.states: list[SupervisorState] = []
        self.poses: list[AnglesAtATime] = []
        self.commands: list[AnglesAtATime] = []
        self.breaker = BreakerOfTheArm(self)
        # 관절의 각도에서 손끝의 자리를 셈하는 데만 쓴다.
        self._follower = So101HandFollower(build_the_model_of_the_environment(), SettingsOfTheHandFollower())
        self.create_subscription(StateOfTheSimulation, "/simulation/state", self._keep_the_pose, 100)

    def first_state_after(self, time_ns: int, state: int) -> SupervisorState | None:
        for message in self.states:
            if message.state == state and nanoseconds_of(message.header.stamp) >= time_ns:
                return message
        return None

    def places_of_the_hand_since(self, time_ns: int) -> list[NDArray[numpy.float64]]:
        places = []
        for pose in self.poses:
            if pose.time_ns >= time_ns:
                places.append(self._follower.place_of_the_hand_at([*pose.angles, GRIPPER_DOES_NOT_MATTER]))
        return places

    def _keep_the_state(self, state: SupervisorState) -> None:
        super()._keep_the_state(state)
        self.states.append(state)

    def _keep_the_report(self, report: ArmReport) -> None:
        super()._keep_the_report(report)
        time_ns = nanoseconds_of(report.time_the_targets_were_sent)
        self.commands.append(AnglesAtATime(time_ns, numpy.asarray(report.targets)))

    def _keep_the_pose(self, message: StateOfTheSimulation) -> None:
        """맨 끝의 관절은 집게다. 손을 옮기는 다섯만 남긴다."""
        angles = numpy.asarray(message.positions[: len(NAMES_OF_THE_ARM_JOINTS) - 1])
        self.poses.append(AnglesAtATime(nanoseconds_of(message.header.stamp), angles))


def main() -> int:
    rclpy.init()
    runner = RunnerOfTheFaults()
    runner.folder.mkdir(parents=True, exist_ok=True)
    dice = random.Random(runner.seed)
    trials = trials_of_the_evaluation(runner.times_of_each_fault)
    records: list[RecordOfAFault] = []
    names = {fault: FAULTS[fault].name for fault in runner.faults}
    try:
        wait_until_the_system_is_ready(runner)
        for round_number in range(runner.times_of_each_fault):
            # 고장마다 블록의 자리가 고르게 돌아가게 한다.
            for place, fault in enumerate(runner.faults):
                trial = trials[(round_number * len(runner.faults) + place) % len(trials)]
                seconds = dice.uniform(EARLIEST_FAULT_SECONDS, LATEST_FAULT_SECONDS)
                records.append(try_one(runner, len(records) + 1, fault, trial, seconds))
                write_the_faults(runner.folder / "faults.csv", records)
                print(line_about_one(records[-1], names), flush=True)
    except WorkCannotGoOnError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    finally:
        rclpy.try_shutdown()
    text = text_of_the_faults(records, names)
    (runner.folder / "faults.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


def try_one(runner: RunnerOfTheFaults, number: int, fault: str, trial: TrialToRun, seconds: float) -> RecordOfAFault:
    begin_a_trial(runner, trial)
    runner.listen_for(seconds)
    runner.states.clear()
    runner.poses.clear()
    runner.commands.clear()
    time_of_the_fault_ns = runner.breaker.make_it_happen(FAULTS[fault])

    def has_noticed() -> bool:
        return runner.first_state_after(time_of_the_fault_ns, SupervisorState.RECOVERING) is not None

    if not runner.listen_until(has_noticed, SECONDS_TO_NOTICE):
        raise WorkCannotGoOnError(f"감독이 고장을 알아채지 못했습니다: {FAULTS[fault].name}")
    noticed = runner.first_state_after(time_of_the_fault_ns, SupervisorState.RECOVERING)
    noticed_ns = nanoseconds_of(noticed.header.stamp)
    runner.listen_for(SECONDS_TO_LISTEN_AFTER_THE_NOTICE)
    time_to_stop_the_command_ms = time_the_command_stopped_ms(runner.commands, time_of_the_fault_ns)
    time_to_stop_the_arm_ms = time_the_arm_stopped_ms(runner.poses, time_of_the_fault_ns)
    distance_mm = distance_the_hand_went_mm(runner.places_of_the_hand_since(time_of_the_fault_ns))

    def is_ready_again() -> bool:
        return runner.first_state_after(noticed_ns, SupervisorState.READY) is not None

    time_to_be_ready_s = None
    finished_afterwards = False
    if runner.listen_until(is_ready_again, SECONDS_TO_COME_BACK):
        ready_ns = nanoseconds_of(runner.first_state_after(noticed_ns, SupervisorState.READY).header.stamp)
        time_to_be_ready_s = round((ready_ns - time_of_the_fault_ns) / NANOSECONDS_IN_A_SECOND, 3)
        finished_afterwards = finish_the_work(runner, trial)
    return RecordOfAFault(
        number=number,
        fault=fault,
        seconds_after_the_policy_woke=round(seconds, 3),
        time_to_stop_the_command_ms=round(time_to_stop_the_command_ms, 1),
        time_to_stop_the_arm_ms=round(time_to_stop_the_arm_ms, 1),
        distance_the_hand_went_mm=round(distance_mm, 1),
        time_to_notice_ms=round((noticed_ns - time_of_the_fault_ns) / NANOSECONDS_IN_A_MILLISECOND, 1),
        time_to_be_ready_s=time_to_be_ready_s,
        why=noticed.why,
        finished_afterwards=finished_afterwards,
    )


def begin_a_trial(runner: RunnerOfTheFaults, trial: TrialToRun) -> int:
    """팔과 블록을 제자리에 놓고 정책을 깨운다. 놓은 번호를 돌려준다."""
    let_the_policy_rest(runner)
    move_to_the_start_pose(runner)
    number_of_the_placement = place_the_block_for(runner, trial)
    wake_the_policy(runner)
    return number_of_the_placement


def finish_the_work(runner: RunnerOfTheFaults, trial: TrialToRun) -> bool:
    number_of_the_placement = begin_a_trial(runner, trial)
    return runner.listen_until(block_of(runner, number_of_the_placement), SECONDS_OF_ONE_TRIAL)


def block_of(runner: RunnerOfTheFaults, number_of_the_placement: int) -> Callable[[], bool]:
    """그 블록이 상자 안에 정한 시간만큼 있었는지 묻는 함수."""

    def has_stayed_in_the_box() -> bool:
        is_of_this_trial = runner.judgment.number_of_the_placement == number_of_the_placement
        return is_of_this_trial and runner.judgment.seconds_in_the_box >= SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX

    return has_stayed_in_the_box


def line_about_one(record: RecordOfAFault, names: dict[str, str]) -> str:
    words_about_ready = "되살아나지 않음"
    if record.time_to_be_ready_s is not None:
        words_about_ready = f"되살아남 {record.time_to_be_ready_s:.1f}초"
    words_about_the_end = "마치지 못함"
    if record.finished_afterwards:
        words_about_the_end = "이어서 마침"
    return (
        f"{record.number} {names[record.fault]}: 명령이 멈춤 {record.time_to_stop_the_command_ms:.0f}ms,"
        f" 팔이 멈춤 {record.time_to_stop_the_arm_ms:.0f}ms({record.distance_the_hand_went_mm:.0f}mm 더 감),"
        f" 알아챔 {record.time_to_notice_ms:.0f}ms({record.why}), {words_about_ready}, {words_about_the_end}"
    )


if __name__ == "__main__":
    sys.exit(main())
