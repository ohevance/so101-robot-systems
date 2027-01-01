#!/usr/bin/env python3
"""시스템이 다섯 상태를 모두 지나게 한다. 상태 머신과 노드들의 영상을 만들 기록을 남길 때 쓴다.

차례:
  STARTING → READY     모두 켜지기를 기다린다
  → RUNNING → READY    블록 하나를 상자에 넣고 쉰다
  → RUNNING → RECOVERING → READY → RUNNING → READY
                       집는 도중에 정책을 죽인다. 되살아나면 처음부터 다시 해서 넣는다
  → RUNNING → STOPPED  움직이는 도중에 사람이 stop을 부른 것처럼 한다
  → STARTING → READY   reset을 부르고, 팔을 시작 자세로 옮긴다

실행: ros2 run so101_nodes go_through_every_state.py
"""

import sys

import rclpy
from node_that_asks_others import SECONDS_TO_WAIT_FOR_THE_OTHERS, WorkCannotGoOnError
from run_the_trials import (
    RunnerOfTheTrials,
    let_the_policy_rest,
    move_to_the_start_pose,
    place_the_block_for,
    wait_until_the_system_is_ready,
    wake_the_policy,
)
from so101_interfaces.msg import SupervisorState
from so101_pick_policy import TrialToRun, trials_of_the_evaluation
from so101_table_environment import SECONDS_OF_ONE_TRIAL, SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from std_srvs.srv import Trigger
from ways_to_break_the_arm import FAULTS, BreakerOfTheArm

FAULT = "policy_dies"
SECONDS_BEFORE_THE_FAULT = 1.0
SECONDS_BEFORE_THE_STOP = 1.2
# 영상에서 바뀐 상태를 읽을 틈.
SECONDS_TO_SEE_A_STATE = 1.0
SECONDS_TO_SEE_THE_STOP = 3.0


class WalkerThroughTheStates(RunnerOfTheTrials):
    def __init__(self) -> None:
        super().__init__()
        self.breaker = BreakerOfTheArm(self)
        self.stop = self.create_client(Trigger, "/supervisor_of_the_arm/stop")
        self.reset = self.create_client(Trigger, "/supervisor_of_the_arm/reset")

    def wait_for(self, state: int) -> None:
        def has_come() -> bool:
            return self.state_of_the_system is not None and self.state_of_the_system.state == state

        if not self.listen_until(has_come, SECONDS_TO_WAIT_FOR_THE_OTHERS):
            raise WorkCannotGoOnError(f"상태 {state}에 이르지 않습니다")

    def ask_the_supervisor(self, client: rclpy.client.Client) -> None:
        answer = self.answer_from(client, Trigger.Request())
        if not answer.success:
            raise WorkCannotGoOnError(f"{client.srv_name}: {answer.message}")


def begin(walker: WalkerThroughTheStates, trial: TrialToRun) -> int:
    """시작 자세로 옮기고, 블록을 놓고, 정책을 깨운다. 놓은 번호를 돌려준다."""
    let_the_policy_rest(walker)
    move_to_the_start_pose(walker)
    number_of_the_placement = place_the_block_for(walker, trial)
    wake_the_policy(walker)
    return number_of_the_placement


def put_a_block_into_the_box(walker: WalkerThroughTheStates, trial: TrialToRun) -> None:
    number_of_the_placement = begin(walker, trial)

    def has_stayed_in_the_box() -> bool:
        is_this_block = walker.judgment.number_of_the_placement == number_of_the_placement
        return is_this_block and walker.judgment.seconds_in_the_box >= SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX

    if not walker.listen_until(has_stayed_in_the_box, SECONDS_OF_ONE_TRIAL):
        raise WorkCannotGoOnError("블록을 넣지 못했습니다. 다시 돌리십시오")
    let_the_policy_rest(walker)
    walker.listen_for(SECONDS_TO_SEE_A_STATE)


def go_through_them(walker: WalkerThroughTheStates) -> None:
    trials = trials_of_the_evaluation(1)
    wait_until_the_system_is_ready(walker)
    walker.listen_for(SECONDS_TO_SEE_A_STATE)
    put_a_block_into_the_box(walker, trials[1])

    begin(walker, trials[2])
    walker.listen_for(SECONDS_BEFORE_THE_FAULT)
    walker.breaker.make_it_happen(FAULTS[FAULT])
    walker.wait_for(SupervisorState.RECOVERING)
    walker.wait_for(SupervisorState.READY)
    walker.listen_for(SECONDS_TO_SEE_A_STATE)
    put_a_block_into_the_box(walker, trials[2])

    begin(walker, trials[3])
    walker.listen_for(SECONDS_BEFORE_THE_STOP)
    walker.ask_the_supervisor(walker.stop)
    walker.wait_for(SupervisorState.STOPPED)
    walker.listen_for(SECONDS_TO_SEE_THE_STOP)
    walker.ask_the_supervisor(walker.reset)
    walker.wait_for(SupervisorState.READY)
    walker.listen_for(SECONDS_TO_SEE_A_STATE)
    move_to_the_start_pose(walker)
    walker.listen_for(SECONDS_TO_SEE_A_STATE)


def main() -> int:
    rclpy.init()
    walker = WalkerThroughTheStates()
    try:
        go_through_them(walker)
    except WorkCannotGoOnError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    finally:
        rclpy.try_shutdown()
    print("다섯 상태를 모두 지났습니다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
