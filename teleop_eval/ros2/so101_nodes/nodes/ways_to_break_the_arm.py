"""팔이 도는 동안 낼 수 있는 고장들과, 고장 하나를 내는 일."""

import os
import signal
from dataclasses import dataclass

from node_that_asks_others import NodeThatAsksOthers, WorkCannotGoOnError
from processes_of_a_program import process_ids_of
from so101_interfaces.srv import BreakSomething

NAME_OF_THE_POLICY = "inference_of_the_policy.py"
# 정책을 깨우고 나서 이 사이에 고장을 낸다. 정책은 3초쯤이면 블록을 상자에 넣으므로, 집으러 가거나 옮기는 도중이 된다.
EARLIEST_FAULT_SECONDS = 0.5
LATEST_FAULT_SECONDS = 2.0


@dataclass(frozen=True)
class Fault:
    """고장 하나를 내는 방법. what_breaks가 있으면 시뮬레이션에 부탁하고, 없으면 정책의 프로세스에 신호를 보낸다."""

    name: str
    signal_to_the_policy: signal.Signals | None = None
    what_breaks: int | None = None
    seconds: float = 0.0


FAULTS = {
    "policy_dies": Fault("정책이 갑자기 죽음", signal_to_the_policy=signal.SIGKILL),
    "policy_freezes": Fault("정책이 굳음", signal_to_the_policy=signal.SIGSTOP),
    "top_camera_stops": Fault("위쪽 카메라가 1초 끊김", what_breaks=BreakSomething.Request.TOP_CAMERA, seconds=1.0),
    "wrist_camera_stops": Fault("손목 카메라가 1초 끊김", what_breaks=BreakSomething.Request.WRIST_CAMERA, seconds=1.0),
    "motor_falls_silent": Fault("모터 하나가 1초 조용함", what_breaks=BreakSomething.Request.ONE_MOTOR, seconds=1.0),
    "cable_is_pulled": Fault("케이블이 2초 빠짐", what_breaks=BreakSomething.Request.CABLE, seconds=2.0),
    "motor_gets_hot": Fault("모터가 2초 뜨거움", what_breaks=BreakSomething.Request.HOT_MOTOR, seconds=2.0),
}


class BreakerOfTheArm:
    """node를 빌려 고장을 낸다."""

    def __init__(self, node: NodeThatAsksOthers) -> None:
        self._node = node
        self._simulation = node.create_client(BreakSomething, "/simulation/break_something")

    def make_it_happen(self, fault: Fault) -> int:
        """고장을 내고, 낸 시각(ns)을 돌려준다."""
        if fault.signal_to_the_policy is not None:
            process_ids = process_ids_of(NAME_OF_THE_POLICY)
            time_ns = self._node.now_ns()
            for process_id in process_ids:
                os.kill(process_id, fault.signal_to_the_policy)
            return time_ns
        time_ns = self._node.now_ns()
        request = BreakSomething.Request(what=fault.what_breaks, seconds=fault.seconds)
        answer = self._node.answer_from(self._simulation, request)
        if not answer.is_done:
            raise WorkCannotGoOnError(f"고장을 내지 못했습니다: {answer.why_not}")
        return time_ns
