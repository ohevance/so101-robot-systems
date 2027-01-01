#!/usr/bin/env python3
"""정책이 쉬는 동안 팔을 시작 자세로 옮기는 노드. 시키는 쪽은 도중의 소식을 듣고 그만두게 할 수 있다(ROS 2의 action).

  /mover_of_the_arm/move_to_the_start_pose   so101_interfaces/action/MoveToTheStartPose

정책과 같은 길로, 곧 제어기의 검사를 거쳐 목표를 보낸다. 시스템이 READY일 때만 움직이고, 도중에 READY가 아니게 되면
(고장, 멈춤) 그만둔다. 그때 팔은 감독이 넘겨받아 제자리에 세워 둔다.

스레드 하나로 돈다. 옮기는 동안에만 팔의 보고를 받고 타이머가 목표를 보낸다. 쉬는 동안에는 하는 일이 없다.
"""

import sys
import time
from dataclasses import dataclass, field

import mujoco
import numpy
import rclpy
from journey_to_the_start_pose import ArmIsStuckError, JourneyToTheStartPose
from numpy.typing import NDArray
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from so101_interfaces.action import MoveToTheStartPose
from so101_interfaces.msg import ArmReport, JointTargets, SupervisorState
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS, build_the_model_of_the_environment
from way_to_the_start_pose import is_at_the_start_pose

MESSAGES_KEPT = 10
SECONDS_BETWEEN_TWO_TARGETS = 0.02
# 가장 빠른 속도(rad/s).
SPEED = 1.2
LONGEST_JOURNEY_SECONDS = 60.0
# 정책이 방금 쉬었으면 READY라는 소식이 이 노드에는 조금 늦게 올 수 있다.
SECONDS_TO_WAIT_FOR_READY = 2.0
TARGETS_BETWEEN_TWO_FEEDBACKS = 10
FOR_THOSE_WHO_COME_LATER = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class JourneyWasBrokenOffError(RuntimeError):
    """팔을 더 옮길 수 없다. 까닭은 글에 적는다."""


@dataclass
class Errand:
    """부탁받은 일 하나. is_over는 끝났을 때 참(닿았다)이나 거짓(그만두었다)으로 채운다."""

    goal: ServerGoalHandle
    is_over: Future
    started_at: float = field(default_factory=time.monotonic)
    journey: JourneyToTheStartPose | None = None
    session: int = 0
    sequence: int = 0
    why_not: str = ""

    def seconds(self) -> float:
        return time.monotonic() - self.started_at


class MoverOfTheArm(Node):
    def __init__(self) -> None:
        super().__init__("mover_of_the_arm")
        # 길을 셈하는 데만 쓴다.
        self._model: mujoco.MjModel = build_the_model_of_the_environment()
        self._report: ArmReport | None = None
        self._state_of_the_system = SupervisorState.STARTING
        self._errand: Errand | None = None
        self._targets = self.create_publisher(JointTargets, "/arm_controller/targets", MESSAGES_KEPT)
        self.create_subscription(
            SupervisorState, "/supervisor_of_the_arm/state", self._keep_the_state, FOR_THOSE_WHO_COME_LATER
        )
        self._server = ActionServer(
            self,
            MoveToTheStartPose,
            "~/move_to_the_start_pose",
            execute_callback=self._move,
            goal_callback=self._answer_to_a_goal,
            cancel_callback=accept_every_cancel,
        )

    def _keep_the_report(self, report: ArmReport) -> None:
        self._report = report

    def _keep_the_state(self, message: SupervisorState) -> None:
        self._state_of_the_system = message.state

    def _answer_to_a_goal(self, _goal: MoveToTheStartPose.Goal) -> GoalResponse:
        """한 번에 하나만 한다."""
        if self._errand is not None:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    async def _move(self, goal: ServerGoalHandle) -> MoveToTheStartPose.Result:
        errand = Errand(goal=goal, is_over=Future())
        self._errand = errand
        self._report = None
        reports = self.create_subscription(ArmReport, "/arm_controller/report", self._keep_the_report, MESSAGES_KEPT)
        timer = self.create_timer(SECONDS_BETWEEN_TWO_TARGETS, self._go_one_step)
        is_there = await errand.is_over
        self.destroy_timer(timer)
        self.destroy_subscription(reports)
        self._errand = None
        result = MoveToTheStartPose.Result(is_there=is_there, why_not=errand.why_not)
        if errand.journey is not None:
            result.put_something_down = bool(is_there and errand.journey.holds_something)
            result.small_movements = errand.journey.small_movements_tried
        if is_there:
            goal.succeed()
        elif goal.is_cancel_requested:
            goal.canceled()
        else:
            goal.abort()
        return result

    def _go_one_step(self) -> None:
        errand = self._errand
        if errand is None or errand.is_over.done():
            return
        try:
            if errand.goal.is_cancel_requested:
                raise JourneyWasBrokenOffError("그만두라고 했습니다")
            if errand.journey is None:
                self._begin_when_it_may(errand)
            else:
                self._travel(errand, errand.journey)
        except (ArmIsStuckError, JourneyWasBrokenOffError) as failure:
            errand.why_not = str(failure)
            errand.is_over.set_result(False)

    def _begin_when_it_may(self, errand: Errand) -> None:
        if self._state_of_the_system == SupervisorState.READY and self._report is not None:
            largest_step = SPEED * SECONDS_BETWEEN_TWO_TARGETS
            targets_of_the_motors = numpy.asarray(self._report.targets)
            errand.journey = JourneyToTheStartPose(self._model, self._measured(), targets_of_the_motors, largest_step)
            errand.session = self.get_clock().now().nanoseconds
        elif errand.seconds() > SECONDS_TO_WAIT_FOR_READY:
            raise JourneyWasBrokenOffError("시스템이 READY가 아니거나 팔의 보고가 오지 않습니다")

    def _travel(self, errand: Errand, journey: JourneyToTheStartPose) -> None:
        if self._state_of_the_system != SupervisorState.READY:
            raise JourneyWasBrokenOffError("시스템이 READY가 아니게 되었습니다")
        if self._report.session > errand.session:
            raise JourneyWasBrokenOffError("팔을 다른 쪽이 넘겨받았습니다")
        if errand.seconds() > LONGEST_JOURNEY_SECONDS:
            raise JourneyWasBrokenOffError(f"{LONGEST_JOURNEY_SECONDS:.0f}초 안에 닿지 못했습니다")
        if journey.has_sent_everything() and is_at_the_start_pose(self._measured()):
            errand.is_over.set_result(True)
            return
        errand.sequence += 1
        self._send(journey.next_targets(self._measured()), errand)
        if errand.sequence % TARGETS_BETWEEN_TWO_FEEDBACKS == 0:
            errand.goal.publish_feedback(MoveToTheStartPose.Feedback(farthest_joint=self._farthest_joint()))

    def _measured(self) -> NDArray[numpy.float64]:
        return numpy.asarray(self._report.positions)

    def _farthest_joint(self) -> float:
        return float(numpy.max(numpy.abs(self._measured() - START_POSE_OF_THE_ARM_IN_RADIANS)))

    def _send(self, targets: NDArray[numpy.float64], errand: Errand) -> None:
        message = JointTargets()
        message.header.stamp = self.get_clock().now().to_msg()
        message.session = errand.session
        message.sequence = errand.sequence
        message.time_of_the_observation = message.header.stamp
        message.positions = targets
        self._targets.publish(message)


def accept_every_cancel(_goal: ServerGoalHandle) -> CancelResponse:
    return CancelResponse.ACCEPT


def main() -> int:
    rclpy.init()
    executor = SingleThreadedExecutor()
    executor.add_node(MoverOfTheArm())
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        # Ctrl+C로 끝낼 때다.
        pass
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
