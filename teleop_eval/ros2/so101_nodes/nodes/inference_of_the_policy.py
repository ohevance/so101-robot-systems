#!/usr/bin/env python3
"""카메라 두 대와 팔의 보고를 받아, 학습한 정책으로 관절의 새 목표를 내는 노드.

켜고 끄는 것을 밖에서 정하는 노드(lifecycle node)다. configure에서 정책 파일을 읽고, activate하면 팔을 넘겨받아 목표를
내기 시작하고, deactivate하면 그만둔다. 그만두면 제어기는 0.1초 뒤에 팔을 멈춘다.

손목 카메라의 장면 하나마다 한 번 판단한다. 위쪽 카메라의 것은 와 있는 것 가운데 가장 가까운 때의 것을 쓴다.
목표가 모터에 닿는 것은 그림이 찍히고 20ms쯤 뒤다. looks_ahead가 참이면 그때 팔이 있을 자리를 셈해서 정책에 준다.
거짓이면 그림이 찍힌 순간의 팔을 준다. 위쪽 카메라가 끊기면 판단하지 않고 그 자리에 서라고 한다.

카메라의 드라이버가 도착한 때를 시각으로 적으면, 찍힌 때부터 도착할 때까지의 시간을 delay_of_the_top_camera_ms와
delay_of_the_wrist_camera_ms로 준다. 그 시간은 find_the_delays_of_the_cameras.py가 기록에서 찾는다.

keep_the_node_alive.py(또는 systemd)가 지켜보고 있으면 0.2초마다 살아 있다고 알린다. 판단이 굳으면 그 소식도 끊긴다.

  /arm_controller/targets             새 목표
  /inference_of_the_policy/decisions  그 목표를 낼 때 무엇을 보았는지(기록을 다시 돌려 볼 때만 쓴다)
  /inference_of_the_policy/policy     어느 정책인지. 정책을 읽을 때 한 번 낸다
"""

import sys
from collections import deque
from pathlib import Path

import numpy
import rclpy
import torch
from camera_policy_of_the_arm import load_the_camera_policy, range_of_the_targets_in_the_training
from motion_of_the_arm_ahead import MotionOfTheArmAhead
from motors_of_the_so101 import MotorValues, load_the_motors
from numpy.typing import NDArray
from pictures_in_time import RecentPictures
from policy_that_looks_ahead import (
    ExpectedDelay,
    PicturesOfAMoment,
    PolicyOfTheRunningArm,
    PolicyThatLooksAhead,
    PolicyThatSeesTheMoment,
    SentTargets,
)
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.lifecycle import LifecycleNode, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Image
from so101_interfaces.msg import ArmReport, DecisionOfThePolicy, JointTargets, PolicyInUse
from tell_the_watcher import TellTheWatcher
from watch_over_a_process import LimitsOfTheWatch
from what_the_messages_say import arm_in, nanoseconds_of, picture_from, place_to_stand_in, sha256_of

MESSAGES_KEPT = 10
# 판단하는 동안 새 장면이 여러 장 오면 가장 새것만 본다. 쌓아 두고 차례로 보면 옛 장면으로 움직이게 된다.
PICTURES_KEPT = 1
# 제어기는 1초에 100번 보고한다. 0.5초 동안의 것을 갖고 있는다.
REPORTS_KEPT = 50
NANOSECONDS_IN_A_MILLISECOND = 1_000_000
# 장면과 팔의 보고가 이보다 멀면(보고 두 번) 짝이 아니다. 판단하지 않고 다음 장면을 기다린다.
LARGEST_DIFFERENCE_OF_A_PAIR_NS = 20 * NANOSECONDS_IN_A_MILLISECOND
# 위쪽 카메라의 그림이 손목의 것보다 늦게 오면 그 앞의 그림을 쓰게 된다. 두 장면 가까이 떨어져 있어도 쓰고, 더 멀면
# 위쪽 카메라가 끊긴 것으로 본다. 길게 두면 카메라가 끊긴 뒤에 그만큼 늦게 멈춘다.
LARGEST_DIFFERENCE_OF_THE_CAMERAS_NS = 60 * NANOSECONDS_IN_A_MILLISECOND
TOP_PICTURES_KEPT = 5
# 아직 재지 못했을 때 쓰는 지연과, 가운데값을 낼 때 돌아보는 수(1초 동안의 목표).
FIRST_GUESS_OF_THE_DELAY_NS = 20 * NANOSECONDS_IN_A_MILLISECOND
DELAYS_REMEMBERED = 30
SECONDS_BETWEEN_TWO_WORDS_OF_LIFE = 0.2
# 정책 파일을 읽고 신경망을 한 번 돌려 보는 동안에는 아무 소식도 보내지 못한다.
SECONDS_TO_LOAD_THE_POLICY = 60.0
# 늦게 온 쪽도 마지막 것 하나를 받는다.
FOR_THOSE_WHO_COME_LATER = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class InferenceNode(LifecycleNode):
    def __init__(self) -> None:
        super().__init__("inference_of_the_policy")
        self.declare_parameter("policy", "")
        self.declare_parameter("looks_ahead", value=True)
        # 비워 두면 로봇 파일의 모터다. 실제 팔에는 그 팔의 기록에서 찾은 값의 파일을 준다.
        self.declare_parameter("motors", "")
        self.declare_parameter("largest_speeds_rad_per_s", rclpy.Parameter.Type.DOUBLE_ARRAY)
        self._delay_of_the_top_ns = self._declare_a_delay("delay_of_the_top_camera_ms")
        self._delay_of_the_wrist_ns = self._declare_a_delay("delay_of_the_wrist_camera_ms")
        self._watcher = TellTheWatcher()
        self._policy: PolicyOfTheRunningArm | None = None
        self._is_active = False
        self._session = 0
        self._sequence = 0
        self._tops: RecentPictures[Image] = RecentPictures(TOP_PICTURES_KEPT, LARGEST_DIFFERENCE_OF_THE_CAMERAS_NS)
        self._reports: deque[ArmReport] = deque(maxlen=REPORTS_KEPT)
        self._expected_delay = ExpectedDelay(FIRST_GUESS_OF_THE_DELAY_NS, DELAYS_REMEMBERED)
        self._sequence_whose_delay_was_measured = 0
        self._targets = self.create_publisher(JointTargets, "/arm_controller/targets", MESSAGES_KEPT)
        self._decisions = self.create_publisher(DecisionOfThePolicy, "~/decisions", MESSAGES_KEPT)
        self._policy_in_use = self.create_publisher(PolicyInUse, "~/policy", FOR_THOSE_WHO_COME_LATER)
        self.create_subscription(Image, "/cameras/top/image_raw", self._keep_the_top_picture, PICTURES_KEPT)
        self.create_subscription(Image, "/cameras/wrist/image_raw", self._decide_with, PICTURES_KEPT)
        self.create_subscription(ArmReport, "/arm_controller/report", self._keep_the_report, REPORTS_KEPT)
        # 장면을 받는 것과 같은 스레드에서 부른다. 판단이 끝나지 않으면 이것도 불리지 않는다.
        self.create_timer(SECONDS_BETWEEN_TWO_WORDS_OF_LIFE, self._watcher.i_am_alive)

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        self._watcher.let_me_be_silent_for(SECONDS_TO_LOAD_THE_POLICY)
        outcome = self._load_the_policy()
        self._watcher.let_me_be_silent_for(LimitsOfTheWatch.longest_silence)
        return outcome

    def _load_the_policy(self) -> TransitionCallbackReturn:
        file_of_the_policy = Path(self.get_parameter("policy").value)
        if not file_of_the_policy.is_file():
            self.get_logger().error(f"정책 파일이 없습니다: {file_of_the_policy}")
            return TransitionCallbackReturn.FAILURE
        camera_policy = load_the_camera_policy(file_of_the_policy, range_of_the_targets_in_the_training())
        if self.get_parameter("looks_ahead").value:
            largest_speeds = self.get_parameter("largest_speeds_rad_per_s").value
            self._policy = PolicyThatLooksAhead(camera_policy, MotionOfTheArmAhead(largest_speeds, self._motors()))
        else:
            self._policy = PolicyThatSeesTheMoment(camera_policy)
        self._tell_which_policy_it_is(file_of_the_policy)
        self.get_logger().info(f"정책을 읽었습니다: {file_of_the_policy.parent.name}, {type(self._policy).__name__}")
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        self._session = self.get_clock().now().nanoseconds
        self._sequence = 0
        self._sequence_whose_delay_was_measured = 0
        self._policy.start_again()
        self._is_active = True
        return super().on_activate(state)

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self._is_active = False
        return super().on_deactivate(state)

    def _tell_which_policy_it_is(self, file_of_the_policy: Path) -> None:
        message = PolicyInUse()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = file_of_the_policy.parent.name
        message.sha256 = sha256_of(file_of_the_policy)
        message.looks_ahead = self.get_parameter("looks_ahead").value
        file_of_the_motors = self.get_parameter("motors").value
        if file_of_the_motors != "":
            message.sha256_of_the_motors = sha256_of(Path(file_of_the_motors))
        message.largest_speeds_rad_per_s = self.get_parameter("largest_speeds_rad_per_s").value
        self._policy_in_use.publish(message)

    def _declare_a_delay(self, name: str) -> int:
        delay_ms = self.declare_parameter(name, 0.0).value
        return round(delay_ms * NANOSECONDS_IN_A_MILLISECOND)

    def _motors(self) -> MotorValues | None:
        file_of_the_motors = self.get_parameter("motors").value
        if file_of_the_motors == "":
            return None
        return load_the_motors(Path(file_of_the_motors))

    def _keep_the_top_picture(self, message: Image) -> None:
        self._tops.keep(nanoseconds_of(message.header.stamp) - self._delay_of_the_top_ns, message)

    def _keep_the_report(self, report: ArmReport) -> None:
        self._reports.append(report)
        is_a_new_target_of_mine = (
            report.session == self._session and report.sequence > self._sequence_whose_delay_was_measured
        )
        if is_a_new_target_of_mine:
            self._sequence_whose_delay_was_measured = report.sequence
            self._expected_delay.remember(
                nanoseconds_of(report.time_the_targets_were_sent) - nanoseconds_of(report.time_of_the_observation)
            )

    def _decide_with(self, wrist: Image) -> None:
        if not self._is_active:
            return
        time_of_the_pictures_ns = nanoseconds_of(wrist.header.stamp) - self._delay_of_the_wrist_ns
        report = self._report_for(time_of_the_pictures_ns)
        if report is None:
            return
        delay_ns = self._expected_delay.value_ns()
        top = self._tops.nearest_to(time_of_the_pictures_ns)
        if top is None:
            self._tell_the_arm_to_stay(wrist, report, time_of_the_pictures_ns, delay_ns)
            return
        pictures = PicturesOfAMoment(time_of_the_pictures_ns, picture_from(top), picture_from(wrist))
        new_targets = self._policy.new_targets(pictures, arm_in(report, self._session), delay_ns)
        self._send(new_targets, time_of_the_pictures_ns)
        decision = self._decision_that_saw(wrist, report, delay_ns)
        decision.stamp_of_the_top_picture = top.header.stamp
        self._decisions.publish(decision)

    def _tell_the_arm_to_stay(self, wrist: Image, report: ArmReport, time_ns: int, delay_ns: int) -> None:
        """가만히 두어도 0.1초 뒤에 제어기가 멈춘다. 볼 수 없다는 것을 이미 알므로 기다리지 않고 세운다."""
        here = place_to_stand_in(report)
        self._send(here, time_ns, should_stay=True)
        # 앞서 보낸 목표들은 이것이 덮는다. 정책은 이 목표부터 다시 기억한다.
        self._policy.start_again([SentTargets(self._sequence, time_ns + delay_ns, here)])
        decision = self._decision_that_saw(wrist, report, delay_ns)
        decision.only_told_the_arm_to_stay = True
        self._decisions.publish(decision)

    def _report_for(self, time_of_the_pictures_ns: int) -> ArmReport | None:
        """앞을 내다볼 때는 가장 새 보고에서 셈을 시작한다. 아니면 그림이 찍힌 때에 가장 가까운 보고를 쓴다."""
        nearest = None
        smallest_difference_ns = LARGEST_DIFFERENCE_OF_A_PAIR_NS
        for report in self._reports:
            difference_ns = abs(nanoseconds_of(report.header.stamp) - time_of_the_pictures_ns)
            if difference_ns <= smallest_difference_ns:
                nearest = report
                smallest_difference_ns = difference_ns
        if nearest is None or not isinstance(self._policy, PolicyThatLooksAhead):
            return nearest
        return self._reports[-1]

    def _send(
        self, new_targets: NDArray[numpy.float64], time_of_the_pictures_ns: int, *, should_stay: bool = False
    ) -> None:
        self._sequence += 1
        message = JointTargets()
        message.header.stamp = self.get_clock().now().to_msg()
        message.session = self._session
        message.sequence = self._sequence
        message.time_of_the_observation = Time(nanoseconds=time_of_the_pictures_ns).to_msg()
        message.positions = new_targets
        message.stay_where_you_are = should_stay
        self._targets.publish(message)

    def _decision_that_saw(self, wrist: Image, report: ArmReport, delay_ns: int) -> DecisionOfThePolicy:
        """방금 보낸 목표를 낼 때 본 것. 목표를 보낸 뒤에 적으므로 적는 일이 목표를 늦추지 않는다."""
        decision = DecisionOfThePolicy()
        decision.header.stamp = self.get_clock().now().to_msg()
        decision.session = self._session
        decision.sequence = self._sequence
        decision.stamp_of_the_wrist_picture = wrist.header.stamp
        decision.stamp_of_the_report = report.header.stamp
        decision.expected_delay_ns = delay_ns
        return decision


def main() -> int:
    # 작은 신경망이다. 코어를 여럿 쓰면 나누고 모으는 시간이 더 들고, 제어하는 프로세스의 코어를 빼앗는다.
    torch.set_num_threads(1)
    rclpy.init()
    node = InferenceNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
