"""팔의 안전 장치: 정책과 팔 사이에서, 정책이 낸 목표를 팔에 보내도 되는지 스텝마다 판단한다.

정책은 믿지 않는다. 안전 장치는 정책의 안을 보지 않고, 팔에서 읽은 각도와 정책이 바라는 목표만 본다. 하는 일은 셋이다.

  고침   목표를 조금 바꿔 보낸다(keeper_of_the_gaps.py).
           - 관절의 범위 안으로, 앞의 목표에서 한 스텝에 0.05rad 안으로 자른다.
           - 팔이 책상이나 제 몸에 너무 가까워질 목표면, 가장 조금 바꿔서 틈을 남긴다.
  버팀   이 스텝에는 새 목표를 보내지 않고 앞의 목표를 그대로 둔다.
           - 읽은 각도를 믿을 수 없거나, 앞의 스텝이 늦었다(watch_of_the_arm.py).
           - 틈을 남기는 목표를 찾지 못했다.
  멈춤   그 자리에 서 있게 하는 목표를 보낸다. 사람이 다시 시작할 때까지 움직이지 않는다. 모터의 힘을 빼지 않으므로
         팔이 떨어지지 않는다.
           - 각도를 믿을 수 없는 스텝, 늦은 스텝, 팔이 목표를 따라오지 못하는 스텝이 이어진다(watch_of_the_arm.py).
           - 사람이 멈춤 키를 눌렀다.

스텝마다 두 번 부른다. 각도를 읽은 바로 뒤에 look_at을, 정책이 목표를 낸 뒤에 judge를 부른다.
한계의 값과 그 근거는 limits_of_the_guard.py에 있다.
"""

from dataclasses import dataclass

import numpy
from keeper_of_the_gaps import KeeperOfTheGaps
from limits_of_the_guard import LimitsOfTheGuard
from shape_of_the_arm import ShapeOfTheArm
from watch_of_the_arm import WatchOfTheArm


@dataclass(frozen=True)
class Judgment:
    """한 스텝의 판단: 팔에 보낼 목표, 까닭, 멈췄는가."""

    targets: numpy.ndarray
    reason: str
    is_stopped: bool


class GuardOfTheArm:
    """마지막에 보낸 목표(targets)를 갖고 있다. 마지막으로 믿을 수 있던 각도는 angles로 읽는다."""

    def __init__(self, limits: LimitsOfTheGuard, shape: ShapeOfTheArm) -> None:
        self.limits = limits
        self.shape = shape

    def start_from(self, angles: numpy.ndarray) -> None:
        """지금의 각도를 첫 목표로 삼는다. 그래서 첫 스텝에 팔이 튀지 않는다."""
        self.watch = WatchOfTheArm(self.limits, angles)
        self.keeper = KeeperOfTheGaps(self.limits, self.shape)
        self.targets = angles
        self.reason_of_the_stop: str | None = None

    @property
    def angles(self) -> numpy.ndarray:
        return self.watch.angles

    def look_at(self, angles_that_were_read: numpy.ndarray, seconds_of_the_step_before: float) -> None:
        angles_before = self.angles
        resting_angles = self.shape.resting_angles(self.targets)
        self.watch.look_at(angles_that_were_read, resting_angles, seconds_of_the_step_before)
        if self.watch.reason_to_hold() is None:
            self.keeper.see_the_speed(angles_before, self.angles)
            self.keeper.learn_the_sag(angles_before, self.angles, self.targets)

    def judge(self, wanted_targets: numpy.ndarray) -> Judgment:
        """이 스텝에 보낼 목표를 정한다. 정한 목표는 다음 스텝의 '앞의 목표'가 된다."""
        reason_to_stop = self.watch.reason_to_stop()
        if reason_to_stop is not None:
            self.stop(reason_to_stop)
        if self.reason_of_the_stop is not None:
            return Judgment(self.targets, self.reason_of_the_stop, is_stopped=True)
        reason_to_hold = self.watch.reason_to_hold()
        if reason_to_hold is not None:
            return Judgment(self.targets, reason_to_hold, is_stopped=False)
        reason, self.targets = self.keeper.choose(self.angles, self.targets, wanted_targets)
        return Judgment(self.targets, reason, is_stopped=False)

    def stop(self, reason: str) -> None:
        """마지막으로 믿을 수 있던 각도에 선다. 이미 멈췄으면 처음 멈춘 자리와 까닭을 그대로 둔다."""
        if self.reason_of_the_stop is None:
            targets = self.shape.targets_that_hold(self.angles)
            self.targets = numpy.clip(targets, self.keeper.lowest_targets, self.keeper.highest_targets)
            self.reason_of_the_stop = reason
