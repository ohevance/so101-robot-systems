"""팔의 안전 장치: 정책과 팔 사이에서, 정책이 낸 목표를 팔에 보내도 되는지 스텝마다 판단한다.

안전 장치는 정책을 믿지 않는다. 정책의 안은 보지 않고, 팔에서 읽은 각도와 정책이 낸 목표만 본다. 하는 일은 3가지다.

  고침   목표를 조금 바꿔서 보낸다(gap_keeper.py).
         - 목표를 관절의 범위 안으로, 그리고 직전 목표에서 0.05rad 안으로 제한한다.
         - 팔이 책상이나 자기 몸에 너무 가까워질 목표이면, 틈이 남도록 목표를 가장 조금만 바꾼다.
  유지   이 스텝에는 새 목표를 보내지 않고 직전 목표를 그대로 둔다.
         - 읽은 각도를 믿을 수 없거나, 직전 스텝이 늦었다(arm_watchdog.py).
         - 틈을 남기는 목표를 찾지 못했다.
  멈춤   지금 자세에 서 있게 하는 목표를 보낸다. 사람이 다시 시작할 때까지 움직이지 않는다. 모터의 힘을 빼지 않으므로
         팔이 아래로 떨어지지 않는다.
       - 각도를 믿을 수 없는 스텝, 늦은 스텝, 팔이 목표를 따라오지 못하는 스텝이 계속된다(arm_watchdog.py).
       - 사람이 멈춤 키를 눌렀다.

스텝마다 두 번 호출한다. 각도를 읽은 바로 뒤에 check를, 정책이 목표를 낸 뒤에 judge를 호출한다.
한계값과 그렇게 정한 이유는 guard_limits.py에 있다.
"""

from dataclasses import dataclass

import numpy
from arm_shape import ArmShape
from arm_watchdog import ArmWatchdog
from gap_keeper import GapKeeper
from guard_limits import GuardLimits


@dataclass(frozen=True)
class Judgment:
    """한 스텝의 판단: 팔에 보낼 목표, 이유, 멈췄는지."""

    targets: numpy.ndarray
    reason: str
    is_stopped: bool


class ArmGuard:
    """마지막에 보낸 목표(targets)를 저장한다. 마지막으로 믿을 수 있던 각도는 angles로 읽는다."""

    def __init__(self, limits: GuardLimits, shape: ArmShape) -> None:
        self.limits = limits
        self.shape = shape

    def start_from(self, angles: numpy.ndarray) -> None:
        """지금 각도를 첫 목표로 정한다. 그래서 첫 스텝에 팔이 갑자기 움직이지 않는다."""
        self.watch = ArmWatchdog(self.limits, angles)
        self.keeper = GapKeeper(self.limits, self.shape)
        self.targets = angles
        self.stop_reason: str | None = None

    @property
    def angles(self) -> numpy.ndarray:
        return self.watch.angles

    def check(self, measured_positions: numpy.ndarray, previous_step_duration_s: float) -> None:
        angles_before = self.angles
        resting_angles = self.shape.compute_resting_angles(self.targets)
        self.watch.check(measured_positions, resting_angles, previous_step_duration_s)
        if self.watch.get_hold_reason() is None:
            self.keeper.update_speed(angles_before, self.angles)
            self.keeper.learn_sag(angles_before, self.angles, self.targets)

    def judge(self, requested_targets: numpy.ndarray) -> Judgment:
        """이 스텝에 보낼 목표를 정한다. 정한 목표는 다음 스텝에서 '직전 목표'가 된다."""
        stop_reason = self.watch.get_stop_reason()
        if stop_reason is not None:
            self.stop(stop_reason)
        if self.stop_reason is not None:
            return Judgment(self.targets, self.stop_reason, is_stopped=True)
        hold_reason = self.watch.get_hold_reason()
        if hold_reason is not None:
            return Judgment(self.targets, hold_reason, is_stopped=False)
        reason, self.targets = self.keeper.choose(self.angles, self.targets, requested_targets)
        return Judgment(self.targets, reason, is_stopped=False)

    def stop(self, reason: str) -> None:
        """마지막으로 믿을 수 있던 각도에서 멈춘다. 이미 멈췄으면 처음 멈춘 위치와 이유를 그대로 둔다."""
        if self.stop_reason is None:
            targets = self.shape.compute_holding_targets(self.angles)
            self.targets = numpy.clip(targets, self.keeper.lowest_targets, self.keeper.highest_targets)
            self.stop_reason = reason
