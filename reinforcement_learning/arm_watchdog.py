"""팔을 감시하는 부분: 읽은 각도와 걸린 시간이 비정상인 스텝이 몇 번 연속됐는지 센다.

비정상인 스텝은 3가지다.
  각도를 믿을 수 없음   읽지 못했거나(통신 오류), 한 스텝에 움직일 수 있는 것보다 많이 바뀌었다.
  제어가 늦음           직전 스텝이 정해진 시간보다 오래 걸렸다.
  따라오지 못함         도달할 자세와 차이가 나는데도 그쪽으로 움직이지 않는 관절이 있다.
                        무언가에 막혔거나, 모터의 힘이 빠졌거나, 읽은 각도가 바뀌지 않는 것이다.
앞의 2가지는 한 번이라도 있으면 그 스텝에 직전 목표를 유지하게 하고, 3가지 모두 연속되면 멈추게 한다.
"""

import numpy
from guard_limits import STOP_ABNORMAL_POSITIONS, STOP_LATE_STEP, STOP_NOT_FOLLOWING, GuardLimits


class ArmWatchdog:
    """마지막으로 믿을 수 있던 각도(angles)를 저장한다."""

    def __init__(self, limits: GuardLimits, angles: numpy.ndarray) -> None:
        self.limits = limits
        self.angles = angles
        self.abnormal_position_step_count = 0
        self.late_steps = 0
        self.stalled_step_count = numpy.zeros(len(angles), dtype=int)

    def check(
        self, measured_positions: numpy.ndarray, resting_angles: numpy.ndarray, previous_step_duration_s: float
    ) -> None:
        """resting_angles는 직전 스텝에 보낸 목표로 팔이 도달할 자세다."""
        self.late_steps = count_consecutive_steps(
            self.late_steps, is_wrong=previous_step_duration_s > self.limits.max_step_duration_s
        )
        is_strange = not self.are_possible(measured_positions)
        self.abnormal_position_step_count = count_consecutive_steps(
            self.abnormal_position_step_count, is_wrong=is_strange
        )
        if is_strange:
            return
        is_stalled = self.find_stalled_joints(measured_positions, resting_angles)
        self.stalled_step_count = numpy.where(is_stalled, self.stalled_step_count + 1, 0)
        self.angles = measured_positions

    def are_possible(self, measured_positions: numpy.ndarray) -> bool:
        """마지막으로 믿을 수 있던 각도에서, 그동안 움직일 수 있는 만큼만 바뀌었는지 확인한다."""
        if not numpy.all(numpy.isfinite(measured_positions)):
            return False
        steps_since_last_valid = self.abnormal_position_step_count + 1
        max_change = self.limits.max_position_change_rad * steps_since_last_valid
        return float(numpy.max(numpy.abs(measured_positions - self.angles))) <= max_change

    def find_stalled_joints(self, measured_positions: numpy.ndarray, resting_angles: numpy.ndarray) -> numpy.ndarray:
        """관절마다, 도달할 자세와 차이가 나는데도 그쪽으로 움직이지 않았는지 확인한다."""
        distances = resting_angles - measured_positions
        progress = (measured_positions - self.angles) * numpy.sign(distances)
        is_far = numpy.abs(distances) > self.limits.max_stalled_distance_rad
        return is_far & (progress < self.limits.min_progress_rad)

    def get_hold_reason(self) -> str | None:
        """이 스텝에 새 목표를 보내지 말아야 하는 이유. 없으면 None이다."""
        if self.abnormal_position_step_count > 0:
            return STOP_ABNORMAL_POSITIONS
        if self.late_steps > 0:
            return STOP_LATE_STEP
        return None

    def get_stop_reason(self) -> str | None:
        """비정상인 스텝이 연속돼서 멈춰야 하는 이유. 없으면 None이다."""
        max_count = self.limits.stop_step_count
        if self.stalled_step_count.max() >= max_count:
            return STOP_NOT_FOLLOWING
        if self.abnormal_position_step_count >= max_count:
            return STOP_ABNORMAL_POSITIONS
        if self.late_steps >= max_count:
            return STOP_LATE_STEP
        return None


def count_consecutive_steps(consecutive_step_count: int, *, is_wrong: bool) -> int:
    """비정상인 스텝이면 1을 더하고, 정상인 스텝이면 0으로 되돌린다."""
    if is_wrong:
        return consecutive_step_count + 1
    return 0
