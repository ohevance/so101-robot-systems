"""팔을 지켜보는 부분: 읽은 각도와 걸린 시간이 이상한 스텝이 몇 번 이어졌는지 센다.

이상한 스텝은 셋이다.
  각도를 믿을 수 없음   읽지 못했거나(통신 오류), 한 스텝에 움직일 수 있는 것보다 많이 바뀌었다.
  제어가 늦음           앞의 스텝이 정해 둔 시간보다 오래 걸렸다.
  따라오지 못함         가서 설 자세와 벌어져 있는데 그쪽으로 움직이지 않는 관절이 있다.
                        무엇에 막혔거나, 모터의 힘이 빠졌거나, 읽은 각도가 굳은 것이다.
앞의 둘은 한 번이라도 있으면 그 스텝을 쉬게 하고, 셋 가운데 어느 것이든 이어지면 멈추게 한다.
"""

import numpy
from limits_of_the_guard import ANGLES_THAT_CANNOT_BE, ARM_DOES_NOT_FOLLOW, STEP_TOOK_TOO_LONG, LimitsOfTheGuard


class WatchOfTheArm:
    """마지막으로 믿을 수 있던 각도(angles)를 갖고 있다."""

    def __init__(self, limits: LimitsOfTheGuard, angles: numpy.ndarray) -> None:
        self.limits = limits
        self.angles = angles
        self.steps_with_strange_angles = 0
        self.late_steps = 0
        self.steps_without_following = numpy.zeros(len(angles), dtype=int)

    def look_at(
        self, angles_that_were_read: numpy.ndarray, resting_angles: numpy.ndarray, seconds_of_the_step_before: float
    ) -> None:
        """resting_angles는 앞의 스텝에 보낸 목표로 팔이 가서 설 자세다."""
        self.late_steps = counted(self.late_steps, is_wrong=seconds_of_the_step_before > self.limits.longest_step)
        is_strange = not self.are_possible(angles_that_were_read)
        self.steps_with_strange_angles = counted(self.steps_with_strange_angles, is_wrong=is_strange)
        if is_strange:
            return
        does_not_follow = self.joints_that_do_not_follow(angles_that_were_read, resting_angles)
        self.steps_without_following = numpy.where(does_not_follow, self.steps_without_following + 1, 0)
        self.angles = angles_that_were_read

    def are_possible(self, angles_that_were_read: numpy.ndarray) -> bool:
        """마지막으로 믿은 각도에서 그동안 움직일 수 있는 만큼만 바뀌었는가."""
        if not numpy.all(numpy.isfinite(angles_that_were_read)):
            return False
        steps_since_the_last_good_one = self.steps_with_strange_angles + 1
        largest_change = self.limits.largest_change_of_an_angle * steps_since_the_last_good_one
        return float(numpy.max(numpy.abs(angles_that_were_read - self.angles))) <= largest_change

    def joints_that_do_not_follow(
        self, angles_that_were_read: numpy.ndarray, resting_angles: numpy.ndarray
    ) -> numpy.ndarray:
        """관절마다, 가서 설 자세와 벌어져 있으면서 그쪽으로 움직이지 않았는가."""
        distances = resting_angles - angles_that_were_read
        progress = (angles_that_were_read - self.angles) * numpy.sign(distances)
        is_far = numpy.abs(distances) > self.limits.largest_distance_without_progress
        return is_far & (progress < self.limits.least_progress)

    def reason_to_hold(self) -> str | None:
        """이 스텝에 새 목표를 보내지 말아야 하는 까닭. 없으면 None이다."""
        if self.steps_with_strange_angles > 0:
            return ANGLES_THAT_CANNOT_BE
        if self.late_steps > 0:
            return STEP_TOOK_TOO_LONG
        return None

    def reason_to_stop(self) -> str | None:
        """이상한 스텝이 이어져 멈춰야 하는 까닭. 없으면 None이다."""
        most = self.limits.steps_in_a_row_before_a_stop
        if self.steps_without_following.max() >= most:
            return ARM_DOES_NOT_FOLLOW
        if self.steps_with_strange_angles >= most:
            return ANGLES_THAT_CANNOT_BE
        if self.late_steps >= most:
            return STEP_TOOK_TOO_LONG
        return None


def counted(steps_in_a_row: int, *, is_wrong: bool) -> int:
    """이상한 스텝이 이어지면 하나를 더하고, 괜찮은 스텝이 오면 0으로 돌아간다."""
    if is_wrong:
        return steps_in_a_row + 1
    return 0
