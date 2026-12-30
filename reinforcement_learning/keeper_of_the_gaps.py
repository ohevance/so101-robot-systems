"""틈을 지키는 부분: 정책이 바라는 목표에 가장 가까우면서, 팔이 책상과 제 몸에 너무 가까워지지 않는 목표를 고른다.

어떻게 고르나
  1. 지금의 각도에서 새 목표로 가는 길의 세 곳에서, 팔과 책상 사이와 팔의 두 부분 사이의 틈을 잰다. 팔은 무게 때문에
     목표보다 조금 처져서 선다. 처지는 만큼은 기록에서 찾은 버티는 힘(강성)으로 셈하고, 더 처지는 것은 보고 배운다.
     지금의 빠르기로 두 스텝 더 간 자세에서도 잰다. 빨리 움직이는 팔은 새 목표를 받아도 바로 서지 못한다.
  2. 목표를 조금 옮기면 틈이 얼마나 바뀌는지를 곧은 선으로 어림한다. 그러면 '틈을 5mm 남겨라'는 목표에 대한 조건이 된다.
  3. 조건을 모두 지키는 목표 가운데 정책이 바라는 것에 가장 가까운 것을 찾는다.
바라는 목표가 조건을 이미 지키면 그대로 돌려준다. 그래서 정책이 잘하고 있을 때는 끼어들지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from limits_of_the_guard import GAP_IS_TOO_SMALL, GAPS_WERE_KEPT, GOES_AS_ASKED, LimitsOfTheGuard
from shape_of_the_arm import Gap, ShapeOfTheArm
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

# 지금의 각도에서 가서 설 자세까지 가는 길에서, 틈을 재 보는 곳들. 길의 가운데가 끝보다 책상에 가까울 수 있다.
SHARES_OF_THE_WAY = (0.3, 0.6, 1.0)
# 목표를 1만큼 옮기면, 두 스텝 뒤에 관절은 이만큼 옮겨져 있다(기록에 맞춘 팔에서 0.29~0.35).
SHARE_OF_A_CHANGE_SEEN_AHEAD = 0.3
# 틈이 곧게 바뀐다고 보고 고르므로, 고른 뒤에 다시 잰 틈은 이만큼(m) 모자랄 수 있다.
ERROR_OF_THE_STRAIGHT_LINE = 0.001
# 이미 좁은 틈은 한 스텝에 이만큼(m)씩 벌린다.
WIDENING_IN_ONE_STEP = 0.001
# 멈춰 있는 스텝마다, 잰 처짐과 배운 처짐의 차이에서 이만큼을 배운다. 배우는 처짐은 0.06rad까지다.
SHARE_LEARNED_IN_ONE_STEP = 0.1
LARGEST_SAG_TO_LEARN = 0.06
ROUNDS_TO_FIND_THE_NEAREST_TARGETS = 100
# 조건에 이만큼(틈은 m, 각도는 rad) 모자란 것은 지킨 것으로 본다.
ERROR_THAT_IS_ALLOWED = 1e-5
# 관절을 돌려도 바뀌지 않는 틈(기울기의 제곱의 합이 1mm²/rad²보다 작은 것)은 이 방법으로 벌릴 수 없다.
SMALLEST_SLOPE_THAT_COUNTS = 1e-6
NUMBER_OF_JOINTS = len(NAMES_OF_THE_ARM_JOINTS)


@dataclass(frozen=True)
class PoseToLookAt:
    """틈을 재 볼 자세 하나. 목표를 1만큼 옮기면 이 자세의 각도는 share_of_the_target만큼 옮겨진다."""

    angles: numpy.ndarray
    share_of_the_target: float


@dataclass(frozen=True)
class Conditions:
    """목표가 지켜야 하는 조건들. 조건 하나는 slopes의 한 줄이고, (그 줄) x (목표)가 least 이상이면 지킨 것이다."""

    slopes: numpy.ndarray
    least: numpy.ndarray

    def are_met_by(self, targets: numpy.ndarray) -> bool:
        return bool(numpy.all(self.slopes @ targets >= self.least - ERROR_THAT_IS_ALLOWED))

    def together_with(self, others: "Conditions") -> "Conditions":
        return Conditions(numpy.vstack([self.slopes, others.slopes]), numpy.concatenate([self.least, others.least]))


def conditions_that_keep_the_gaps(
    gaps: Sequence[Gap], targets_now: numpy.ndarray, share_of_the_target: float, smallest_gap: float
) -> Conditions:
    """틈마다 smallest_gap을 남기라는 조건. 이미 그보다 좁으면, 한 스텝에 1mm씩 벌리라는 조건이 된다.

    gaps는 목표를 1만큼 옮기면 share_of_the_target(0~1)만큼 옮겨지는 자세에서 잰 틈이다. 한 스텝에 목표가 조금만
    움직이므로 틈은 곧게 바뀐다고 본다.
        새 틈 = 지금의 틈 + 비율 x 기울기 x (새 목표 - 지금의 목표)
    관절을 돌려도 바뀌지 않는 틈은 뺀다.
    """
    all_slopes = []
    least = []
    for gap in gaps:
        slopes = share_of_the_target * gap.slopes
        if float(slopes @ slopes) > SMALLEST_SLOPE_THAT_COUNTS:
            gap_to_leave = min(smallest_gap, gap.distance + WIDENING_IN_ONE_STEP)
            all_slopes.append(slopes)
            least.append(gap_to_leave - gap.distance + float(slopes @ targets_now))
    return Conditions(numpy.array(all_slopes).reshape(-1, len(targets_now)), numpy.array(least))


def conditions_of_a_range(lowest: numpy.ndarray, highest: numpy.ndarray) -> Conditions:
    """목표가 관절마다 두 값 사이에 있으라는 조건."""
    one_joint_each = numpy.eye(len(lowest))
    return Conditions(numpy.vstack([one_joint_each, -one_joint_each]), numpy.concatenate([lowest, -highest]))


def nearest_targets_that_meet(conditions: Conditions, wanted_targets: numpy.ndarray) -> numpy.ndarray:
    """조건을 모두 지키는 목표 가운데 바라는 목표에 가장 가까운 것(이차 계획 문제).

    모자란 조건 쪽으로 목표를 밀고, 너무 민 것은 되돌리는 일을 조건마다 되풀이하면 답에 다가간다(힐드레스의 방법).
    """
    targets = wanted_targets.copy()
    pushes = numpy.zeros(len(conditions.least))
    for _ in range(ROUNDS_TO_FIND_THE_NEAREST_TARGETS):
        if conditions.are_met_by(targets):
            break
        for index, (slopes, least) in enumerate(zip(conditions.slopes, conditions.least, strict=True)):
            push = max(float(least - slopes @ targets) / float(slopes @ slopes), -pushes[index])
            pushes[index] += push
            targets = targets + push * slopes
    return targets


class KeeperOfTheGaps:
    """배운 처짐(sag_beyond_the_expected)과 앞 스텝에 움직인 각도(change_in_the_last_step)를 갖고 있다.

    둘 다 관절마다 rad이고, 처음에는 0이다.
    """

    def __init__(self, limits: LimitsOfTheGuard, shape: ShapeOfTheArm) -> None:
        self.limits = limits
        self.shape = shape
        ranges = numpy.array([shape.model.actuator(name).ctrlrange for name in NAMES_OF_THE_ARM_JOINTS])
        self.lowest_targets = ranges[:, 0]
        self.highest_targets = ranges[:, 1]
        self.forget()

    def forget(self) -> None:
        """배운 처짐과 빠르기를 0으로 되돌린다. 학습에서 에피소드마다 다른 팔로 바꿀 때 쓴다."""
        self.sag_beyond_the_expected = numpy.zeros(NUMBER_OF_JOINTS)
        self.change_in_the_last_step = numpy.zeros(NUMBER_OF_JOINTS)

    def see_the_speed(self, angles_before: numpy.ndarray, angles: numpy.ndarray) -> None:
        self.change_in_the_last_step = angles - angles_before

    def learn_the_sag(self, angles_before: numpy.ndarray, angles: numpy.ndarray, targets: numpy.ndarray) -> None:
        """팔이 거의 멈춰 있을 때, 셈한 자세보다 얼마나 더 처져 있는지를 조금씩 배운다.

        모터가 기록에서 찾은 값보다 약하거나 짐이 있으면 더 처진다. 다음 자세를 셈할 때 이만큼을 함께 뺀다.
        """
        if float(numpy.max(numpy.abs(angles - angles_before))) >= self.limits.least_progress:
            return
        measured_sag = self.shape.resting_angles(targets) - angles
        sag_to_learn = numpy.clip(measured_sag, -LARGEST_SAG_TO_LEARN, LARGEST_SAG_TO_LEARN)
        self.sag_beyond_the_expected += SHARE_LEARNED_IN_ONE_STEP * (sag_to_learn - self.sag_beyond_the_expected)

    def range_of_this_step(self, targets_now: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        """이 스텝에 보낼 수 있는 가장 낮은 목표와 가장 높은 목표: 앞의 목표에서 0.05rad 안이고 관절의 범위 안이다."""
        largest_change = self.limits.largest_change_of_a_target
        lowest = numpy.maximum(targets_now - largest_change, self.lowest_targets)
        highest = numpy.minimum(targets_now + largest_change, self.highest_targets)
        return lowest, highest

    def poses_to_look_at(
        self, angles: numpy.ndarray, targets_now: numpy.ndarray, targets: numpy.ndarray
    ) -> list[PoseToLookAt]:
        """앞의 목표(targets_now)를 이 목표(targets)로 바꾸면 팔이 지날 자세들.

        지금의 각도에서 가서 설 자세까지의 길 세 곳과, 지금의 빠르기로 두 스텝 더 간 곳이다.
        """
        end = self.shape.resting_angles(targets) - self.sag_beyond_the_expected
        poses = [PoseToLookAt(angles + share * (end - angles), share) for share in SHARES_OF_THE_WAY]
        if self.limits.steps_to_look_ahead > 0:
            angles_ahead = angles + self.limits.steps_to_look_ahead * self.change_in_the_last_step
            angles_ahead = angles_ahead + SHARE_OF_A_CHANGE_SEEN_AHEAD * (targets - targets_now)
            poses.append(PoseToLookAt(angles_ahead, SHARE_OF_A_CHANGE_SEEN_AHEAD))
        return poses

    def gaps_on_the_way(
        self, angles: numpy.ndarray, targets_now: numpy.ndarray, targets: numpy.ndarray
    ) -> numpy.ndarray:
        """팔이 지날 자세마다 가장 좁은 틈(m)."""
        poses = self.poses_to_look_at(angles, targets_now, targets)
        return numpy.array([self.shape.smallest_gap_at(pose.angles) for pose in poses])

    def conditions_of_the_gaps(self, angles: numpy.ndarray, targets_now: numpy.ndarray) -> Conditions:
        conditions = Conditions(numpy.zeros((0, NUMBER_OF_JOINTS)), numpy.zeros(0))
        for pose in self.poses_to_look_at(angles, targets_now, targets_now):
            of_this_pose = conditions_that_keep_the_gaps(
                self.shape.gaps_at(pose.angles), targets_now, pose.share_of_the_target, self.limits.smallest_gap
            )
            conditions = conditions.together_with(of_this_pose)
        return conditions

    def choose(
        self, angles: numpy.ndarray, targets_now: numpy.ndarray, wanted_targets: numpy.ndarray
    ) -> tuple[str, numpy.ndarray]:
        """까닭과, 보낼 목표를 돌려준다. 틈을 남기는 목표를 찾지 못하면 앞의 목표(targets_now)를 그대로 돌려준다."""
        lowest, highest = self.range_of_this_step(targets_now)
        targets_in_the_range = numpy.clip(wanted_targets, lowest, highest)
        conditions_of_the_gaps = self.conditions_of_the_gaps(angles, targets_now)
        if conditions_of_the_gaps.are_met_by(targets_in_the_range):
            return GOES_AS_ASKED, targets_in_the_range
        conditions = conditions_of_the_gaps.together_with(conditions_of_a_range(lowest, highest))
        targets = numpy.clip(nearest_targets_that_meet(conditions, targets_in_the_range), lowest, highest)
        gaps_now = self.gaps_on_the_way(angles, targets_now, targets_now)
        gaps_to_leave = numpy.minimum(self.limits.smallest_gap, gaps_now) - ERROR_OF_THE_STRAIGHT_LINE
        if numpy.all(self.gaps_on_the_way(angles, targets_now, targets) >= gaps_to_leave):
            return GAPS_WERE_KEPT, targets
        return GAP_IS_TOO_SMALL, targets_now
