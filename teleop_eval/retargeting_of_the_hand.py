"""한 로봇의 손이 움직인 자리를 다른 로봇의 손의 목표로 옮기고, 그 목표를 역기구학으로 따라가며 잰다.

관절끼리 맞대지 않고 손의 자리를 옮긴다.

  받는 쪽 손의 목표 = 받는 쪽 어깨의 점 + 길이의 비 × (주는 쪽 손의 점 - 주는 쪽 어깨의 점)

어깨의 점은 두 로봇 모두 모든 관절이 0인 자세에서의 것으로 고정한다(arms_of_so101_and_allex.py의 네 점).
좌표의 방향은 두 로봇 파일의 것을 그대로 쓴다(x는 앞, y는 왼쪽, z는 위).
그래서 주는 쪽 손이 왼쪽으로 가면 받는 쪽 손도 왼쪽으로 간다.

재는 것은 스텝마다 넷이다.
  손끝 추적 오차   받는 쪽 손의 점과 그 목표 사이의 거리
  계산 시간        그 스텝의 역기구학에 든 시간(목표를 받아 각도를 낼 때까지)
  고친 횟수        그 스텝에서 각도를 고친 횟수
  몸과의 거리      받는 쪽 팔과 나머지 몸 사이의 가장 가까운 거리. 음수면 겹친 것이다(시간을 잰 뒤에 따로 계산한다)
"""

import time
from dataclasses import dataclass

import numpy
from inverse_kinematics_of_an_arm import ArmThatFollowsAHandTarget

CENTIMETERS_PER_METER = 100.0
MILLISECONDS_PER_SECOND = 1000.0
PERCENT = 100.0
PERCENT_OF_THE_HIGH_END_OF_THE_ERROR = 95
PERCENT_OF_THE_HIGH_END_OF_THE_TIME = 99
# 에피소드의 첫 목표는 정해 둔 자세에서 멀리 있다. 넉넉히 고쳐 손을 보내 놓고, 재는 것은 그다음 스텝부터다.
CORRECTIONS_FOR_THE_FIRST_TARGET = 200


@dataclass(frozen=True)
class WayToMoveTheHandTarget:
    """주는 쪽 손의 자리를 받는 쪽 손의 목표로 옮기는 방법."""

    shoulder_of_the_giving_robot: numpy.ndarray
    shoulder_of_the_receiving_robot: numpy.ndarray
    ratio_of_the_lengths: float

    def target_of_the_receiving_hand(self, hand_of_the_giving_robot: numpy.ndarray) -> numpy.ndarray:
        """주는 쪽 손의 자리(점 하나 또는 여러 줄)를 받는 쪽 손의 목표로 옮긴다."""
        from_the_shoulder = hand_of_the_giving_robot - self.shoulder_of_the_giving_robot
        return self.shoulder_of_the_receiving_robot + self.ratio_of_the_lengths * from_the_shoulder


@dataclass
class RecordOfTheFollowing:
    """움직임 하나(또는 여럿을 이어 붙인 것)를 따라가며 스텝마다 잰 값. 길이는 m, 시간은 초다."""

    targets_of_the_hand: list[numpy.ndarray]
    places_of_the_hand: list[numpy.ndarray]
    angles_of_the_joints: list[numpy.ndarray]
    errors: list[float]
    seconds_of_the_calculation: list[float]
    numbers_of_corrections: list[int]
    nearest_distances_to_the_body: list[float]
    joint_at_its_limit: list[bool]

    def number_of_steps(self) -> int:
        return len(self.errors)


def empty_record() -> RecordOfTheFollowing:
    return RecordOfTheFollowing([], [], [], [], [], [], [], [])


def bring_the_hand_to_the_first_target(
    arm: ArmThatFollowsAHandTarget, first_target: numpy.ndarray, angles_to_start_from: numpy.ndarray
) -> None:
    """정해 둔 자세에서 시작해 손을 첫 목표로 보낸다. 횟수가 다 될 때까지 follow를 되풀이한다."""
    arm.put_the_joints_at(angles_to_start_from)
    corrections_done = 0
    while corrections_done < CORRECTIONS_FOR_THE_FIRST_TARGET:
        answer = arm.follow(first_target)
        if answer.number_of_corrections == 0:
            break
        corrections_done += answer.number_of_corrections


def follow_the_motion(
    arm: ArmThatFollowsAHandTarget,
    targets_of_the_hand: numpy.ndarray,
    angles_to_start_from: numpy.ndarray,
    record: RecordOfTheFollowing,
) -> None:
    """목표들을 차례로 따라가며 스텝마다 잰 값을 record에 이어 적는다. 첫 목표는 보내 놓기만 하고 재지 않는다."""
    bring_the_hand_to_the_first_target(arm, targets_of_the_hand[0], angles_to_start_from)
    for target in targets_of_the_hand[1:]:
        started_at = time.perf_counter()
        answer = arm.follow(target)
        seconds = time.perf_counter() - started_at
        record.targets_of_the_hand.append(target.copy())
        record.places_of_the_hand.append(answer.place_of_the_hand)
        record.angles_of_the_joints.append(answer.angles_of_the_joints)
        record.errors.append(answer.error)
        record.seconds_of_the_calculation.append(seconds)
        record.numbers_of_corrections.append(answer.number_of_corrections)
        record.nearest_distances_to_the_body.append(arm.nearest_distance_to_the_rest_of_the_body())
        record.joint_at_its_limit.append(arm.a_joint_is_at_its_limit())


@dataclass(frozen=True)
class SummaryOfTheFollowing:
    """스텝마다 잰 값을 줄인 것. 오차와 깊이는 cm, 시간은 ms다."""

    number_of_steps: int
    mean_error: float
    high_end_of_the_error: float
    largest_error: float
    middle_time: float
    high_end_of_the_time: float
    longest_time: float
    mean_number_of_corrections: float
    steps_overlapping_the_body: int
    deepest_overlap: float
    percent_of_steps_with_a_joint_at_its_limit: float


def summary_of(record: RecordOfTheFollowing) -> SummaryOfTheFollowing:
    errors = numpy.asarray(record.errors) * CENTIMETERS_PER_METER
    times = numpy.asarray(record.seconds_of_the_calculation) * MILLISECONDS_PER_SECOND
    distances = numpy.asarray(record.nearest_distances_to_the_body) * CENTIMETERS_PER_METER
    deepest_overlap = 0.0
    if float(distances.min()) < 0.0:
        deepest_overlap = -float(distances.min())
    return SummaryOfTheFollowing(
        number_of_steps=record.number_of_steps(),
        mean_error=float(errors.mean()),
        high_end_of_the_error=float(numpy.percentile(errors, PERCENT_OF_THE_HIGH_END_OF_THE_ERROR)),
        largest_error=float(errors.max()),
        middle_time=float(numpy.median(times)),
        high_end_of_the_time=float(numpy.percentile(times, PERCENT_OF_THE_HIGH_END_OF_THE_TIME)),
        longest_time=float(times.max()),
        mean_number_of_corrections=float(numpy.mean(record.numbers_of_corrections)),
        steps_overlapping_the_body=int((distances < 0.0).sum()),
        deepest_overlap=deepest_overlap,
        percent_of_steps_with_a_joint_at_its_limit=float(numpy.mean(record.joint_at_its_limit)) * PERCENT,
    )
