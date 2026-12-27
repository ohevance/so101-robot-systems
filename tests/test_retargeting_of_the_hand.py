"""손의 자리를 옮겨 따라가는 일의 테스트(retargeting_of_the_hand.py, motions_of_the_so101_hand.py, 판정의 선).

길이를 아는 작은 팔을 글로 적어 만들어 쓴다. 로봇 모델과 학습한 정책이 없어도 돈다.
"""

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")

import look_at_the_retargeting_from_so101_to_allex as look  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 한다.
import motions_of_the_so101_hand as motions  # noqa: E402
import retargeting_of_the_hand as retargeting  # noqa: E402
from inverse_kinematics_of_an_arm import ArmThatFollowsAHandTarget, SettingsOfTheInverseKinematics  # noqa: E402
from test_inverse_kinematics_of_an_arm import ANGLES_TO_START_FROM, SMALL_ARM, SMALL_ARM_TO_MEASURE  # noqa: E402

LENGTH_OF_THE_SMALL_ARM = 0.70
SHOULDER_OF_THE_SMALL_ARM = numpy.array([0.0, 0.0, 0.5])


def test_the_target_is_the_hand_seen_from_the_shoulder_made_larger_by_the_ratio() -> None:
    way = retargeting.WayToMoveTheHandTarget(
        shoulder_of_the_giving_robot=numpy.array([0.1, 0.0, 0.2]),
        shoulder_of_the_receiving_robot=numpy.array([0.0, -0.2, 0.7]),
        ratio_of_the_lengths=2.0,
    )
    one_hand = numpy.array([0.3, 0.1, 0.25])
    assert way.target_of_the_receiving_hand(one_hand) == pytest.approx([0.4, 0.0, 0.8])
    many_hands = numpy.array([[0.3, 0.1, 0.25], [0.1, 0.0, 0.2]])
    assert way.target_of_the_receiving_hand(many_hands) == pytest.approx(
        numpy.array([[0.4, 0.0, 0.8], [0.0, -0.2, 0.7]])
    )


def test_following_a_motion_measures_every_step_but_the_first() -> None:
    model = mujoco.MjModel.from_xml_string(SMALL_ARM)
    arm = ArmThatFollowsAHandTarget(model, SMALL_ARM_TO_MEASURE, SettingsOfTheInverseKinematics())
    targets = numpy.linspace([0.30, 0.20, 0.60], [0.30, -0.20, 0.60], 5)
    record = retargeting.empty_record()
    retargeting.follow_the_motion(arm, targets, ANGLES_TO_START_FROM, record)
    assert record.number_of_steps() == len(targets) - 1
    assert numpy.asarray(record.targets_of_the_hand) == pytest.approx(targets[1:])
    assert max(record.errors) <= SettingsOfTheInverseKinematics().error_that_is_small_enough
    assert min(record.seconds_of_the_calculation) > 0.0
    assert len(record.angles_of_the_joints[0]) == len(ANGLES_TO_START_FROM)
    # 같은 기록에 다음 움직임을 이어 적는다.
    retargeting.follow_the_motion(arm, targets, ANGLES_TO_START_FROM, record)
    assert record.number_of_steps() == 2 * (len(targets) - 1)


def test_the_summary_turns_the_steps_into_centimeters_and_milliseconds() -> None:
    record = retargeting.empty_record()
    record.errors.extend([0.001, 0.003, 0.002, 0.010])
    record.seconds_of_the_calculation.extend([0.001, 0.002, 0.003, 0.010])
    record.numbers_of_corrections.extend([1, 1, 2, 4])
    record.nearest_distances_to_the_body.extend([0.03, 0.01, -0.02, -0.005])
    record.joint_at_its_limit.extend([False, True, False, False])
    summary = retargeting.summary_of(record)
    assert summary.number_of_steps == len(record.errors)
    assert summary.mean_error == pytest.approx(0.4)
    assert summary.largest_error == pytest.approx(1.0)
    assert summary.middle_time == pytest.approx(2.5)
    assert summary.longest_time == pytest.approx(10.0)
    assert summary.mean_number_of_corrections == pytest.approx(2.0)
    assert summary.steps_overlapping_the_body == len([-0.02, -0.005])
    assert summary.deepest_overlap == pytest.approx(2.0)
    assert summary.percent_of_steps_with_a_joint_at_its_limit == pytest.approx(25.0)


def test_no_overlap_gives_a_depth_of_zero() -> None:
    record = retargeting.empty_record()
    record.errors.extend([0.001, 0.001])
    record.seconds_of_the_calculation.extend([0.001, 0.001])
    record.numbers_of_corrections.extend([1, 1])
    record.nearest_distances_to_the_body.extend([0.03, 0.02])
    record.joint_at_its_limit.extend([False, False])
    summary = retargeting.summary_of(record)
    assert summary.steps_overlapping_the_body == 0
    assert summary.deepest_overlap == pytest.approx(0.0)


def test_random_poses_keep_the_hand_inside_the_reach_and_are_the_same_for_the_same_seed() -> None:
    model = mujoco.MjModel.from_xml_string(SMALL_ARM)
    places = motions.places_of_the_hand_in_random_poses(model, SMALL_ARM_TO_MEASURE, 200, 7)
    assert places.shape == (200, 3)
    distances = numpy.linalg.norm(places - SHOULDER_OF_THE_SMALL_ARM, axis=1)
    assert distances.max() <= LENGTH_OF_THE_SMALL_ARM + 1e-9
    again = motions.places_of_the_hand_in_random_poses(model, SMALL_ARM_TO_MEASURE, 200, 7)
    assert again == pytest.approx(places)


def test_the_places_near_the_edge_are_those_far_from_the_shoulder() -> None:
    shoulder = numpy.zeros(3)
    places = numpy.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.4, 0.0, 0.0]])
    near_the_edge = motions.places_near_the_edge_of_the_reach(places, shoulder, 0.7)
    assert near_the_edge == pytest.approx(numpy.array([[0.0, 0.0, 0.3], [0.4, 0.0, 0.0]]))


def test_the_lines_of_the_judgment_come_from_the_reach_task_and_the_control_step() -> None:
    assert look.largest_error_of_the_judgment(2.0) == pytest.approx(0.03)
    assert look.longest_time_of_the_judgment() == pytest.approx(1.0 / 30.0 - 0.0145)


def test_the_way_of_the_judgment_is_one_of_the_ways_tried() -> None:
    ratio = 1.8
    ways = look.ways_to_try(ratio)
    methods = 2
    ratios = 2
    assert len(ways) == methods * ratios * len(look.MOST_CORRECTIONS_TO_TRY)
    assert look.way_of_the_judgment(ratio) in ways
    assert len(set(ways)) == len(ways)
