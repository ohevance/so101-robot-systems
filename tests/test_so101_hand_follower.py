"""손의 명령을 관절 목표로 바꾸는 계산(역기구학, 목표를 옮기는 규칙)의 테스트."""

import math

import mujoco
import numpy
import pytest
from hand_command_from_keys import HandCommand
from so101_hand_follower import (
    COLUMN_OF_THE_POINTING_AXIS,
    AnswerOfTheHandFollower,
    SettingsOfTheHandFollower,
    So101HandFollower,
    angle_between_minus_pi_and_pi,
    pitch_of,
)
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS, build_the_model_of_the_environment
from so101_table_scene import CENTER_OF_THE_BOX, places_of_the_block

SECONDS_OF_ONE_STEP = 1.0 / 30.0
STRAIGHT_DOWN = math.pi / 2


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


@pytest.fixture
def follower(model: mujoco.MjModel) -> So101HandFollower:
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    follower.start_from(numpy.array(START_POSE_OF_THE_ARM_IN_RADIANS))
    return follower


def follow_with_the_hand_on_the_target(follower: So101HandFollower, command: HandCommand, steps: int) -> None:
    """실제 손이 목표를 바로 따라온다고 보고(앞서가는 거리의 제한이 걸리지 않게) 명령을 되풀이한다."""
    for _ in range(steps):
        follower.follow(command, follower.target_of_the_hand.copy(), SECONDS_OF_ONE_STEP)


def test_the_pitch_is_the_sum_of_the_three_parallel_joints(model: mujoco.MjModel) -> None:
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    generator = numpy.random.default_rng(0)
    for _ in range(50):
        angles = generator.uniform(follower.lowest_angles, follower.highest_angles)
        pointing_axis = follower.axis_of_the_hand_at(angles, COLUMN_OF_THE_POINTING_AXIS)
        angle_below_the_horizon = math.asin(-pointing_axis[2])
        # 합이 90도를 넘으면 그리퍼가 뒤로 넘어간 자세라 asin으로는 구별되지 않는다. sin 값으로 견준다.
        assert math.sin(pitch_of(angles[:4])) == pytest.approx(math.sin(angle_below_the_horizon), abs=1e-9)


def answer_after_several_calls(
    follower: So101HandFollower, target: numpy.ndarray, number_of_calls: int
) -> AnswerOfTheHandFollower:
    """조종할 때처럼 앞의 답에서 이어서 여러 번 풀어, 다 고쳐진 답을 얻는다."""
    answer = follower.angles_that_put_the_hand_on(target, follower.targets_of_the_joints)
    for _ in range(number_of_calls):
        start = follower.targets_of_the_joints.copy()
        start[:4] = answer.angles_of_the_four_joints
        answer = follower.angles_that_put_the_hand_on(target, start)
    return answer


@pytest.mark.parametrize("number_of_the_place", [1, 2, 3, 4, 5])
def test_at_the_height_of_the_grasp_the_hand_reaches_the_block_looking_straight_down(
    follower: So101HandFollower, number_of_the_place: int
) -> None:
    forward, left = places_of_the_block()[number_of_the_place]
    answer = answer_after_several_calls(follower, numpy.array([forward, left, 0.018]), 5)
    assert answer.error < 0.0002
    assert answer.pitch == pytest.approx(STRAIGHT_DOWN, abs=0.01)
    assert numpy.all(answer.angles_of_the_four_joints >= follower.lowest_angles[:4])
    assert numpy.all(answer.angles_of_the_four_joints <= follower.highest_angles[:4])


@pytest.mark.parametrize("number_of_the_place", [1, 2, 3, 4, 5])
def test_ten_centimeters_above_the_block_the_place_is_reached_and_the_hand_looks_nearly_down(
    follower: So101HandFollower, number_of_the_place: int
) -> None:
    # 이 높이에서는 팔의 길이 때문에 똑바로 내려다볼 수 없는 자리가 있다.
    # 자리는 맞추고 기울기는 될 수 있는 데까지만 간다.
    forward, left = places_of_the_block()[number_of_the_place]
    answer = answer_after_several_calls(follower, numpy.array([forward, left, 0.10]), 5)
    assert answer.error < 0.0002
    assert STRAIGHT_DOWN - 0.3 < answer.pitch < STRAIGHT_DOWN + 0.01


def test_above_the_far_box_the_place_is_kept_and_the_pitch_is_given_up(follower: So101HandFollower) -> None:
    forward, left = CENTER_OF_THE_BOX
    answer = answer_after_several_calls(follower, numpy.array([forward, left, 0.14]), 10)
    assert answer.error < 0.0005
    assert answer.pitch < STRAIGHT_DOWN - 0.3


def test_a_target_out_of_reach_gives_finite_angles_inside_the_limits(follower: So101HandFollower) -> None:
    answer = follower.angles_that_put_the_hand_on(numpy.array([0.80, 0.0, 0.10]), follower.targets_of_the_joints)
    assert numpy.all(numpy.isfinite(answer.angles_of_the_four_joints))
    assert numpy.all(answer.angles_of_the_four_joints >= follower.lowest_angles[:4])
    assert numpy.all(answer.angles_of_the_four_joints <= follower.highest_angles[:4])
    assert answer.error > 0.3


def test_holding_a_key_for_one_second_moves_the_target_by_the_speed(follower: So101HandFollower) -> None:
    start = follower.target_of_the_hand.copy()
    follow_with_the_hand_on_the_target(follower, HandCommand(upward=1), 30)
    moved = follower.target_of_the_hand - start
    assert moved[2] == pytest.approx(follower.settings.speed_of_the_hand, abs=0.003)
    assert abs(moved[0]) < 0.003
    assert abs(moved[1]) < 0.003


def test_the_target_does_not_run_ahead_of_a_hand_that_is_stuck(follower: So101HandFollower) -> None:
    place_of_the_stuck_hand = follower.target_of_the_hand.copy()
    for _ in range(90):
        follower.follow(HandCommand(upward=1), place_of_the_stuck_hand, SECONDS_OF_ONE_STEP)
    lead = float(numpy.linalg.norm(follower.target_of_the_hand - place_of_the_stuck_hand))
    assert lead <= follower.settings.longest_lead_of_the_target + 1e-9


def test_the_target_does_not_go_below_the_lowest_height(follower: So101HandFollower) -> None:
    follow_with_the_hand_on_the_target(follower, HandCommand(upward=-1), 60)
    assert follower.target_of_the_hand[2] >= follower.settings.lowest_height_of_the_hand - 0.0025


def test_the_target_does_not_pile_up_where_the_arm_cannot_reach(follower: So101HandFollower) -> None:
    follow_with_the_hand_on_the_target(follower, HandCommand(forward=1), 300)
    reached = follower.place_of_the_hand_at(follower.targets_of_the_joints)
    miss = float(numpy.linalg.norm(follower.target_of_the_hand - reached))
    assert miss <= follower.settings.longest_miss_to_keep_in_the_target + 1e-6


def test_turning_changes_the_direction_of_the_jaws_by_the_speed(follower: So101HandFollower) -> None:
    follow_with_the_hand_on_the_target(follower, HandCommand(upward=1), 30)
    direction_before = follower.wanted_direction_of_the_jaws
    follow_with_the_hand_on_the_target(follower, HandCommand(turn=-1), 30)
    turned = angle_between_minus_pi_and_pi(follower.wanted_direction_of_the_jaws - direction_before)
    assert turned == pytest.approx(-follower.settings.speed_of_the_turn, abs=0.02)
    reached = follower.direction_of_the_jaws_at(follower.targets_of_the_joints)
    assert reached == pytest.approx(follower.wanted_direction_of_the_jaws, abs=1e-3)


def test_the_direction_of_the_jaws_stays_while_the_hand_moves_sideways(follower: So101HandFollower) -> None:
    follow_with_the_hand_on_the_target(follower, HandCommand(upward=1), 20)
    direction_before = follower.wanted_direction_of_the_jaws
    pan_before = follower.targets_of_the_joints[0]
    follow_with_the_hand_on_the_target(follower, HandCommand(left=-1), 45)
    assert abs(follower.targets_of_the_joints[0] - pan_before) > 0.3
    direction_after = follower.direction_of_the_jaws_at(follower.targets_of_the_joints)
    assert direction_after == pytest.approx(direction_before, abs=2e-3)


def test_the_gripper_opens_and_closes_between_its_two_angles(follower: So101HandFollower) -> None:
    angle_at_the_start = follower.targets_of_the_joints[5]
    follow_with_the_hand_on_the_target(follower, HandCommand(), 5)
    assert follower.targets_of_the_joints[5] == pytest.approx(angle_at_the_start)
    follow_with_the_hand_on_the_target(follower, HandCommand(grip=1), 60)
    assert follower.targets_of_the_joints[5] == pytest.approx(follower.settings.angle_of_the_open_gripper)
    follow_with_the_hand_on_the_target(follower, HandCommand(grip=-1), 60)
    assert follower.targets_of_the_joints[5] == pytest.approx(follower.settings.angle_of_the_closed_gripper)


def test_the_targets_stay_inside_the_limits_of_the_joints(follower: So101HandFollower) -> None:
    commands = (HandCommand(forward=1, left=1, upward=1, turn=1), HandCommand(forward=-1, left=-1, upward=-1, turn=-1))
    for command in commands:
        for _ in range(200):
            targets = follower.follow(command, follower.target_of_the_hand.copy(), SECONDS_OF_ONE_STEP)
            assert numpy.all(numpy.isfinite(targets))
            assert numpy.all(targets >= follower.lowest_angles - 1e-9)
            assert numpy.all(targets <= follower.highest_angles + 1e-9)
