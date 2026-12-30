"""안전 장치: 한계 안으로 자르기, 틈 지키기, 이상한 스텝에 버티기, 이어지면 멈추기."""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from guard_of_the_arm import GuardOfTheArm  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from keeper_of_the_gaps import (  # noqa: E402  위와 같은 이유다.
    Conditions,
    KeeperOfTheGaps,
    conditions_of_a_range,
    nearest_targets_that_meet,
)
from limits_of_the_guard import (  # noqa: E402  위와 같은 이유다.
    ANGLES_THAT_CANNOT_BE,
    ARM_DOES_NOT_FOLLOW,
    ASKED_BY_THE_PERSON,
    GAPS_WERE_KEPT,
    GOES_AS_ASKED,
    STEP_TOOK_TOO_LONG,
    LimitsOfTheGuard,
)
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm  # noqa: E402  위와 같은 이유다.
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS  # noqa: E402  위와 같은 이유다.
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.
from watch_of_the_arm import WatchOfTheArm  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")

LIMITS = LimitsOfTheGuard()
STIFFNESS_LIKE_THE_REAL_ARM = (15.9,) * 6
SECONDS_OF_A_STEP = 1.0 / 30.0
START_POSE = numpy.array(START_POSE_OF_THE_ARM_IN_RADIANS)
# 팔을 앞으로 뻗어 책상과 제 몸에서 모두 먼 자세.
POSE_IN_THE_AIR = numpy.array([0.0, -0.6, 0.6, 0.3, 0.0, 0.0])
SMALL_STEP = 0.02


@pytest.fixture(scope="module")
def shape() -> ShapeOfTheArm:
    return ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, STIFFNESS_LIKE_THE_REAL_ARM)


@pytest.fixture
def guard(shape: ShapeOfTheArm) -> GuardOfTheArm:
    guard = GuardOfTheArm(LIMITS, shape)
    guard.start_from(POSE_IN_THE_AIR)
    return guard


def test_a_small_change_in_the_air_goes_as_asked(guard: GuardOfTheArm) -> None:
    wanted = POSE_IN_THE_AIR + SMALL_STEP
    guard.look_at(POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    judgment = guard.judge(wanted)
    assert judgment.reason == GOES_AS_ASKED
    assert numpy.array_equal(judgment.targets, wanted)


def test_a_large_change_is_cut_to_the_limit(guard: GuardOfTheArm) -> None:
    guard.look_at(POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    judgment = guard.judge(POSE_IN_THE_AIR + 1.0)
    assert judgment.targets == pytest.approx(POSE_IN_THE_AIR + LIMITS.largest_change_of_a_target)


def test_targets_never_leave_the_range_of_the_joints(shape: ShapeOfTheArm) -> None:
    guard = GuardOfTheArm(LIMITS, shape)
    guard.start_from(POSE_IN_THE_AIR)
    highest = guard.keeper.highest_targets
    for _ in range(80):
        guard.look_at(guard.targets, SECONDS_OF_A_STEP)
        guard.judge(guard.targets + numpy.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert guard.targets[0] == pytest.approx(highest[0])


def test_the_arm_is_kept_off_the_desk(shape: ShapeOfTheArm) -> None:
    """어깨를 계속 앞으로 숙이라는 목표를 준다. 팔이 목표를 그대로 따라간다고 해도 책상에 닿지 않아야 한다."""
    guard = GuardOfTheArm(LIMITS, shape)
    guard.start_from(POSE_IN_THE_AIR)
    reasons = set()
    for _ in range(120):
        angles = shape.resting_angles(guard.targets)
        guard.look_at(angles, SECONDS_OF_A_STEP)
        reasons.add(guard.judge(guard.targets + numpy.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])).reason)
        assert shape.smallest_gap_at(shape.resting_angles(guard.targets)) > 0.0
    assert GAPS_WERE_KEPT in reasons


def test_the_gap_does_not_vanish_while_the_arm_comes_down(shape: ShapeOfTheArm) -> None:
    """어깨를 0.002rad씩 숙이면 손끝이 0.6mm쯤씩 내려간다. 틈도 그만큼씩만 바뀌어야 한다.

    몸체의 여유를 그대로 두면 어떤 자세에서 틈이 하나도 나오지 않아, 8mm이던 틈이 갑자기 30mm가 된다.
    """
    gaps = []
    for shoulder in numpy.arange(0.3, 0.75, 0.002):
        gaps.append(shape.smallest_gap_at(numpy.array([0.0, shoulder, -0.0912, -0.0413, 0.0, 0.0])))
    assert min(gaps) < 0.0
    assert numpy.max(numpy.abs(numpy.diff(gaps))) < 0.002


def test_a_fast_arm_is_corrected_before_it_comes_near_the_desk(shape: ShapeOfTheArm) -> None:
    """시뮬레이션에서 책상에 닿은 시도의 각도와 목표다. 가서 설 자세는 책상에서 멀지만, 두 스텝 뒤에 닿는다."""
    angles_before = numpy.array([-0.762, -0.186, 0.584, 0.905, -0.612, -0.147])
    angles = numpy.array([-0.772, -0.137, 0.583, 0.868, -0.629, -0.147])
    targets_now = numpy.array([-0.785, -0.066, 0.489, 0.723, -0.656, -0.147])
    wanted_targets = numpy.array([-0.776, -0.016, 0.457, 0.673, -0.663, -0.147])
    reasons = {}
    for steps_to_look_ahead in (0, 2):
        keeper = KeeperOfTheGaps(LimitsOfTheGuard(steps_to_look_ahead=steps_to_look_ahead), shape)
        keeper.see_the_speed(angles_before, angles)
        reasons[steps_to_look_ahead], _ = keeper.choose(angles, targets_now, wanted_targets)
    assert reasons == {0: GOES_AS_ASKED, 2: GAPS_WERE_KEPT}


def test_one_strange_reading_holds_and_five_in_a_row_stop(guard: GuardOfTheArm) -> None:
    strange = POSE_IN_THE_AIR + 1.0
    for number in range(1, LIMITS.steps_in_a_row_before_a_stop + 1):
        guard.look_at(strange, 0.0)
        judgment = guard.judge(POSE_IN_THE_AIR + SMALL_STEP)
        assert judgment.reason == ANGLES_THAT_CANNOT_BE
        assert judgment.is_stopped == (number == LIMITS.steps_in_a_row_before_a_stop)
    guard.look_at(POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    assert guard.judge(POSE_IN_THE_AIR + SMALL_STEP).is_stopped


def test_missing_readings_count_as_strange(guard: GuardOfTheArm) -> None:
    guard.look_at(numpy.full(6, numpy.nan), SECONDS_OF_A_STEP)
    assert guard.judge(POSE_IN_THE_AIR + SMALL_STEP).reason == ANGLES_THAT_CANNOT_BE
    guard.look_at(POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    assert guard.judge(POSE_IN_THE_AIR + SMALL_STEP).reason == GOES_AS_ASKED


def test_after_missing_readings_a_larger_change_is_possible() -> None:
    watch = WatchOfTheArm(LIMITS, POSE_IN_THE_AIR)
    moved = POSE_IN_THE_AIR + 2.5 * LIMITS.largest_change_of_an_angle
    watch.look_at(moved, POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    assert watch.steps_with_strange_angles == 1
    watch.look_at(moved, POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    assert watch.steps_with_strange_angles == 2
    watch.look_at(moved, POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    assert watch.steps_with_strange_angles == 0
    assert numpy.array_equal(watch.angles, moved)


def test_late_steps_hold_and_then_stop(guard: GuardOfTheArm) -> None:
    judgments = []
    for _ in range(LIMITS.steps_in_a_row_before_a_stop):
        guard.look_at(POSE_IN_THE_AIR, 0.1)
        judgments.append(guard.judge(POSE_IN_THE_AIR + SMALL_STEP))
    assert {judgment.reason for judgment in judgments} == {STEP_TOOK_TOO_LONG}
    assert [judgment.is_stopped for judgment in judgments] == [False, False, False, False, True]


def test_a_joint_that_does_not_follow_stops_the_arm(shape: ShapeOfTheArm) -> None:
    guard = GuardOfTheArm(LIMITS, shape)
    guard.start_from(POSE_IN_THE_AIR)
    push = numpy.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    still = shape.resting_angles(POSE_IN_THE_AIR)
    judgment = None
    steps = 0
    while judgment is None or not judgment.is_stopped:
        guard.look_at(still, SECONDS_OF_A_STEP)
        judgment = guard.judge(guard.targets + push)
        steps += 1
        assert steps < 20
    assert judgment.reason == ARM_DOES_NOT_FOLLOW
    assert shape.resting_angles(judgment.targets) == pytest.approx(still, abs=1e-3)


def test_the_person_can_stop_the_arm(guard: GuardOfTheArm, shape: ShapeOfTheArm) -> None:
    guard.look_at(POSE_IN_THE_AIR, SECONDS_OF_A_STEP)
    guard.stop(ASKED_BY_THE_PERSON)
    judgment = guard.judge(POSE_IN_THE_AIR + SMALL_STEP)
    assert judgment.is_stopped
    assert judgment.reason == ASKED_BY_THE_PERSON
    assert shape.resting_angles(judgment.targets) == pytest.approx(POSE_IN_THE_AIR, abs=1e-3)


def test_the_nearest_targets_meet_the_conditions_and_move_no_more_than_needed() -> None:
    """원점에서 가장 가까운 x + y >= 1인 점은 (0.5, 0.5)다. x가 0.3을 넘지 못하면 (0.3, 0.7)이다."""
    line = Conditions(numpy.array([[1.0, 1.0]]), numpy.array([1.0]))
    assert nearest_targets_that_meet(line, numpy.zeros(2)) == pytest.approx([0.5, 0.5], abs=1e-4)
    box = conditions_of_a_range(numpy.array([-1.0, -1.0]), numpy.array([0.3, 1.0]))
    assert nearest_targets_that_meet(line.together_with(box), numpy.zeros(2)) == pytest.approx([0.3, 0.7], abs=1e-3)
    already_good = numpy.array([2.0, 2.0])
    assert numpy.array_equal(nearest_targets_that_meet(line, already_good), already_good)


def test_the_slopes_of_a_gap_agree_with_turning_the_joints(shape: ShapeOfTheArm) -> None:
    """기울기를 기하로 셈한 것과, 관절을 조금 돌려 틈을 다시 잰 것을 견준다."""
    pose = numpy.array([0.0, 0.55, 0.55, 0.2, 0.0, 0.0])
    gaps = shape.gaps_at(pose)
    assert gaps
    nearest = min(gaps, key=distance_of)
    small_turn = 1e-4
    for joint in range(1, 4):
        turned = pose.copy()
        turned[joint] += small_turn
        measured_slope = (shape.smallest_gap_at(turned) - nearest.distance) / small_turn
        assert nearest.slopes[joint] == pytest.approx(measured_slope, abs=0.02)


def distance_of(gap: object) -> float:
    return gap.distance


def test_the_arm_rests_below_its_targets_by_the_weight(shape: ShapeOfTheArm) -> None:
    resting = shape.resting_angles(POSE_IN_THE_AIR)
    height_of_the_targets = shape.position_of_the_gripper(POSE_IN_THE_AIR)[2]
    height_when_resting = shape.position_of_the_gripper(resting)[2]
    assert 0.0 < height_of_the_targets - height_when_resting < 0.05


def test_the_sag_is_learned_only_while_the_arm_is_still(guard: GuardOfTheArm, shape: ShapeOfTheArm) -> None:
    expected = shape.resting_angles(POSE_IN_THE_AIR)
    lower = expected - 0.03
    for _ in range(60):
        guard.keeper.learn_the_sag(lower, lower, POSE_IN_THE_AIR)
    assert guard.keeper.sag_beyond_the_expected == pytest.approx(numpy.full(6, 0.03), abs=1e-3)
    guard.keeper.learn_the_sag(lower, lower + 0.05, POSE_IN_THE_AIR)
    assert guard.keeper.sag_beyond_the_expected == pytest.approx(numpy.full(6, 0.03), abs=1e-3)
    guard.keeper.forget()
    assert not guard.keeper.sag_beyond_the_expected.any()


def test_the_start_pose_has_room(shape: ShapeOfTheArm) -> None:
    assert shape.smallest_gap_at(START_POSE) > LIMITS.smallest_gap
