"""안전 장치의 테스트: 한계 안으로 제한하기, 틈 지키기, 비정상인 스텝에 직전 목표를 유지하기, 계속되면 멈추기."""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from arm_guard import ArmGuard  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from arm_shape import MAX_CHECKED_GAP_M, ArmShape  # noqa: E402  위와 같은 이유다.
from arm_watchdog import ArmWatchdog  # noqa: E402  위와 같은 이유다.
from gap_keeper import (  # noqa: E402  위와 같은 이유다.
    Conditions,
    GapKeeper,
    find_nearest_feasible_targets,
    make_range_constraints,
)
from guard_limits import (  # noqa: E402  위와 같은 이유다.
    GAP_UNCHANGED,
    HOLD_GAP_KEEPING,
    STOP_ABNORMAL_POSITIONS,
    STOP_LATE_STEP,
    STOP_NOT_FOLLOWING,
    STOP_REQUESTED_BY_PERSON,
    GuardLimits,
)
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS  # noqa: E402  위와 같은 이유다.
from so101_table_scene import SO101_MODEL_FILE  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")

LIMITS = GuardLimits()
STIFFNESS_LIKE_REAL_ARM = (15.9,) * 6
STEP_DURATION_S = 1.0 / 30.0
START_POSE = numpy.array(START_POSE_OF_THE_ARM_IN_RADIANS)
# 팔을 앞으로 뻗어 책상과 자기 몸에서 모두 먼 자세.
FREE_SPACE_POSE = numpy.array([0.0, -0.6, 0.6, 0.3, 0.0, 0.0])
SMALL_STEP = 0.02


@pytest.fixture(scope="module")
def shape() -> ArmShape:
    return ArmShape(MAX_CHECKED_GAP_M, STIFFNESS_LIKE_REAL_ARM)


@pytest.fixture
def guard(shape: ArmShape) -> ArmGuard:
    guard = ArmGuard(LIMITS, shape)
    guard.start_from(FREE_SPACE_POSE)
    return guard


def test_small_change_in_free_space_is_unchanged(guard: ArmGuard) -> None:
    requested_targets = FREE_SPACE_POSE + SMALL_STEP
    guard.check(FREE_SPACE_POSE, STEP_DURATION_S)
    judgment = guard.judge(requested_targets)
    assert judgment.reason == GAP_UNCHANGED
    assert numpy.array_equal(judgment.targets, requested_targets)


def test_large_change_is_clipped_to_limit(guard: ArmGuard) -> None:
    guard.check(FREE_SPACE_POSE, STEP_DURATION_S)
    judgment = guard.judge(FREE_SPACE_POSE + 1.0)
    assert judgment.targets == pytest.approx(FREE_SPACE_POSE + LIMITS.max_target_change_rad)


def test_targets_stay_within_joint_ranges(shape: ArmShape) -> None:
    guard = ArmGuard(LIMITS, shape)
    guard.start_from(FREE_SPACE_POSE)
    max_targets = guard.keeper.highest_targets
    for _ in range(80):
        guard.check(guard.targets, STEP_DURATION_S)
        guard.judge(guard.targets + numpy.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert guard.targets[0] == pytest.approx(max_targets[0])


def test_arm_is_kept_away_from_desk(shape: ArmShape) -> None:
    """어깨를 계속 앞으로 숙이라는 목표를 준다. 팔이 목표를 그대로 따라간다고 해도 책상에 닿지 않아야 한다."""
    guard = ArmGuard(LIMITS, shape)
    guard.start_from(FREE_SPACE_POSE)
    reasons = set()
    for _ in range(120):
        angles = shape.compute_resting_angles(guard.targets)
        guard.check(angles, STEP_DURATION_S)
        reasons.add(guard.judge(guard.targets + numpy.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])).reason)
        assert shape.compute_min_gap(shape.compute_resting_angles(guard.targets)) > 0.0
    assert HOLD_GAP_KEEPING in reasons


def test_gap_remains_while_arm_moves_down(shape: ArmShape) -> None:
    """어깨를 0.002rad씩 숙이면 손끝이 0.6mm쯤씩 내려간다. 틈도 그만큼씩만 바뀌어야 한다.

    몸체의 여유를 그대로 두면 어떤 자세에서 틈이 하나도 나오지 않아, 8mm이던 틈이 갑자기 30mm가 된다.
    """
    gaps = []
    for shoulder in numpy.arange(0.3, 0.75, 0.002):
        gaps.append(shape.compute_min_gap(numpy.array([0.0, shoulder, -0.0912, -0.0413, 0.0, 0.0])))
    assert min(gaps) < 0.0
    assert numpy.max(numpy.abs(numpy.diff(gaps))) < 0.002


def test_fast_arm_is_corrected_before_reaching_desk(shape: ArmShape) -> None:
    """시뮬레이션에서 책상에 닿은 에피소드의 각도와 목표다. 도달할 자세는 책상에서 멀지만, 두 스텝 뒤에 닿는다."""
    angles_before = numpy.array([-0.762, -0.186, 0.584, 0.905, -0.612, -0.147])
    angles = numpy.array([-0.772, -0.137, 0.583, 0.868, -0.629, -0.147])
    current_targets = numpy.array([-0.785, -0.066, 0.489, 0.723, -0.656, -0.147])
    requested_targets = numpy.array([-0.776, -0.016, 0.457, 0.673, -0.663, -0.147])
    reasons = {}
    for look_ahead_steps in (0, 2):
        gap_keeper = GapKeeper(GuardLimits(look_ahead_steps=look_ahead_steps), shape)
        gap_keeper.update_speed(angles_before, angles)
        reasons[look_ahead_steps], _ = gap_keeper.choose(angles, current_targets, requested_targets)
    assert reasons == {0: GAP_UNCHANGED, 2: HOLD_GAP_KEEPING}


def test_one_abnormal_reading_holds_and_five_in_a_row_stop(guard: ArmGuard) -> None:
    strange = FREE_SPACE_POSE + 1.0
    for index in range(1, LIMITS.stop_step_count + 1):
        guard.check(strange, 0.0)
        judgment = guard.judge(FREE_SPACE_POSE + SMALL_STEP)
        assert judgment.reason == STOP_ABNORMAL_POSITIONS
        assert judgment.is_stopped == (index == LIMITS.stop_step_count)
    guard.check(FREE_SPACE_POSE, STEP_DURATION_S)
    assert guard.judge(FREE_SPACE_POSE + SMALL_STEP).is_stopped


def test_missing_readings_count_as_abnormal(guard: ArmGuard) -> None:
    guard.check(numpy.full(6, numpy.nan), STEP_DURATION_S)
    assert guard.judge(FREE_SPACE_POSE + SMALL_STEP).reason == STOP_ABNORMAL_POSITIONS
    guard.check(FREE_SPACE_POSE, STEP_DURATION_S)
    assert guard.judge(FREE_SPACE_POSE + SMALL_STEP).reason == GAP_UNCHANGED


def test_larger_change_is_allowed_after_missing_readings() -> None:
    watch = ArmWatchdog(LIMITS, FREE_SPACE_POSE)
    movement = FREE_SPACE_POSE + 2.5 * LIMITS.max_position_change_rad
    watch.check(movement, FREE_SPACE_POSE, STEP_DURATION_S)
    assert watch.abnormal_position_step_count == 1
    watch.check(movement, FREE_SPACE_POSE, STEP_DURATION_S)
    assert watch.abnormal_position_step_count == 2
    watch.check(movement, FREE_SPACE_POSE, STEP_DURATION_S)
    assert watch.abnormal_position_step_count == 0
    assert numpy.array_equal(watch.angles, movement)


def test_late_steps_hold_and_then_stop(guard: ArmGuard) -> None:
    judgments = []
    for _ in range(LIMITS.stop_step_count):
        guard.check(FREE_SPACE_POSE, 0.1)
        judgments.append(guard.judge(FREE_SPACE_POSE + SMALL_STEP))
    assert {judgment.reason for judgment in judgments} == {STOP_LATE_STEP}
    assert [judgment.is_stopped for judgment in judgments] == [False, False, False, False, True]


def test_stalled_joint_stops_the_arm(shape: ArmShape) -> None:
    guard = ArmGuard(LIMITS, shape)
    guard.start_from(FREE_SPACE_POSE)
    push = numpy.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    resting_pose = shape.compute_resting_angles(FREE_SPACE_POSE)
    judgment = None
    steps = 0
    while judgment is None or not judgment.is_stopped:
        guard.check(resting_pose, STEP_DURATION_S)
        judgment = guard.judge(guard.targets + push)
        steps += 1
        assert steps < 20
    assert judgment.reason == STOP_NOT_FOLLOWING
    assert shape.compute_resting_angles(judgment.targets) == pytest.approx(resting_pose, abs=1e-3)


def test_person_can_stop_the_arm(guard: ArmGuard, shape: ArmShape) -> None:
    guard.check(FREE_SPACE_POSE, STEP_DURATION_S)
    guard.stop(STOP_REQUESTED_BY_PERSON)
    judgment = guard.judge(FREE_SPACE_POSE + SMALL_STEP)
    assert judgment.is_stopped
    assert judgment.reason == STOP_REQUESTED_BY_PERSON
    assert shape.compute_resting_angles(judgment.targets) == pytest.approx(FREE_SPACE_POSE, abs=1e-3)


def test_nearest_targets_satisfy_constraints_with_minimal_change() -> None:
    """원점에서 가장 가까운 x + y >= 1인 점은 (0.5, 0.5)다. x가 0.3을 넘지 못하면 (0.3, 0.7)이다."""
    line = Conditions(numpy.array([[1.0, 1.0]]), numpy.array([1.0]))
    assert find_nearest_feasible_targets(line, numpy.zeros(2)) == pytest.approx([0.5, 0.5], abs=1e-4)
    box = make_range_constraints(numpy.array([-1.0, -1.0]), numpy.array([0.3, 1.0]))
    assert find_nearest_feasible_targets(line.limit_targets(box), numpy.zeros(2)) == pytest.approx([0.3, 0.7], abs=1e-3)
    already_good = numpy.array([2.0, 2.0])
    assert numpy.array_equal(find_nearest_feasible_targets(line, already_good), already_good)


def test_gap_gradient_matches_finite_differences(shape: ArmShape) -> None:
    """틈의 기울기를 기하학으로 계산한 값과, 관절을 조금 움직여 틈을 다시 계산한 값을 비교한다."""
    pose = numpy.array([0.0, 0.55, 0.55, 0.2, 0.0, 0.0])
    gaps = shape.compute_gaps(pose)
    assert gaps
    nearest = min(gaps, key=compute_distance)
    small_rotation = 1e-4
    for joint in range(1, 4):
        turned = pose.copy()
        turned[joint] += small_rotation
        measured_slope = (shape.compute_min_gap(turned) - nearest.distance) / small_rotation
        assert nearest.slopes[joint] == pytest.approx(measured_slope, abs=0.02)


def compute_distance(gap: object) -> float:
    return gap.distance


def test_arm_rests_below_targets_because_of_gravity(shape: ArmShape) -> None:
    resting = shape.compute_resting_angles(FREE_SPACE_POSE)
    target_height = shape.compute_gripper_position(FREE_SPACE_POSE)[2]
    resting_height = shape.compute_gripper_position(resting)[2]
    assert 0.0 < target_height - resting_height < 0.05


def test_sag_is_learned_only_while_arm_is_still(guard: ArmGuard, shape: ArmShape) -> None:
    expected = shape.compute_resting_angles(FREE_SPACE_POSE)
    lower = expected - 0.03
    for _ in range(60):
        guard.keeper.learn_sag(lower, lower, FREE_SPACE_POSE)
    assert guard.keeper.unexpected_sag == pytest.approx(numpy.full(6, 0.03), abs=1e-3)
    guard.keeper.learn_sag(lower, lower + 0.05, FREE_SPACE_POSE)
    assert guard.keeper.unexpected_sag == pytest.approx(numpy.full(6, 0.03), abs=1e-3)
    guard.keeper.forget()
    assert not guard.keeper.unexpected_sag.any()


def test_start_pose_has_enough_clearance(shape: ArmShape) -> None:
    assert shape.compute_min_gap(START_POSE) > LIMITS.min_gap_m
