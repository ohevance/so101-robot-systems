"""정책을 팔에서 돌리는 코드: 단위 바꾸기, 학습 환경과 같은 움직임, 고장을 만났을 때."""

import dataclasses

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("onnxruntime")

from faults_of_the_arm import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    BLOCKED,
    JUMP,
    NO_ANSWER,
    Fault,
    FollowerWithAFault,
)
from follower_of_the_so101 import FollowerInTheSimulation, UnitsOfTheFollower  # noqa: E402  위와 같은 이유다.
from guard_of_the_arm import GuardOfTheArm  # noqa: E402  위와 같은 이유다.
from limits_of_the_guard import (  # noqa: E402  위와 같은 이유다.
    ANGLES_THAT_CANNOT_BE,
    ARM_DOES_NOT_FOLLOW,
    ASKED_BY_THE_PERSON,
    LimitsOfTheGuard,
)
from motors_of_the_so101 import MotorsOfTheTraining, the_same_motor_six_times  # noqa: E402  위와 같은 이유다.
from run_the_reach_policy_on_the_arm import (  # noqa: E402  위와 같은 이유다.
    ClockOfTheSimulation,
    RunnerOfTheReachPolicy,
    reach_one_target,
)
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm  # noqa: E402  위와 같은 이유다.
from so101_reach_environment import (  # noqa: E402  위와 같은 이유다.
    DEFAULT_TASK,
    KEY_OF_THE_TARGETS_IN_THE_OPTIONS,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import new_reach_environment, targets_of_the_evaluation  # noqa: E402  위와 같은 이유다.
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS  # noqa: E402  위와 같은 이유다.
from so101_table_scene import (  # noqa: E402  위와 같은 이유다.
    FILE_OF_THE_SO101_MODEL,
    NAME_OF_THE_GRIPPER_SITE,
    NAMES_OF_THE_ARM_JOINTS,
)

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")

MOTORS_OF_THE_RECORDS = the_same_motor_six_times(15.9, 0.53, 0.83, 0.2, 0.025, 4)
START_POSE = numpy.array(START_POSE_OF_THE_ARM_IN_RADIANS)
STEPS_OF_THE_TEST = 90
SMALLEST_DIFFERENCE = 1e-9


class PolicyThatGoesStraight:
    """시험에 쓰는 간단한 정책: 손끝에서 목표까지의 벡터를 보고 어깨와 팔꿈치를 조금씩 움직인다. 학습한 것이 아니다."""

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        to_the_target = observation[-3:]
        sideways = 4.0 * to_the_target[1]
        forward = 4.0 * to_the_target[0]
        downward = -4.0 * to_the_target[2]
        action = numpy.array([-sideways, forward + downward, downward - forward, 0.1, 0.0], dtype=numpy.float32)
        return numpy.clip(action, -1.0, 1.0)


def shape_of_the_records() -> ShapeOfTheArm:
    return ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, MOTORS_OF_THE_RECORDS.stiffness)


def runner_with(fault: Fault, *, person_stops_at_step: int | None = None) -> RunnerOfTheReachPolicy:
    clock = ClockOfTheSimulation()
    follower = FollowerWithAFault(FollowerInTheSimulation(MOTORS_OF_THE_RECORDS), clock, fault)

    def person_wants_to_stop() -> bool:
        return person_stops_at_step is not None and follower.step >= person_stops_at_step

    guard = GuardOfTheArm(LimitsOfTheGuard(), shape_of_the_records())
    return RunnerOfTheReachPolicy(PolicyThatGoesStraight(), follower, guard, clock, person_wants_to_stop)


def test_the_units_go_there_and_back() -> None:
    units = UnitsOfTheFollower(build_the_model_of_the_reach_environment())
    values = units.values_from(START_POSE)
    assert list(values) == [f"{name}.pos" for name in NAMES_OF_THE_ARM_JOINTS]
    assert values["shoulder_lift.pos"] == pytest.approx(numpy.rad2deg(START_POSE[1]))
    assert 0.0 <= values["gripper.pos"] <= 100.0
    assert units.radians_from(values) == pytest.approx(START_POSE, abs=1e-12)


def test_the_zeros_are_added_when_reading_and_taken_off_when_sending() -> None:
    zeros = numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -88.0, 1.0])
    units = UnitsOfTheFollower(build_the_model_of_the_reach_environment(), zeros)
    values = units.values_from(START_POSE)
    assert values["wrist_roll.pos"] == pytest.approx(numpy.rad2deg(START_POSE[4]) + 88.0)
    assert units.radians_from(values) == pytest.approx(START_POSE, abs=1e-12)


def places_reached(*, runner_knows_the_zeros: bool) -> tuple[numpy.ndarray, numpy.ndarray]:
    """영점이 다른 팔에서 목표 하나로 간 뒤, 팔을 부리는 코드가 아는 손끝의 자리와 실제 손끝의 자리."""
    units = UnitsOfTheFollower(
        build_the_model_of_the_reach_environment(), numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -88.0, 1.0])
    )
    follower = FollowerInTheSimulation(MOTORS_OF_THE_RECORDS, units)
    known_units = None
    if runner_knows_the_zeros:
        known_units = units
    runner = RunnerOfTheReachPolicy(
        PolicyThatGoesStraight(),
        follower,
        GuardOfTheArm(LimitsOfTheGuard(), shape_of_the_records()),
        ClockOfTheSimulation(),
        units=known_units,
    )
    steps = reach_one_target(runner, numpy.array([0.28, 0.0, 0.15]))
    return steps[-1].position_of_the_gripper, follower.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()


def test_the_hand_is_where_the_runner_thinks_when_it_knows_the_zeros() -> None:
    thought, real = places_reached(runner_knows_the_zeros=True)
    assert numpy.linalg.norm(thought - real) < 0.005


def test_the_hand_is_centimeters_away_when_the_zeros_are_not_known() -> None:
    thought, real = places_reached(runner_knows_the_zeros=False)
    assert numpy.linalg.norm(thought - real) > 0.01


def largest_difference_from_the_training(*, gaps_are_kept: bool) -> float:
    """같은 정책으로 팔을 부리는 코드와 학습하는 환경을 3초 돌리고, 관절 각도의 가장 큰 차이(rad)를 돌려준다."""
    task = dataclasses.replace(DEFAULT_TASK, joints_are_measured_as_on_the_real_arm=True, gaps_are_kept=gaps_are_kept)
    environment = new_reach_environment(task, MotorsOfTheTraining(MOTORS_OF_THE_RECORDS))
    limits = LimitsOfTheGuard()
    if not gaps_are_kept:
        limits = dataclasses.replace(limits, smallest_gap=-numpy.inf)
    follower = FollowerInTheSimulation(MOTORS_OF_THE_RECORDS)
    policy = PolicyThatGoesStraight()
    guard = GuardOfTheArm(limits, shape_of_the_records())
    runner = RunnerOfTheReachPolicy(policy, follower, guard, ClockOfTheSimulation())
    runner.guard.targets = START_POSE
    targets = targets_of_the_evaluation(1)[0]
    observation, _ = environment.reset(options={KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
    for _ in range(STEPS_OF_THE_TEST):
        assert not runner.one_step_toward(targets[0], 1.0).judgment.is_stopped
        observation, *_ = environment.step(policy.action_without_noise(observation))
    angles_of_the_follower = follower.data.qpos[follower.addresses_of_the_angles]
    angles_of_the_environment = environment.data.qpos[environment.addresses_of_all_joint_positions]
    return float(numpy.max(numpy.abs(angles_of_the_follower - angles_of_the_environment)))


def test_the_arm_moves_as_in_the_environment_of_the_training() -> None:
    assert largest_difference_from_the_training(gaps_are_kept=False) < SMALLEST_DIFFERENCE


def test_the_guard_does_the_same_in_the_training_and_on_the_arm() -> None:
    assert largest_difference_from_the_training(gaps_are_kept=True) < SMALLEST_DIFFERENCE


def test_keeping_the_gaps_needs_the_keeper() -> None:
    task = dataclasses.replace(DEFAULT_TASK, gaps_are_kept=True)
    with pytest.raises(ValueError, match="gaps_are_kept"):
        So101ReachEnvironment(build_the_model_of_the_reach_environment(), settings=task)


def test_a_blocked_joint_stops_the_run() -> None:
    runner = runner_with(Fault(BLOCKED, 1, 5, 1000))
    steps = reach_one_target(runner, numpy.array([0.30, 0.0, 0.15]))
    assert steps[-1].judgment.reason == ARM_DOES_NOT_FOLLOW
    assert len(steps) < 40


def test_a_reading_that_jumps_once_does_not_stop_the_run() -> None:
    runner = runner_with(Fault(JUMP, 2, 10, 2))
    steps = [runner.one_step_toward(numpy.array([0.25, 0.0, 0.12]), 1.0) for _ in range(40)]
    reasons = [step.judgment.reason for step in steps]
    assert reasons.count(ANGLES_THAT_CANNOT_BE) == 2
    assert not steps[-1].judgment.is_stopped


def test_no_answer_from_the_motors_stops_the_run() -> None:
    runner = runner_with(Fault(NO_ANSWER, 0, 10, 1000))
    steps = reach_one_target(runner, numpy.array([0.25, 0.0, 0.12]))
    assert steps[-1].judgment.reason == ANGLES_THAT_CANNOT_BE
    assert len(steps) < 20


def test_a_run_does_not_start_without_a_reading() -> None:
    with pytest.raises(ConnectionError, match="시작하지 않습니다"):
        runner_with(Fault(NO_ANSWER, 0, -1, 1000))


def test_the_person_stops_the_run() -> None:
    runner = runner_with(Fault(JUMP, 0, 1000, 1), person_stops_at_step=12)
    steps = reach_one_target(runner, numpy.array([0.25, 0.0, 0.12]))
    assert steps[-1].judgment.reason == ASKED_BY_THE_PERSON
    assert len(steps) == 14


def test_the_arm_does_not_sink_after_a_stop() -> None:
    """멈춘 뒤 3초 동안 손끝이 1cm 넘게 내려가지 않는다. 읽은 각도를 그대로 목표로 주면 무게 때문에 더 내려간다."""
    runner = runner_with(Fault(JUMP, 0, 1000, 1), person_stops_at_step=60)
    target = numpy.array([0.28, 0.0, 0.15])
    steps = [runner.one_step_toward(target, 1.0) for _ in range(150)]
    first_stop = next(number for number, step in enumerate(steps) if step.judgment.is_stopped)
    height_at_the_stop = steps[first_stop].position_of_the_gripper[2]
    height_at_the_end = steps[-1].position_of_the_gripper[2]
    assert height_at_the_stop - height_at_the_end < 0.01


def test_the_arm_goes_to_a_pose_without_the_policy() -> None:
    runner = runner_with(Fault(JUMP, 0, 1000, 1))
    pose_in_the_air = numpy.array([0.3, -0.6, 0.6, 0.3, 0.0, -0.148])
    runner.go_to(pose_in_the_air, 4.0)
    assert runner.guard.targets == pytest.approx(pose_in_the_air, abs=1e-6)
