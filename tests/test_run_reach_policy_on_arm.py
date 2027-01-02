"""정책을 팔에서 실행하는 코드의 테스트: 단위 바꾸기, 학습 환경과 같은 움직임, 고장이 났을 때."""

import dataclasses

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("onnxruntime")

from arm_faults import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    BLOCKED,
    JUMP,
    NO_ANSWER,
    Fault,
    FaultyFollower,
)
from arm_guard import ArmGuard  # noqa: E402  위와 같은 이유다.
from arm_shape import MAX_CHECKED_GAP_M, ArmShape  # noqa: E402  위와 같은 이유다.
from follower_of_the_so101 import SimulatedFollower, UnitsOfTheFollower  # noqa: E402  위와 같은 이유다.
from guard_limits import (  # noqa: E402  위와 같은 이유다.
    STOP_ABNORMAL_POSITIONS,
    STOP_NOT_FOLLOWING,
    STOP_REQUESTED_BY_PERSON,
    GuardLimits,
)
from motors_of_the_so101 import TrainingMotors, repeat_for_six_motors  # noqa: E402  위와 같은 이유다.
from run_reach_policy_on_arm import (  # noqa: E402  위와 같은 이유다.
    ReachPolicyRunner,
    SimulationClock,
    move_to_target,
)
from so101_reach_environment import (  # noqa: E402  위와 같은 이유다.
    DEFAULT_TASK,
    TARGETS_OPTION_KEY,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import make_reach_environment, targets_of_the_evaluation  # noqa: E402  위와 같은 이유다.
from so101_table_environment import START_POSE_OF_THE_ARM_IN_RADIANS  # noqa: E402  위와 같은 이유다.
from so101_table_scene import (  # noqa: E402  위와 같은 이유다.
    NAME_OF_THE_GRIPPER_SITE,
    NAMES_OF_THE_ARM_JOINTS,
    SO101_MODEL_FILE,
)

pytestmark = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")

RECORD_MOTORS = repeat_for_six_motors(15.9, 0.53, 0.83, 0.2, 0.025, 4)
START_POSE = numpy.array(START_POSE_OF_THE_ARM_IN_RADIANS)
TEST_STEPS = 90
MIN_DIFFERENCE = 1e-9


class StraightLinePolicy:
    """테스트에 쓰는 간단한 정책: 손끝에서 목표까지의 벡터를 보고 어깨와 팔꿈치를 조금씩 움직인다. 학습한 정책이
    아니다."""

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        vector_to_target = observation[-3:]
        sideways = 4.0 * vector_to_target[1]
        forward = 4.0 * vector_to_target[0]
        downward = -4.0 * vector_to_target[2]
        action = numpy.array([-sideways, forward + downward, downward - forward, 0.1, 0.0], dtype=numpy.float32)
        return numpy.clip(action, -1.0, 1.0)


def make_arm_shape() -> ArmShape:
    return ArmShape(MAX_CHECKED_GAP_M, RECORD_MOTORS.stiffness)


def make_runner(fault: Fault, *, person_stop_step: int | None = None) -> ReachPolicyRunner:
    clock = SimulationClock()
    follower = FaultyFollower(SimulatedFollower(RECORD_MOTORS), clock, fault)

    def is_stop_requested() -> bool:
        return person_stop_step is not None and follower.step >= person_stop_step

    guard = ArmGuard(GuardLimits(), make_arm_shape())
    return ReachPolicyRunner(StraightLinePolicy(), follower, guard, clock, is_stop_requested)


def test_units_convert_back_and_forth() -> None:
    units = UnitsOfTheFollower(build_the_model_of_the_reach_environment())
    values = units.convert_to_follower_values(START_POSE)
    assert list(values) == [f"{name}.pos" for name in NAMES_OF_THE_ARM_JOINTS]
    assert values["shoulder_lift.pos"] == pytest.approx(numpy.rad2deg(START_POSE[1]))
    assert 0.0 <= values["gripper.pos"] <= 100.0
    assert units.convert_to_radians(values) == pytest.approx(START_POSE, abs=1e-12)


def test_zeros_are_added_when_reading_and_subtracted_when_sending() -> None:
    zeros = numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -88.0, 1.0])
    units = UnitsOfTheFollower(build_the_model_of_the_reach_environment(), zeros)
    values = units.convert_to_follower_values(START_POSE)
    assert values["wrist_roll.pos"] == pytest.approx(numpy.rad2deg(START_POSE[4]) + 88.0)
    assert units.convert_to_radians(values) == pytest.approx(START_POSE, abs=1e-12)


def run_and_get_positions(*, runner_knows_zeros: bool) -> tuple[numpy.ndarray, numpy.ndarray]:
    """영점이 다른 팔에서 목표 하나로 간 뒤, 팔을 움직이는 코드가 계산한 손끝의 위치와 실제 손끝의 위치."""
    units = UnitsOfTheFollower(
        build_the_model_of_the_reach_environment(), numpy.deg2rad([0.0, 6.0, -3.5, 4.0, -88.0, 1.0])
    )
    follower = SimulatedFollower(RECORD_MOTORS, units)
    known_units = None
    if runner_knows_zeros:
        known_units = units
    runner = ReachPolicyRunner(
        StraightLinePolicy(),
        follower,
        ArmGuard(GuardLimits(), make_arm_shape()),
        SimulationClock(),
        units=known_units,
    )
    steps = move_to_target(runner, numpy.array([0.28, 0.0, 0.15]))
    return steps[-1].gripper_position, follower.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()


def test_hand_is_at_calculated_position_with_zeros() -> None:
    thought, real = run_and_get_positions(runner_knows_zeros=True)
    assert numpy.linalg.norm(thought - real) < 0.005


def test_hand_is_centimeters_away_without_zeros() -> None:
    thought, real = run_and_get_positions(runner_knows_zeros=False)
    assert numpy.linalg.norm(thought - real) > 0.01


def measure_max_difference_from_training(*, is_gap_keeping_enabled: bool) -> float:
    """같은 정책으로 팔을 움직이는 코드와 학습 환경을 3초 동안 실행하고, 관절 각도의 가장 큰 차이(rad)를 돌려준다."""
    task = dataclasses.replace(
        DEFAULT_TASK, is_joint_measurement_realistic=True, is_gap_keeping_enabled=is_gap_keeping_enabled
    )
    environment = make_reach_environment(task, TrainingMotors(RECORD_MOTORS))
    limits = GuardLimits()
    if not is_gap_keeping_enabled:
        limits = dataclasses.replace(limits, min_gap_m=-numpy.inf)
    follower = SimulatedFollower(RECORD_MOTORS)
    policy = StraightLinePolicy()
    guard = ArmGuard(limits, make_arm_shape())
    runner = ReachPolicyRunner(policy, follower, guard, SimulationClock())
    runner.guard.targets = START_POSE
    targets = targets_of_the_evaluation(1)[0]
    observation, _ = environment.reset(options={TARGETS_OPTION_KEY: targets})
    for _ in range(TEST_STEPS):
        assert not runner.step_toward(targets[0], 1.0).judgment.is_stopped
        observation, *_ = environment.step(policy.action_without_noise(observation))
    follower_positions = follower.data.qpos[follower.addresses_of_the_angles]
    environment_angles = environment.data.qpos[environment.all_joint_position_addresses]
    return float(numpy.max(numpy.abs(follower_positions - environment_angles)))


def test_arm_moves_as_in_training_environment() -> None:
    assert measure_max_difference_from_training(is_gap_keeping_enabled=False) < MIN_DIFFERENCE


def test_guard_behaves_the_same_in_training_and_on_arm() -> None:
    assert measure_max_difference_from_training(is_gap_keeping_enabled=True) < MIN_DIFFERENCE


def test_gap_keeping_requires_gap_keeper() -> None:
    task = dataclasses.replace(DEFAULT_TASK, is_gap_keeping_enabled=True)
    with pytest.raises(ValueError, match="is_gap_keeping_enabled"):
        So101ReachEnvironment(build_the_model_of_the_reach_environment(), settings=task)


def test_blocked_joint_stops_the_run() -> None:
    runner = make_runner(Fault(BLOCKED, 1, 5, 1000))
    steps = move_to_target(runner, numpy.array([0.30, 0.0, 0.15]))
    assert steps[-1].judgment.reason == STOP_NOT_FOLLOWING
    assert len(steps) < 40


def test_single_jumping_reading_does_not_stop_the_run() -> None:
    runner = make_runner(Fault(JUMP, 2, 10, 2))
    steps = [runner.step_toward(numpy.array([0.25, 0.0, 0.12]), 1.0) for _ in range(40)]
    reasons = [step.judgment.reason for step in steps]
    assert reasons.count(STOP_ABNORMAL_POSITIONS) == 2
    assert not steps[-1].judgment.is_stopped


def test_silent_motors_stop_the_run() -> None:
    runner = make_runner(Fault(NO_ANSWER, 0, 10, 1000))
    steps = move_to_target(runner, numpy.array([0.25, 0.0, 0.12]))
    assert steps[-1].judgment.reason == STOP_ABNORMAL_POSITIONS
    assert len(steps) < 20


def test_run_does_not_start_without_reading() -> None:
    with pytest.raises(ConnectionError, match="시작하지 않습니다"):
        make_runner(Fault(NO_ANSWER, 0, -1, 1000))


def test_person_stops_the_run() -> None:
    runner = make_runner(Fault(JUMP, 0, 1000, 1), person_stop_step=12)
    steps = move_to_target(runner, numpy.array([0.25, 0.0, 0.12]))
    assert steps[-1].judgment.reason == STOP_REQUESTED_BY_PERSON
    assert len(steps) == 14


def test_arm_does_not_sink_after_stop() -> None:
    """멈춘 뒤 3초 동안 손끝이 1cm 넘게 내려가지 않는다. 읽은 각도를 그대로 목표로 주면 무게 때문에 더 내려간다."""
    runner = make_runner(Fault(JUMP, 0, 1000, 1), person_stop_step=60)
    target = numpy.array([0.28, 0.0, 0.15])
    steps = [runner.step_toward(target, 1.0) for _ in range(150)]
    first_stop = next(index for index, step in enumerate(steps) if step.judgment.is_stopped)
    stop_height = steps[first_stop].gripper_position[2]
    final_height = steps[-1].gripper_position[2]
    assert stop_height - final_height < 0.01


def test_arm_moves_to_pose_without_policy() -> None:
    runner = make_runner(Fault(JUMP, 0, 1000, 1))
    free_space_pose = numpy.array([0.3, -0.6, 0.6, 0.3, 0.0, -0.148])
    runner.move_to(free_space_pose, 4.0)
    assert runner.guard.targets == pytest.approx(free_space_pose, abs=1e-6)
