"""시범을 따라가는 환경: 기준 동작 만들기, 초기 상태, 보상, 에피소드가 끝나는 조건."""

from pathlib import Path

import numpy
import pytest
from demonstration_replay import SceneFromJointRecords, compute_actions_toward
from demonstration_selection import TrainingDemonstration, collect_successful_demonstrations, shift_block_poses
from demonstration_tracking_environment import (
    TRACKING_OBSERVATION_SIZE,
    DemonstrationTrackingEnvironment,
    ReferenceCursor,
    ReferenceMotions,
    TrackingPolicyOnNearestReference,
    build_reference_motions,
    compute_path_fractions,
    pad_with_last_value,
)
from motors_of_the_so101 import MotorsOfTheTraining, load_the_motors
from normalized_policy import make_policy
from real_table_environment import BlockPose, RealTable, build_real_table
from so101_table_scene import FILE_OF_THE_SO101_MODEL

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))

requires_robot_model = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")


@pytest.fixture(scope="module")
def demonstrations() -> list[TrainingDemonstration]:
    return collect_successful_demonstrations(SCENE, load_the_motors(REAL_ARM_MOTORS_PATH))


@pytest.fixture(scope="module")
def references(demonstrations: list[TrainingDemonstration]) -> ReferenceMotions:
    return build_reference_motions(demonstrations)


@pytest.fixture(scope="module")
def real_table() -> RealTable:
    return build_real_table(SCENE, load_the_motors(REAL_ARM_MOTORS_PATH))


def test_short_demonstration_is_padded_with_last_step() -> None:
    assert pad_with_last_value(4, numpy.array([[1.0], [2.0]])).tolist() == [[1.0], [2.0], [2.0], [2.0]]


def test_path_fraction_goes_from_zero_to_one() -> None:
    block_positions = numpy.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.1, 0.0]]])
    assert compute_path_fractions(block_positions)[0] == pytest.approx([0.0, 0.0, 0.75, 1.0])


def test_block_pose_shifts_along_hand_heading() -> None:
    block_pose = BlockPose(0.3, 0.0, float(numpy.pi / 2))
    (shifted_ahead,) = shift_block_poses([block_pose], ahead_m=0.01, aside_m=0.0)
    (shifted_aside,) = shift_block_poses([block_pose], ahead_m=0.0, aside_m=0.01)
    assert (shifted_ahead.forward_m, shifted_ahead.left_m) == pytest.approx((0.3, 0.01))
    assert (shifted_aside.forward_m, shifted_aside.left_m) == pytest.approx((0.29, 0.0))


def test_block_offset_fades_on_path_to_box() -> None:
    block_positions = numpy.array([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]])
    references = ReferenceMotions(
        states=numpy.zeros((1, 3, 1)),
        joint_targets=numpy.zeros((1, 3, 6)),
        joint_positions=numpy.zeros((1, 3, 6)),
        hand_positions=block_positions,
        block_positions=block_positions,
        path_fractions=compute_path_fractions(block_positions),
        length_steps=numpy.array([3]),
    )
    cursor = ReferenceCursor(references, 1)
    cursor.block_offsets_m[0] = (0.0, 0.02, 0.0)
    assert cursor.compute_desired_block_positions(0)[0] == pytest.approx([0.0, 0.02, 0.0])
    assert cursor.compute_desired_block_positions(1)[0] == pytest.approx([0.1, 0.01, 0.0])
    assert cursor.compute_desired_block_positions(9)[0] == pytest.approx([0.2, 0.0, 0.0])


@requires_robot_model
def test_most_demonstrations_replay_successfully(demonstrations: list[TrainingDemonstration]) -> None:
    assert len(demonstrations) >= 40
    for demonstration in demonstrations:
        assert len(demonstration.states) == len(demonstration.observations) == len(demonstration.desired_targets)


@requires_robot_model
def test_recorded_commands_earn_nearly_full_reward(
    demonstrations: list[TrainingDemonstration], references: ReferenceMotions, real_table: RealTable
) -> None:
    motors = MotorsOfTheTraining(load_the_motors(REAL_ARM_MOTORS_PATH))
    environment = DemonstrationTrackingEnvironment(2, 1, real_table, references, motors)
    all_ids = numpy.array([0, 1])
    environment.reset_to_reference_states(all_ids, all_ids, numpy.array([0, 0]))
    pick_environment = environment.pick_environment
    pick_environment.seen = pick_environment.sensors_without_moving()
    rewards = []
    for step in range(200):
        desired = numpy.stack([demonstrations[index].desired_targets[step] for index in all_ids])
        result = environment.step(compute_actions_toward(desired, pick_environment.targets_of_the_joints))
        rewards.append(result.rewards)
        assert not result.is_terminated.any()
        assert result.joint_errors_rad.max() < 1e-6
    assert numpy.mean(rewards) > 0.97


@requires_robot_model
def test_losing_reference_terminates_episode(references: ReferenceMotions, real_table: RealTable) -> None:
    motors = MotorsOfTheTraining(load_the_motors(REAL_ARM_MOTORS_PATH))
    environment = DemonstrationTrackingEnvironment(4, 1, real_table, references, motors)
    all_ids = numpy.arange(4)
    environment.reset_to_reference_states(all_ids, all_ids, numpy.zeros(4, dtype=numpy.int64))
    pick_environment = environment.pick_environment
    pick_environment.seen = pick_environment.sensors_without_moving()
    was_terminated = numpy.zeros(4, dtype=bool)
    for _ in range(250):
        was_terminated |= environment.step(numpy.zeros((4, 6))).is_terminated
    assert was_terminated.all()
    assert environment.observations().shape == (4, TRACKING_OBSERVATION_SIZE)


@requires_robot_model
def test_rotating_block_keeps_unit_quaternion(references: ReferenceMotions, real_table: RealTable) -> None:
    motors = MotorsOfTheTraining(load_the_motors(REAL_ARM_MOTORS_PATH))
    environment = DemonstrationTrackingEnvironment(1, 1, real_table, references, motors)
    single_id = numpy.array([0])
    environment.reset_to_reference_states(single_id, single_id, single_id)
    pick_environment = environment.pick_environment
    block_column = pick_environment.first_column_of_the_block
    before = 2.0 * numpy.arctan2(
        pick_environment.states[0, block_column + 6], pick_environment.states[0, block_column + 3]
    )
    environment.move_blocks(single_id, numpy.array([[0.01, -0.02]]), numpy.array([0.3]))
    after = 2.0 * numpy.arctan2(
        pick_environment.states[0, block_column + 6], pick_environment.states[0, block_column + 3]
    )
    assert after - before == pytest.approx(0.3, abs=1e-6)
    assert numpy.linalg.norm(pick_environment.states[0, block_column + 3 : block_column + 7]) == pytest.approx(1.0)
    assert environment.reference_cursor.block_offsets_m[0] == pytest.approx([0.01, -0.02, 0.0])


@requires_robot_model
def test_tracking_policy_uses_nearest_reference(references: ReferenceMotions) -> None:
    policy = make_policy(TRACKING_OBSERVATION_SIZE, 0.0)
    block_position = references.block_positions[7, 0, :2] + (0.003, -0.002)
    tracking_policy = TrackingPolicyOnNearestReference(policy, references, block_position[None, :])
    assert tracking_policy.reference_cursor.reference_indices.tolist() == [7]
    assert tracking_policy.reference_cursor.block_offsets_m[0] == pytest.approx([0.003, -0.002, 0.0])
    actions = tracking_policy.select_actions(numpy.zeros((1, 38)), numpy.zeros((1, 6)))
    assert actions.shape == (1, 6)
    assert tracking_policy.reference_cursor.step_indices.tolist() == [1]
