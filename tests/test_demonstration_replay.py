"""시범의 재생: 기록에서 쥔 순간과 놓은 순간을 찾는지, 장면을 추정하는지, 환경의 규칙대로 재생하는지."""

from pathlib import Path

import numpy
import pytest
from demonstration_replay import (
    BlockPose,
    DemonstrationReplayer,
    HandPose,
    SceneFromImages,
    SceneFromJointRecords,
    compute_actions_toward,
    find_key_steps,
    find_longest_true_run,
    load_real_arm_demonstrations,
)
from joint_records_of_the_follower import INDEX_OF_THE_JAW, LIMITS_OF_THE_REAL_JAW
from motors_of_the_so101 import load_the_motors
from so101_pick_environments import DEFAULT_TASK_TABLE
from so101_pick_environments import INDEX_OF_THE_JAW as JAW_OF_THE_ENVIRONMENT
from so101_table_scene import FILE_OF_THE_SO101_MODEL

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(
    shoulder_lift_offset_deg=2.0,
    elbow_offset_deg=3.7,
    jaw_friction=2.0,
    block_ahead_of_hand_m=0.005,
    box_offset_from_releases_m=(0.02, 0.02),
)
# 사진에서 측정한 값의 일부. 손목 회전 관절(다섯째)의 영점이 90도 가까이 다르다.
SCENE_FROM_IMAGES = SceneFromImages(
    joint_zero_offsets_rad=tuple(numpy.deg2rad([0.0, 5.7, -3.5, 3.6, -87.5, 1.4]).tolist()),
    jaw_friction=2.0,
    box_center_m=(0.304, 0.184),
    block_poses_in_images={
        10: BlockPose(0.2620, 0.0533, 0.05),
        12: BlockPose(0.2752, -0.0459, 0.01),
        13: BlockPose(0.3306, -0.1055, -0.02),
        15: BlockPose(0.2607, 0.0518, 0.11),
        17: BlockPose(0.2788, -0.0561, -0.02),
    },
)
UNCORRECTED_SCENE = SceneFromJointRecords(0.0, 0.0, 1.0, 0.0, (0.0, 0.0))
REPLAYED_EPISODES = (10, 12, 13, 15, 17, 20)

requires_robot_model = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")


@pytest.fixture(scope="module")
def replayer() -> DemonstrationReplayer:
    records = []
    for record in load_real_arm_demonstrations():
        if record.number_of_the_episode in REPLAYED_EPISODES:
            records.append(record)
    return DemonstrationReplayer(records, load_the_motors(REAL_ARM_MOTORS_PATH))


def test_longest_run_prefers_first_of_equal_runs() -> None:
    is_true = numpy.array([True, False, True, True, False, True, True, False])
    assert find_longest_true_run(is_true) == (2, 4)


def test_run_may_last_until_end() -> None:
    assert find_longest_true_run(numpy.array([False, True, True, True])) == (1, 4)
    assert find_longest_true_run(numpy.array([False, False])) == (0, 0)


def test_real_jaw_range_is_wider_than_robot_file() -> None:
    closed_angle_rad, opened_angle_rad = LIMITS_OF_THE_REAL_JAW
    assert numpy.rad2deg(opened_angle_rad - closed_angle_rad) == pytest.approx(128.8, abs=0.1)
    jaw_commands_rad = numpy.concatenate(
        [record.commands[:, INDEX_OF_THE_JAW] for record in load_real_arm_demonstrations()]
    )
    assert jaw_commands_rad.min() == pytest.approx(closed_angle_rad, abs=0.01)
    assert jaw_commands_rad.max() < opened_angle_rad


def test_every_demonstration_moves_then_grasps_then_releases() -> None:
    records = load_real_arm_demonstrations()
    assert len(records) == 49
    for record in records:
        key_steps = find_key_steps(record)
        assert (
            0 <= key_steps.first_movement_step < key_steps.grasp_step < key_steps.release_step <= len(record.commands)
        )
        # 블록을 쥐고 옮기는 데 적어도 1초는 걸린다.
        assert key_steps.release_step - key_steps.grasp_step > 30


def test_action_never_exceeds_one_step_limit() -> None:
    current_targets = numpy.zeros((1, 6))
    desired_targets = numpy.array([[0.025, -0.5, 0.05, 0.0, 9.0, 0.075]])
    assert compute_actions_toward(desired_targets, current_targets)[0] == pytest.approx([0.5, -1.0, 1.0, 0.0, 1.0, 0.5])


@requires_robot_model
def test_grasp_height_is_too_high_without_joint_offsets(
    replayer: DemonstrationReplayer,
) -> None:
    uncorrected_heights_m = replayer.compute_grasp_heights_m(UNCORRECTED_SCENE)
    corrected_heights_m = replayer.compute_grasp_heights_m(SCENE)
    assert uncorrected_heights_m.mean() > 0.035
    assert corrected_heights_m.mean() < 0.030


@requires_robot_model
def test_replays_succeed_only_in_corrected_scene(replayer: DemonstrationReplayer) -> None:
    uncorrected_result = replayer.replay(UNCORRECTED_SCENE)
    corrected_result = replayer.replay(SCENE)
    assert uncorrected_result.has_succeeded().sum() == 0
    assert corrected_result.has_succeeded().sum() >= len(REPLAYED_EPISODES) - 1


def test_block_missing_from_images_uses_median_hand_offset() -> None:
    hand_turned_left = numpy.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    hand_poses = [
        HandPose(1, numpy.array([0.30, 0.00, 0.02]), numpy.eye(3)[:, [0, 2, 1]]),
        HandPose(2, numpy.array([0.20, 0.10, 0.02]), hand_turned_left),
    ]
    scene = SceneFromImages((0.0,) * 6, 1.0, (0.3, 0.2), {1: BlockPose(0.31, 0.02, 0.1)})
    first_pose, second_pose = scene.get_block_poses(hand_poses)
    assert first_pose == BlockPose(0.31, 0.02, 0.1)
    # 정면을 향한 손에서 블록은 집게 턱이 뻗은 방향으로 1cm, 집게가 벌어지는 방향으로 2cm 떨어져 있었다.
    # 왼쪽을 향한 손에서는 같은 위치가 왼쪽으로 1cm, 정면으로 2cm다.
    assert (second_pose.forward_m, second_pose.left_m) == pytest.approx((0.22, 0.11))


@requires_robot_model
def test_replays_succeed_in_scene_from_images(replayer: DemonstrationReplayer) -> None:
    replay_result = replayer.replay(SCENE_FROM_IMAGES)
    assert replay_result.has_succeeded().sum() >= len(REPLAYED_EPISODES) - 1


@requires_robot_model
def test_replay_table_uses_gripper_torque_and_jaw_friction(
    replayer: DemonstrationReplayer,
) -> None:
    task_table = replayer.make_task_table(SCENE)
    environment = replayer.environment
    environment.set_task_table(task_table)
    assert environment.model.actuator_forcerange[JAW_OF_THE_ENVIRONMENT] == pytest.approx((-1.47, 1.47))
    is_jaw_geometry = environment.model.geom_bodyid == environment.model.body("moving_jaw_so101_v1").id
    assert environment.model.geom_friction[is_jaw_geometry, 0] == pytest.approx(2.0)
    assert numpy.rad2deg(environment.model.joint("elbow_flex").range[1]) == pytest.approx(93.1 + 3.7, abs=0.05)
    assert task_table.box_center_m != DEFAULT_TASK_TABLE.box_center_m
    assert environment.model.body("box").pos[:2] == pytest.approx(task_table.box_center_m)
