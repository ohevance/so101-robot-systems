"""실제 책상에 맞춘 환경: 블록의 시작 위치와 팔의 시작 자세, 평가 에피소드, 성공 판정."""

from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from demonstration_replay import SceneFromJointRecords
from motors_of_the_so101 import MotorsOfTheTraining, load_the_motors
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    AREA_NEAR_DEMONSTRATIONS,
    MAX_TRAINING_OFFSET_M,
    PROGRESS_GRASPED,
    PROGRESS_IN_BOX,
    PROGRESS_LIFTED,
    PROGRESS_NEVER_GRASPED,
    EvaluatedPolicy,
    EvaluationEpisodeResult,
    RealTable,
    RealTablePickEnvironment,
    TableEvaluation,
    build_real_table,
    compute_success_rate_per_position,
    describe_progress,
    find_position_number,
    make_evaluation_episodes,
    meets_criteria,
)
from so101_table_scene import FILE_OF_THE_SO101_MODEL
from starting_states_of_the_pick_task import collect_scripted_motion_states, compute_smallest_equivalent_cube_yaw

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")


class IdlePolicy(EvaluatedPolicy):
    """움직이지 않는 정책."""

    def reset(self, is_resetting: numpy.ndarray) -> None:
        self.reset_count = int(is_resetting.sum())

    def select_actions(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        assert len(observations) == len(current_targets)
        return numpy.zeros_like(current_targets)


@pytest.fixture(scope="module")
def real_table() -> RealTable:
    return build_real_table(SCENE, load_the_motors(REAL_ARM_MOTORS_PATH))


def make_result(position_number: int, *, is_success: bool) -> EvaluationEpisodeResult:
    return EvaluationEpisodeResult(position_number, 0.3, 0.0, 0.0, is_success, 10.0, PROGRESS_NEVER_GRASPED)


def test_demonstrations_cycle_through_five_positions() -> None:
    assert [find_position_number(episode_index) for episode_index in (10, 11, 14, 15, 55)] == [1, 2, 5, 1, 1]


def test_real_table_has_block_pose_and_start_for_every_demonstration(real_table: RealTable) -> None:
    assert len(real_table.block_poses) == 49
    assert real_table.start_joint_positions.shape == (49, 6)
    assert sorted(set(real_table.position_numbers.tolist())) == [1, 2, 3, 4, 5]


def test_cube_looks_same_after_quarter_turn() -> None:
    yaws_rad = [
        compute_smallest_equivalent_cube_yaw(float(numpy.deg2rad(yaw_deg))) for yaw_deg in (30, -45, 60, -80, 180)
    ]
    assert numpy.rad2deg(yaws_rad) == pytest.approx([30, -45, -30, 10, 0])


def test_scripted_motion_gives_mid_task_states_on_real_table(real_table: RealTable) -> None:
    motors = MotorsOfTheTraining(load_the_motors(REAL_ARM_MOTORS_PATH))
    environment = RealTablePickEnvironment(16, 3, real_table, motors)
    states, scripted_success_rate = collect_scripted_motion_states(environment)
    assert scripted_success_rate >= 0.4
    assert len(states.states) > 100
    block_column = environment.first_column_of_the_block
    forward_m, left_m = states.states[:, block_column], states.states[:, block_column + 1]
    limits = environment.limits_of_the_box
    # 블록의 위치는 스텝이 끝날 때 측정하고, 상자 안에 있는지는 그보다 조금 앞에서 판정한다.
    # 그래서 벽을 막 넘어간 블록이 한두 개 있을 수 있다.
    margin_m = 0.005
    is_deep_in_box = (forward_m > limits.lowest_x + margin_m) & (forward_m < limits.highest_x - margin_m)
    is_deep_in_box &= (left_m > limits.lowest_y + margin_m) & (left_m < limits.highest_y - margin_m)
    assert not is_deep_in_box.any()


def test_training_resets_around_and_between_demonstrations(real_table: RealTable) -> None:
    motors = MotorsOfTheTraining(load_the_motors(REAL_ARM_MOTORS_PATH))
    environment = RealTablePickEnvironment(64, 3, real_table, motors)
    block_centers = numpy.array([(block_pose.forward_m, block_pose.left_m) for block_pose in real_table.block_poses])
    block_positions = environment.seen.places_of_the_block[:, :2]
    assert numpy.all(block_positions >= block_centers.min(axis=0) - MAX_TRAINING_OFFSET_M - 0.001)
    assert numpy.all(block_positions <= block_centers.max(axis=0) + MAX_TRAINING_OFFSET_M + 0.001)
    for joint_positions in environment.states[:, environment.columns_of_the_angles]:
        assert numpy.abs(real_table.start_joint_positions - joint_positions).max(axis=1).min() < 1e-9


def test_evaluation_episodes_are_deterministic(real_table: RealTable) -> None:
    near_episodes = make_evaluation_episodes(real_table, AREA_NEAR_DEMONSTRATIONS, 4)
    wide_episodes = make_evaluation_episodes(real_table, AREA_BETWEEN_DEMONSTRATIONS, 4)
    assert near_episodes == make_evaluation_episodes(real_table, AREA_NEAR_DEMONSTRATIONS, 4)
    assert wide_episodes == make_evaluation_episodes(real_table, AREA_BETWEEN_DEMONSTRATIONS, 4)
    assert [episode.position_number for episode in near_episodes] == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4
    assert len(wide_episodes) == 20
    with pytest.raises(ValueError, match="알 수 없는 평가 구역"):
        make_evaluation_episodes(real_table, "elsewhere", 4)


def test_only_wide_episodes_go_far_from_demonstrations(real_table: RealTable) -> None:
    block_centers = numpy.array(
        [(block_center.forward_m, block_center.left_m) for block_center in real_table.block_poses]
    )
    max_distance_m = {}
    for area in (AREA_NEAR_DEMONSTRATIONS, AREA_BETWEEN_DEMONSTRATIONS):
        distances = []
        for episode in make_evaluation_episodes(real_table, area, 60):
            block_center = (episode.block_pose.forward_m, episode.block_pose.left_m)
            distances.append(numpy.abs(block_centers - block_center).max(axis=1).min())
        max_distance_m[area] = max(distances)
    assert max_distance_m[AREA_NEAR_DEMONSTRATIONS] <= 0.0101
    assert max_distance_m[AREA_BETWEEN_DEMONSTRATIONS] > 0.015


def test_idle_policy_never_grasps(real_table: RealTable) -> None:
    episodes = make_evaluation_episodes(real_table, AREA_NEAR_DEMONSTRATIONS, 1)
    evaluation = TableEvaluation(real_table, episodes, load_the_motors(REAL_ARM_MOTORS_PATH))
    policy = IdlePolicy()
    results = evaluation.run(policy)
    assert policy.reset_count == len(episodes)
    assert [result.progress for result in results] == [PROGRESS_NEVER_GRASPED] * 5
    assert [result.duration_s for result in results] == [40.0] * 5


def test_progress_labels() -> None:
    assert describe_progress(is_success=True, was_lifted=True, was_grasped=True) == PROGRESS_IN_BOX
    assert describe_progress(is_success=False, was_lifted=True, was_grasped=True) == PROGRESS_LIFTED
    assert describe_progress(is_success=False, was_lifted=False, was_grasped=True) == PROGRESS_GRASPED
    assert describe_progress(is_success=False, was_lifted=False, was_grasped=False) == PROGRESS_NEVER_GRASPED


def test_both_criteria_must_hold() -> None:
    passing_results = [make_result(1, is_success=True)] * 9 + [make_result(2, is_success=True)] * 9
    assert meets_criteria(passing_results)
    one_position_fails = [make_result(1, is_success=True)] * 90 + [
        make_result(2, is_success=index < 6) for index in range(10)
    ]
    assert compute_success_rate_per_position(one_position_fails) == {1: 1.0, 2: 0.6}
    assert not meets_criteria(one_position_fails)
    assert not meets_criteria([replace(result, is_success=False) for result in passing_results])
