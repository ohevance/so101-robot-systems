"""학습에 쓸 수 있는 시범을 고른다: 시뮬레이션의 책상에서 재생했을 때 블록이 상자에 들어간 시범만 쓴다.

처음 위치에서 재생이 실패한 시범은, 블록을 5mm 또는 1cm 옮긴 위치에서 다시 재생해 본다.
시뮬레이션에 놓은 블록의 위치는 관절의 기록에서 추정하거나 사진에서 측정한 값이라,
실제 위치와 조금 다를 수 있기 때문이다. 어느 위치에서도 실패한 시범은 쓰지 않는다.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from demonstration_replay import (
    BlockPose,
    DemonstrationReplayer,
    DemonstrationScene,
    ReplayResult,
    load_real_arm_demonstrations,
)
from joint_records_of_the_follower import JointRecord
from motors_of_the_so101 import MotorValues
from so101_pick_environments import StartingStates
from so101_table_judgment import InnerLimitsOfTheBox

RETRY_AHEAD_OFFSETS_M = (0.0, -0.005, 0.005, -0.010, 0.010)
RETRY_ASIDE_OFFSETS_M = (0.0, -0.005, 0.005)

# 시범의 수를 늘릴 때 블록을 옮기고 회전시키는 최대 폭. 평가의 near와 같다(real_table_environment.py).
MAX_AUGMENTATION_OFFSET_M = 0.01
MAX_AUGMENTATION_YAW_RAD = float(numpy.deg2rad(15.0))

# 관측(값 38개, so101_pick_environments.py)에서 블록의 위치가 들어 있는 열.
BLOCK_POSITION_COLUMNS = slice(21, 24)


@dataclass(frozen=True)
class TrainingDemonstration:
    """재생이 성공한 시범 하나. 배열의 첫 축은 스텝이다."""

    episode_index: int
    block_pose: BlockPose
    states: numpy.ndarray
    applied_targets: numpy.ndarray
    observations: numpy.ndarray
    # 사람이 준 관절 목표. 모방 정책이 학습할 정답이다.
    desired_targets: numpy.ndarray


def shift_block_poses(block_poses: list[BlockPose], ahead_m: float, aside_m: float) -> list[BlockPose]:
    """블록마다, 손이 향한 방향으로 ahead_m, 그 왼쪽으로 aside_m만큼 옮긴 위치와 방향."""
    shifted_poses = []
    for block_pose in block_poses:
        forward_m = (
            block_pose.forward_m + ahead_m * numpy.cos(block_pose.yaw_rad) - aside_m * numpy.sin(block_pose.yaw_rad)
        )
        left_m = block_pose.left_m + ahead_m * numpy.sin(block_pose.yaw_rad) + aside_m * numpy.cos(block_pose.yaw_rad)
        shifted_poses.append(replace(block_pose, forward_m=float(forward_m), left_m=float(left_m)))
    return shifted_poses


def extract_successful_demonstrations(
    replay_result: ReplayResult, records: list[JointRecord], block_poses: list[BlockPose]
) -> list[TrainingDemonstration]:
    successful = []
    for index in numpy.flatnonzero(replay_result.has_succeeded()):
        length_steps = replay_result.length_steps[index]
        successful.append(
            TrainingDemonstration(
                episode_index=records[index].number_of_the_episode,
                block_pose=block_poses[index],
                states=replay_result.states[:length_steps, index],
                applied_targets=replay_result.applied_targets[:length_steps, index],
                observations=replay_result.observations[:length_steps, index],
                desired_targets=replay_result.desired_targets[:length_steps, index],
            )
        )
    return successful


def collect_successful_demonstrations(
    scene: DemonstrationScene, motors: MotorValues, thread_count: int | None = None
) -> list[TrainingDemonstration]:
    """재생이 성공한 시범을 시범마다 하나씩 모은다.

    처음 위치에서 실패하면 블록을 조금씩 옮긴 위치에서 다시 재생해 보고, 끝까지 실패한 시범은 뺀다.
    """
    replayer = DemonstrationReplayer(load_real_arm_demonstrations(), motors, thread_count)
    original_block_poses = replayer.get_block_poses(scene)
    successful_by_episode: dict[int, TrainingDemonstration] = {}
    for ahead_m in RETRY_AHEAD_OFFSETS_M:
        for aside_m in RETRY_ASIDE_OFFSETS_M:
            if len(successful_by_episode) == len(replayer.records):
                break
            block_poses = shift_block_poses(original_block_poses, ahead_m, aside_m)
            for demonstration in extract_successful_demonstrations(
                replayer.replay(scene, block_poses), replayer.records, block_poses
            ):
                successful_by_episode.setdefault(demonstration.episode_index, demonstration)
    return [successful_by_episode[episode_index] for episode_index in sorted(successful_by_episode)]


def augment_demonstrations(
    scene: DemonstrationScene, motors: MotorValues, round_count: int, seed: int, thread_count: int | None = None
) -> list[TrainingDemonstration]:
    """시범의 수를 늘린다(데이터 증강).

    팔의 시작 자세를 다른 시범의 것으로 바꾸고, 블록을 조금 옮기고 회전시킨 뒤 재생해서, 성공한 것만 남긴다.

    시범이 49개뿐이면 정책은 시작 자세만 보고 어느 시범인지 외워 버린다.
    그러면 자세나 블록의 위치가 조금만 달라도 엉뚱한 곳으로
    움직인다. 같은 명령이 여러 자세와 위치에서 성공하는 것을 보여 주면, 정책은 무엇이 중요하지 않은지를 학습한다.
    """
    replayer = DemonstrationReplayer(load_real_arm_demonstrations(), motors, thread_count)
    random_generator = numpy.random.default_rng(seed)
    original_block_poses = replayer.get_block_poses(scene)
    start_joint_positions = replayer.get_initial_joint_positions(scene)
    augmented = []
    for _ in range(round_count):
        block_poses = []
        for block_pose in original_block_poses:
            offset_m = random_generator.uniform(-MAX_AUGMENTATION_OFFSET_M, MAX_AUGMENTATION_OFFSET_M, 2)
            yaw_rad = random_generator.uniform(-MAX_AUGMENTATION_YAW_RAD, MAX_AUGMENTATION_YAW_RAD)
            block_poses.append(
                BlockPose(
                    block_pose.forward_m + float(offset_m[0]),
                    block_pose.left_m + float(offset_m[1]),
                    block_pose.yaw_rad + float(yaw_rad),
                )
            )
        selected_joint_positions = start_joint_positions[
            random_generator.integers(0, len(start_joint_positions), len(start_joint_positions))
        ]
        replay_result = replayer.replay(scene, block_poses, selected_joint_positions)
        augmented.extend(extract_successful_demonstrations(replay_result, replayer.records, block_poses))
    return augmented


def collect_states_before_reaching_box(
    demonstrations: list[TrainingDemonstration], limits: InnerLimitsOfTheBox
) -> StartingStates:
    """시범들이 지나간 상태 가운데, 블록이 아직 상자의 네 벽 안쪽으로 들어가지 않은 상태.

    에피소드를 과제의 중간 상태에서 시작할 때 쓴다.
    """
    states = []
    targets = []
    for demonstration in demonstrations:
        forward_m, left_m, _ = demonstration.observations[:, BLOCK_POSITION_COLUMNS].T
        is_inside_along_x = (forward_m > limits.lowest_x) & (forward_m < limits.highest_x)
        is_inside_along_y = (left_m > limits.lowest_y) & (left_m < limits.highest_y)
        is_inside_box_walls = is_inside_along_x & is_inside_along_y
        end = len(is_inside_box_walls)
        if is_inside_box_walls.any():
            end = int(numpy.argmax(is_inside_box_walls))
        states.append(demonstration.states[:end])
        targets.append(demonstration.applied_targets[:end])
    return StartingStates(numpy.concatenate(states), numpy.concatenate(targets))


def save_demonstration_csv(demonstrations: list[TrainingDemonstration], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["episode_index", "forward_m", "left_m", "yaw_deg", "length_steps"])
        for demonstration in demonstrations:
            block_pose = demonstration.block_pose
            writer.writerow(
                [
                    demonstration.episode_index,
                    round(block_pose.forward_m, 4),
                    round(block_pose.left_m, 4),
                    round(float(numpy.rad2deg(block_pose.yaw_rad)), 1),
                    len(demonstration.desired_targets),
                ]
            )
