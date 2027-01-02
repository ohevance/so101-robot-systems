"""실제 책상에 맞춘 시뮬레이션: 기록에서 추정한 배치, 기록에서 찾은 모터 값, 시범을 시작할 때의 팔 자세.

estimate_scene_from_joint_records.py가 저장한 장면(json)을 읽는다. 과제와 성공 판정은 그대로이고, 다른 점은 셋이다.
- 블록을 놓는 위치: 절반은 시범에서 블록이 놓여 있던 위치 49곳의 바로 주변이고, 절반은 그 위치들 사이다.
- 팔의 시작 자세: 시범을 시작할 때의 자세 49개 가운데 하나다.
- 한 에피소드는 20초다. 사람의 시범은 움직이기 시작해서 블록을 놓을 때까지 7초에서 17초가 걸렸다(중앙값 8초).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from demonstration_replay import (
    BlockPose,
    DemonstrationReplayer,
    DemonstrationScene,
    SceneFromImages,
    SceneFromJointRecords,
    load_real_arm_demonstrations,
)
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues
from scene_in_the_pictures import SceneInThePictures
from scene_in_the_pictures import load_the_scene as load_the_scene_in_the_pictures
from so101_pick_environments import (
    DEFAULT_REWARDS,
    RewardsOfThePickTask,
    So101PickEnvironments,
    StepOfAllEnvironments,
    TaskTable,
)
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    CONTROL_STEPS_PER_SECOND,
    CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX,
)
from so101_table_judgment import InnerLimitsOfTheBox, inner_limits_of_the_box

EPISODE_DURATION_S = 20
BLOCK_POSITION_COUNT = 5
FIRST_EPISODE_AT_POSITION_ONE = 10

SCENE_FROM_IMAGES_KEY = "camera"
# 집게 턱의 마찰은 사진으로 알 수 없다.
# 기록에서 장면을 추정할 때, 재생에서 블록을 들어 올린 시범이 가장 많았던 값을 쓴다.
JAW_FRICTION = 2.0
# 6번 시범에서는 팔이 움직이는 도중에 사람이 손으로 블록을 옮겼다(387번째 스텝의 사진). 첫 사진의 위치는 쓰지 않는다.
EPISODES_WITH_BLOCK_MOVED_BY_HAND = (6,)

# 정육면체는 90도 회전시키면 같은 모양이다. 어느 쪽으로든 45도까지 회전시키면 가능한 방향이 모두 나온다.
MAX_CUBE_YAW_RAD = float(numpy.deg2rad(45.0))
# 평가하는 곳은 둘이다. near는 시범에서 블록이 놓여 있던 위치의 바로 주변이다. 폭은 다른 과제의 평가와 같다.
# wide는 학습할 때처럼 시범의 위치들 사이다. 시범에 없던 위치와 방향이 많다.
AREA_NEAR_DEMONSTRATIONS = "near"
AREA_BETWEEN_DEMONSTRATIONS = "wide"
EVALUATION_AREAS = (AREA_NEAR_DEMONSTRATIONS, AREA_BETWEEN_DEMONSTRATIONS)
MAX_OFFSET_NEAR_DEMONSTRATIONS_M = 0.01
MAX_YAW_NEAR_DEMONSTRATIONS_RAD = float(numpy.deg2rad(15.0))
# 학습할 때 시범의 위치 주변에서 블록을 옮기고 회전시키는 최대 폭. 평가할 때보다 조금 넓다.
MAX_TRAINING_OFFSET_M = 0.015
MAX_TRAINING_YAW_RAD = float(numpy.deg2rad(20.0))
TRAINING_FRACTION_NEAR_DEMONSTRATIONS = 0.5
EVALUATION_SEED = 20261230
EPISODES_PER_POSITION = 60

# 평가하기 전에 정한 합격 기준. 블록을 집어 상자에 넣는 다른 정책과 같다.
# 실제 팔의 모방학습 정책은 20번 가운데 17번(85%) 성공했다.
MIN_SUCCESS_RATE = 0.85
MIN_SUCCESS_RATE_PER_POSITION = 0.70

PROGRESS_NEVER_GRASPED = "never grasped"
PROGRESS_GRASPED = "grasped, never lifted"
PROGRESS_LIFTED = "lifted, not in the box"
PROGRESS_IN_BOX = "in the box"


@dataclass(frozen=True)
class RealTable:
    """기록에서 추정한 실제 책상. 배열의 첫 축은 시범이다."""

    scene: DemonstrationScene
    task_table: TaskTable
    block_poses: list[BlockPose]
    start_joint_positions: numpy.ndarray
    position_numbers: numpy.ndarray

    def sample_poses_between_demonstrations(
        self, count: int, random_generator: numpy.random.Generator
    ) -> numpy.ndarray:
        """시범의 위치 둘을 무작위로 고르고, 그 둘 사이의 한 점을 무작위로 정한다.

        한 줄이 (정면 방향 위치, 왼쪽 방향 위치, 방향)이다. 방향은 팔에서 블록을 바라보는 방향을 기준으로 회전시킨다.
        """
        block_centers = numpy.array([(block_pose.forward_m, block_pose.left_m) for block_pose in self.block_poses])
        first_indices = random_generator.integers(0, len(block_centers), count)
        second_indices = random_generator.integers(0, len(block_centers), count)
        weights = random_generator.random((count, 1))
        positions = block_centers[first_indices] * weights + block_centers[second_indices] * (1.0 - weights)
        headings_rad = numpy.arctan2(positions[:, 1], positions[:, 0])
        yaws_rad = random_generator.uniform(-MAX_CUBE_YAW_RAD, MAX_CUBE_YAW_RAD, count)
        return numpy.column_stack([positions, headings_rad + yaws_rad])

    def sample_poses_around_demonstrations(self, count: int, random_generator: numpy.random.Generator) -> numpy.ndarray:
        """시범의 위치 하나를 무작위로 고르고, 거기서 조금 옮기고 회전시킨다.

        한 줄이 (정면 방향 위치, 왼쪽 방향 위치, 방향)이다. 학습에만 쓴다.
        """
        poses = numpy.array(
            [(block_pose.forward_m, block_pose.left_m, block_pose.yaw_rad) for block_pose in self.block_poses]
        )
        limits = numpy.array([MAX_TRAINING_OFFSET_M, MAX_TRAINING_OFFSET_M, MAX_TRAINING_YAW_RAD])
        selected_poses = poses[random_generator.integers(0, len(poses), count)]
        return selected_poses + random_generator.uniform(-limits, limits, (count, len(limits)))

    def get_box_limits(self) -> InnerLimitsOfTheBox:
        return inner_limits_of_the_box(self.task_table.box_center_m)

    def find_nearest_position_number(self, forward_m: float, left_m: float) -> int:
        """가장 가까운 시범의 블록이 놓여 있던 위치의 번호(1~5)."""
        distances = [
            numpy.hypot(block_pose.forward_m - forward_m, block_pose.left_m - left_m) for block_pose in self.block_poses
        ]
        return int(self.position_numbers[int(numpy.argmin(distances))])


@dataclass(frozen=True)
class EvaluationEpisode:
    """평가 에피소드 하나. start_index는 팔의 시작 자세로 쓸 시범의 번호(시범의 순서)다."""

    position_number: int
    block_pose: BlockPose
    start_index: int


@dataclass(frozen=True)
class EvaluationEpisodeResult:
    position_number: int
    forward_m: float
    left_m: float
    yaw_deg: float
    is_success: bool
    duration_s: float
    progress: str


class EvaluatedPolicy:
    """환경마다의 관측을 받아 명령(action)을 출력하는 것.

    시범의 재생, 모방 정책, 보정을 더한 정책이 모두 이 두 함수를 갖는다.
    """

    def reset(self, is_resetting: numpy.ndarray) -> None:
        """값이 참인 환경은 새 에피소드를 시작한다."""
        raise NotImplementedError

    def select_actions(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        raise NotImplementedError


def find_position_number(episode_index: int) -> int:
    """시범은 1번 위치부터 차례로 돌아가며 기록했고, 10번 시범이 1번 위치다."""
    return (episode_index - FIRST_EPISODE_AT_POSITION_ONE) % BLOCK_POSITION_COUNT + 1


def load_scene(path: Path) -> DemonstrationScene:
    """기록에서 추정한 장면이나 사진에서 측정한 장면을 읽는다. 파일에 카메라 항목이 있으면 사진에서 측정한 장면이다."""
    contents = json.loads(path.read_text(encoding="utf-8"))
    if SCENE_FROM_IMAGES_KEY in contents:
        return build_scene_from_images(load_the_scene_in_the_pictures(path))
    values = contents["scene"]
    values["box_offset_from_releases_m"] = tuple(values["box_offset_from_releases_m"])
    return SceneFromJointRecords(**values)


def build_scene_from_images(measured_scene: SceneInThePictures) -> SceneFromImages:
    """사진에서 측정한 값에, 사진으로는 알 수 없는 집게 턱의 마찰을 더한다. 상자의 방향(5도쯤)은 쓰지 않는다."""
    block_poses_by_episode = {}
    for episode_index, measured_pose in measured_scene.places_of_the_blocks.items():
        if episode_index not in EPISODES_WITH_BLOCK_MOVED_BY_HAND:
            block_poses_by_episode[episode_index] = BlockPose(
                measured_pose.forward, measured_pose.left, measured_pose.turn
            )
    box_center = (measured_scene.place_of_the_box.forward, measured_scene.place_of_the_box.left)
    return SceneFromImages(measured_scene.zeros, JAW_FRICTION, box_center, block_poses_by_episode)


def build_real_table(scene: DemonstrationScene, motors: MotorValues) -> RealTable:
    replayer = DemonstrationReplayer(load_real_arm_demonstrations(), motors, thread_count=1)
    joint_offsets = scene.get_joint_offsets_rad()
    environment = replayer.environment
    start_joint_positions = []
    position_numbers = []
    for record, key_steps in zip(replayer.records, replayer.key_steps, strict=True):
        start_joint_positions.append(record.measured[key_steps.first_movement_step] + joint_offsets)
        position_numbers.append(find_position_number(record.number_of_the_episode))
    clipped_start_joint_positions = numpy.clip(
        start_joint_positions, environment.lowest_targets, environment.highest_targets
    )
    task_table = replace(
        replayer.make_task_table(scene), episode_length_steps=EPISODE_DURATION_S * CONTROL_STEPS_PER_SECOND
    )
    return RealTable(
        scene=scene,
        task_table=task_table,
        block_poses=replayer.get_block_poses(scene),
        start_joint_positions=clipped_start_joint_positions,
        position_numbers=numpy.array(position_numbers),
    )


class RealTablePickEnvironment(So101PickEnvironments):
    """실제 책상의 배치에서, 시범을 시작할 때의 팔 자세와 블록 위치에서 시작하는 학습용 환경."""

    def __init__(
        self,
        environment_count: int,
        seed: int,
        real_table: RealTable,
        motors: MotorsOfTheTraining,
        rewards: RewardsOfThePickTask = DEFAULT_REWARDS,
        thread_count: int | None = None,
    ) -> None:
        self.real_table = real_table
        super().__init__(environment_count, seed, rewards, thread_count, motors, real_table.task_table)

    def random_places_of_the_block(self, number: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        between_poses = self.real_table.sample_poses_between_demonstrations(number, self.random_numbers)
        around_poses = self.real_table.sample_poses_around_demonstrations(number, self.random_numbers)
        is_near_demonstration = self.random_numbers.random(number) < TRAINING_FRACTION_NEAR_DEMONSTRATIONS
        poses = numpy.where(is_near_demonstration[:, None], around_poses, between_poses)
        return poses[:, :2], poses[:, 2]

    def put_the_blocks(self, indices: numpy.ndarray, places: numpy.ndarray, turns: numpy.ndarray) -> None:
        super().put_the_blocks(indices, places, turns)
        selected = self.random_numbers.integers(0, len(self.real_table.start_joint_positions), len(indices))
        self.set_arm_joint_positions(indices, self.real_table.start_joint_positions[selected])


def sample_episodes_near_demonstrations(real_table: RealTable, episodes_per_position: int) -> list[EvaluationEpisode]:
    """블록 위치 다섯 곳에 같은 수의 에피소드를 만든다.

    그 위치의 시범 하나를 무작위로 고르고, 그 시범의 블록 위치에서 조금 옮기고 회전시킨다.
    """
    random_generator = numpy.random.default_rng(EVALUATION_SEED)
    offset_limit_m, yaw_limit_rad = MAX_OFFSET_NEAR_DEMONSTRATIONS_M, MAX_YAW_NEAR_DEMONSTRATIONS_RAD
    episodes = []
    for position_number in range(1, BLOCK_POSITION_COUNT + 1):
        members = numpy.flatnonzero(real_table.position_numbers == position_number)
        for _ in range(episodes_per_position):
            block_pose = real_table.block_poses[int(random_generator.choice(members))]
            offset_m = random_generator.uniform(-offset_limit_m, offset_limit_m, 2)
            shifted_pose = BlockPose(
                forward_m=block_pose.forward_m + float(offset_m[0]),
                left_m=block_pose.left_m + float(offset_m[1]),
                yaw_rad=block_pose.yaw_rad + float(random_generator.uniform(-yaw_limit_rad, yaw_limit_rad)),
            )
            start_index = int(random_generator.integers(0, len(real_table.start_joint_positions)))
            episodes.append(EvaluationEpisode(position_number, shifted_pose, start_index))
    return episodes


def sample_episodes_between_demonstrations(real_table: RealTable, episode_count: int) -> list[EvaluationEpisode]:
    """시범의 위치들 사이에 에피소드를 만든다. 위치의 번호는 가장 가까운 시범의 번호를 쓴다."""
    random_generator = numpy.random.default_rng(EVALUATION_SEED)
    episodes = []
    for forward_m, left_m, yaw_rad in real_table.sample_poses_between_demonstrations(episode_count, random_generator):
        block_pose = BlockPose(float(forward_m), float(left_m), float(yaw_rad))
        start_index = int(random_generator.integers(0, len(real_table.start_joint_positions)))
        episodes.append(
            EvaluationEpisode(real_table.find_nearest_position_number(forward_m, left_m), block_pose, start_index)
        )
    return episodes


def make_evaluation_episodes(real_table: RealTable, area: str, episodes_per_position: int) -> list[EvaluationEpisode]:
    if area == AREA_NEAR_DEMONSTRATIONS:
        return sample_episodes_near_demonstrations(real_table, episodes_per_position)
    if area == AREA_BETWEEN_DEMONSTRATIONS:
        return sample_episodes_between_demonstrations(real_table, episodes_per_position * BLOCK_POSITION_COUNT)
    raise ValueError(f"알 수 없는 평가 구역입니다: {area}")


class EpisodeProgressTracker:
    """여러 에피소드를 동시에 실행하는 동안, 에피소드마다 과제를 어디까지 진행했는지 기록한다."""

    def __init__(self, episode_count: int) -> None:
        self.completed_steps = 0
        self.consecutive_steps_in_box = numpy.zeros(episode_count, dtype=numpy.int64)
        self.steps_until_success = numpy.full(episode_count, CONTROL_STEPS_OF_ONE_TRIAL)
        self.has_succeeded = numpy.zeros(episode_count, dtype=bool)
        self.was_grasped = numpy.zeros(episode_count, dtype=bool)
        self.was_lifted = numpy.zeros(episode_count, dtype=bool)

    def add(self, result: StepOfAllEnvironments) -> None:
        self.completed_steps += 1
        self.was_grasped |= result.is_grasped
        self.was_lifted |= result.is_lifted
        self.consecutive_steps_in_box = numpy.where(result.is_in_the_box, self.consecutive_steps_in_box + 1, 0)
        is_succeeding_now = self.consecutive_steps_in_box >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
        self.steps_until_success[is_succeeding_now & ~self.has_succeeded] = self.completed_steps
        self.has_succeeded |= is_succeeding_now

    def get_progress_label(self, index: int) -> str:
        return describe_progress(
            is_success=bool(self.has_succeeded[index]),
            was_lifted=bool(self.was_lifted[index]),
            was_grasped=bool(self.was_grasped[index]),
        )

    def make_result(self, index: int, episode: EvaluationEpisode) -> EvaluationEpisodeResult:
        return EvaluationEpisodeResult(
            position_number=episode.position_number,
            forward_m=round(episode.block_pose.forward_m, 4),
            left_m=round(episode.block_pose.left_m, 4),
            yaw_deg=round(float(numpy.rad2deg(episode.block_pose.yaw_rad)), 1),
            is_success=bool(self.has_succeeded[index]),
            duration_s=round(float(self.steps_until_success[index]) / CONTROL_STEPS_PER_SECOND, 2),
            progress=self.get_progress_label(index),
        )


class TableEvaluation:
    """평가 에피소드들을 동시에 실행한다.

    규칙은 과제 환경과 같다: 한 에피소드는 40초이고, 블록이 상자 안에 1초 동안 연속으로 있으면 성공이다.
    """

    def __init__(
        self,
        real_table: RealTable,
        episodes: list[EvaluationEpisode],
        motors: MotorValues,
        thread_count: int | None = None,
    ) -> None:
        self.episodes = episodes
        self.real_table = real_table
        self.environment = So101PickEnvironments(
            len(episodes),
            seed=0,
            number_of_threads=thread_count,
            motors=MotorsOfTheTraining(motors),
            task_table=replace(real_table.task_table, episode_length_steps=CONTROL_STEPS_OF_ONE_TRIAL + 1),
        )

    def reset(self) -> None:
        """에피소드마다 블록을 정해진 위치에 놓고, 팔을 정해진 자세로 둔다."""
        environment = self.environment
        all_ids = numpy.arange(len(self.episodes))
        block_centers = numpy.array(
            [(episode.block_pose.forward_m, episode.block_pose.left_m) for episode in self.episodes]
        )
        yaws_rad = numpy.array([episode.block_pose.yaw_rad for episode in self.episodes])
        environment.put_the_blocks(all_ids, block_centers, yaws_rad)
        start_joint_positions = self.real_table.start_joint_positions[
            [episode.start_index for episode in self.episodes]
        ]
        environment.set_arm_joint_positions(all_ids, start_joint_positions)
        environment.seen = environment.sensors_without_moving()

    def run(
        self, policy: EvaluatedPolicy, on_step: Callable[[EpisodeProgressTracker], None] | None = None
    ) -> list[EvaluationEpisodeResult]:
        """on_step은 스텝마다 한 번 호출된다. 영상을 만들 때 그 순간의 상태를 저장하는 데 쓴다."""
        self.reset()
        environment = self.environment
        policy.reset(numpy.ones(len(self.episodes), dtype=bool))
        progress = EpisodeProgressTracker(len(self.episodes))
        for _ in range(CONTROL_STEPS_OF_ONE_TRIAL):
            result = environment.step(
                policy.select_actions(environment.observations(), environment.targets_of_the_joints)
            )
            progress.add(result)
            if on_step is not None:
                on_step(progress)
            if progress.has_succeeded.all():
                break
        return [progress.make_result(index, episode) for index, episode in enumerate(self.episodes)]


def describe_progress(*, is_success: bool, was_lifted: bool, was_grasped: bool) -> str:
    if is_success:
        return PROGRESS_IN_BOX
    if was_lifted:
        return PROGRESS_LIFTED
    if was_grasped:
        return PROGRESS_GRASPED
    return PROGRESS_NEVER_GRASPED


def compute_success_rate(results: list[EvaluationEpisodeResult]) -> float:
    return sum(result.is_success for result in results) / len(results)


def compute_success_rate_per_position(results: list[EvaluationEpisodeResult]) -> dict[int, float]:
    successes: dict[int, list[bool]] = {}
    for result in results:
        successes.setdefault(result.position_number, []).append(result.is_success)
    return {position_number: sum(values) / len(values) for position_number, values in sorted(successes.items())}


def meets_criteria(results: list[EvaluationEpisodeResult]) -> bool:
    """평가하기 전에 정한 두 가지 합격 기준: 전체 성공률 85% 이상, 위치마다 성공률 70% 이상."""
    min_success_rate_per_position = min(compute_success_rate_per_position(results).values())
    return (
        compute_success_rate(results) >= MIN_SUCCESS_RATE
        and min_success_rate_per_position >= MIN_SUCCESS_RATE_PER_POSITION
    )
