"""시범을 그대로 따라갈수록 보상을 많이 받는 학습용 환경(모방 보상, motion tracking).

사람이 조종한 시범을 시뮬레이션에서 재생해서 얻은 동작을, 정책이 따라 할 기준 동작(reference)으로 쓴다.
과제의 단계별 보상을 사람이 설계하지 않는다.
보상은 '지금 기준 동작과 얼마나 같은가' 하나뿐이고, 다음 네 가지를 비교한다.

1. 관절의 각도.
2. 블록을 기준으로 한 손의 위치. 블록이 기준 동작과 다른 곳에 놓여 있으면, 손도 그만큼 다른 곳으로 가야 한다.
3. 집게를 벌린 정도.
4. 블록의 위치. 처음에는 블록이 놓인 위치가 목표이고, 상자에 가까워질수록 기준 동작에서 블록이 지나간 길과 같아진다.

에피소드는 시범의 임의의 순간에서 시작한다(그 순간의 상태를 그대로 불러온다).
손이 기준 동작에서 8cm 넘게 벗어나면 에피소드를 바로
끝낸다. 둘 다 사람의 동작을 따라 하도록 학습시키는 연구(DeepMimic)에서 쓰는 방법이다.
"""

from dataclasses import dataclass, replace

import numpy
from demonstration_selection import TrainingDemonstration
from joint_records_of_the_follower import INDEX_OF_THE_JAW
from motors_of_the_so101 import MotorsOfTheTraining
from normalized_policy import NormalizedPolicy
from real_table_environment import EvaluatedPolicy, RealTable
from so101_pick_environments import (
    NUMBER_OF_JOINTS,
    NUMBER_OF_OBSERVED_VALUES,
    So101PickEnvironments,
)

JOINT_POSITION_COLUMNS = slice(0, 6)
HAND_POSITION_COLUMNS = slice(18, 21)
BLOCK_POSITION_COLUMNS = slice(21, 24)
POSITION_SIZE = 3

# 정책의 입력에는 다음 스텝의 기준 동작과, 조금 뒤(0.17초, 0.5초)의 기준 동작을 넣는다.
# 모터가 목표 각도에 도달하는 데 시간이 걸리기 때문이다.
LOOKAHEAD_STEPS = (1, 5, 15)
TRACKING_OBSERVATION_SIZE = NUMBER_OF_OBSERVED_VALUES + len(LOOKAHEAD_STEPS) * NUMBER_OF_JOINTS + 2 * POSITION_SIZE

# 블록의 중심을 처음 위치에서 옮기는 최대 폭. 손이 블록에서 이 거리 넘게 떨어져 있는 순간에서 시작할 때만 옮긴다.
MAX_BLOCK_OFFSET_M = 0.03
MAX_BLOCK_YAW_RAD = float(numpy.deg2rad(45.0))
HAND_DISTANCE_TO_MOVE_BLOCK_M = 0.08
MAX_PATH_FRACTION_AT_REST = 0.01
EARLY_TERMINATION_DISTANCE_M = 0.08
MIN_REMAINING_STEPS_AT_RESET = 30


@dataclass(frozen=True)
class TrackingRewardSettings:
    """기준 동작과 같을수록 1에 가까워지는 네 가지 값에 곱하는 가중치와, 그 값이 1/e로 줄어드는 차이의 크기."""

    joint_weight: float = 0.25
    joint_error_scale_rad: float = 0.15  # rad
    hand_weight: float = 0.35
    hand_error_scale_m: float = 0.02  # m
    jaw_weight: float = 0.15
    jaw_error_scale_rad: float = 0.15  # rad
    block_weight: float = 0.25
    block_error_scale_m: float = 0.03  # m
    action_penalty_weight: float = 0.002


DEFAULT_TRACKING_REWARD_SETTINGS = TrackingRewardSettings()


@dataclass(frozen=True)
class ReferenceMotions:
    """기준 동작들. 배열의 앞 두 축은 (시범, 스텝)이고, 짧은 시범의 남는 스텝은 마지막 스텝의 값으로 채운다."""

    states: numpy.ndarray
    joint_targets: numpy.ndarray
    joint_positions: numpy.ndarray
    hand_positions: numpy.ndarray
    block_positions: numpy.ndarray
    # 블록이 상자까지 가는 경로에서 지금 어디쯤 있는지. 출발점이 0, 상자가 1이다.
    path_fractions: numpy.ndarray
    length_steps: numpy.ndarray


@dataclass(frozen=True)
class TrackingStepResult:
    """한 스텝의 결과. 배열의 첫 축은 환경이다."""

    rewards: numpy.ndarray
    # 기준 동작에서 너무 벗어나서 에피소드가 끝났다. 이 뒤에 받을 보상은 없다.
    is_terminated: numpy.ndarray
    # 기준 동작이 끝나서 에피소드가 끝났다.
    is_truncated: numpy.ndarray
    # 기준 동작과의 차이: 팔의 관절 다섯 개의 각도 차이(rad)와, 블록을 기준으로 한 손 위치의 차이(m).
    joint_errors_rad: numpy.ndarray
    hand_errors_m: numpy.ndarray
    is_in_box: numpy.ndarray


def compute_path_fractions(block_positions: numpy.ndarray) -> numpy.ndarray:
    """블록이 스텝마다 움직인 거리를 누적해서, 끝까지 움직인 전체 거리로 나눈 값."""
    step_distances = numpy.linalg.norm(numpy.diff(block_positions, axis=1), axis=2)
    cumulative_distances = numpy.concatenate(
        [numpy.zeros((len(block_positions), 1)), numpy.cumsum(step_distances, axis=1)], axis=1
    )
    return cumulative_distances / numpy.maximum(cumulative_distances[:, -1:], 1e-6)


def pad_with_last_value(target_length: int, values: numpy.ndarray) -> numpy.ndarray:
    """길이가 짧은 시범의 뒷부분을 마지막 스텝의 값으로 채운다."""
    missing_count = target_length - len(values)
    return numpy.concatenate([values, numpy.repeat(values[-1:], missing_count, axis=0)])


def build_reference_motions(demonstrations: list[TrainingDemonstration]) -> ReferenceMotions:
    length_steps = numpy.array([len(demonstration.states) for demonstration in demonstrations])
    max_length_steps = int(length_steps.max())
    states = numpy.stack(
        [pad_with_last_value(max_length_steps, demonstration.states) for demonstration in demonstrations]
    )
    targets = numpy.stack(
        [pad_with_last_value(max_length_steps, demonstration.applied_targets) for demonstration in demonstrations]
    )
    observations = numpy.stack(
        [pad_with_last_value(max_length_steps, demonstration.observations) for demonstration in demonstrations]
    )
    block_positions = observations[:, :, BLOCK_POSITION_COLUMNS].astype(numpy.float64)
    return ReferenceMotions(
        states=states,
        joint_targets=targets,
        joint_positions=observations[:, :, JOINT_POSITION_COLUMNS].astype(numpy.float64),
        hand_positions=observations[:, :, HAND_POSITION_COLUMNS].astype(numpy.float64),
        block_positions=block_positions,
        path_fractions=compute_path_fractions(block_positions),
        length_steps=length_steps,
    )


class ReferenceCursor:
    """환경마다, 어느 기준 동작의 몇 번째 스텝을 따라가고 있는지. 학습과 평가가 함께 쓴다."""

    def __init__(self, references: ReferenceMotions, environment_count: int) -> None:
        self.references = references
        self.reference_indices = numpy.zeros(environment_count, dtype=numpy.int64)
        self.step_indices = numpy.zeros(environment_count, dtype=numpy.int64)
        # 블록이 기준 동작에서 놓여 있던 위치보다 얼마나 옮겨져 있는지(m).
        self.block_offsets_m = numpy.zeros((environment_count, POSITION_SIZE))

    def get_values_ahead(self, values: numpy.ndarray, lookahead_steps: int) -> numpy.ndarray:
        """환경마다, 지금 따라가는 기준 동작에서 lookahead_steps 스텝 뒤의 값.

        기준 동작의 끝을 넘으면 마지막 값을 돌려준다.
        """
        step_indices = numpy.minimum(
            self.step_indices + lookahead_steps, self.references.length_steps[self.reference_indices] - 1
        )
        return values[self.reference_indices, step_indices]

    def compute_desired_block_positions(self, lookahead_steps: int) -> numpy.ndarray:
        """블록이 있어야 할 위치. 블록을 처음에 옮겨 놓은 만큼의 차이는 상자로 가는 동안 0으로 줄어든다."""
        remaining_fraction = 1.0 - self.get_values_ahead(self.references.path_fractions, lookahead_steps)
        return (
            self.get_values_ahead(self.references.block_positions, lookahead_steps)
            + self.block_offsets_m * remaining_fraction[:, None]
        )

    def compute_hand_errors(self, observations: numpy.ndarray, lookahead_steps: int) -> numpy.ndarray:
        """블록을 기준으로 한 손의 위치가 기준 동작과 얼마나 다른지(기준 동작의 값 - 지금의 값)."""
        references = self.references
        desired = self.get_values_ahead(references.hand_positions, lookahead_steps) - self.get_values_ahead(
            references.block_positions, lookahead_steps
        )
        return desired - (observations[:, HAND_POSITION_COLUMNS] - observations[:, BLOCK_POSITION_COLUMNS])

    def build_policy_observation(self, observations: numpy.ndarray) -> numpy.ndarray:
        """관측 38개 뒤에, 기준 동작과의 차이 24개를 붙인다."""
        joint_positions = observations[:, JOINT_POSITION_COLUMNS]
        observation_parts = [observations]
        for lookahead_steps in LOOKAHEAD_STEPS:
            observation_parts.append(
                self.get_values_ahead(self.references.joint_positions, lookahead_steps) - joint_positions
            )
        observation_parts.append(self.compute_hand_errors(observations, 1))
        observation_parts.append(self.compute_desired_block_positions(1) - observations[:, BLOCK_POSITION_COLUMNS])
        return numpy.concatenate(observation_parts, axis=1).astype(numpy.float32)


class DemonstrationTrackingEnvironment:
    """기준 동작을 따라가는 과제를 여러 환경에서 동시에 시뮬레이션한다."""

    def __init__(
        self,
        environment_count: int,
        seed: int,
        real_table: RealTable,
        references: ReferenceMotions,
        motors: MotorsOfTheTraining,
        reward_settings: TrackingRewardSettings = DEFAULT_TRACKING_REWARD_SETTINGS,
        thread_count: int | None = None,
    ) -> None:
        self.environment_count = environment_count
        self.references = references
        self.reward_settings = reward_settings
        self.random_generator = numpy.random.default_rng(seed)
        # 에피소드를 언제 끝낼지는 이 클래스가 정한다. 안쪽의 환경이 스스로 끝내지 않도록 에피소드 길이를 길게 둔다.
        steps_beyond_longest = int(references.length_steps.max()) + 1
        self.pick_environment = So101PickEnvironments(
            environment_count,
            seed,
            number_of_threads=thread_count,
            motors=motors,
            task_table=replace(real_table.task_table, episode_length_steps=steps_beyond_longest),
        )
        self.reference_cursor = ReferenceCursor(references, environment_count)
        self.reset_to_random_reference_states(numpy.arange(environment_count))

    def reset_to_random_reference_states(self, environment_ids: numpy.ndarray) -> None:
        """주어진 환경들을, 무작위로 고른 기준 동작의 무작위 순간에서 시작한다. 마지막 1초에서는 시작하지 않는다."""
        references = self.references
        reference_indices = self.random_generator.integers(0, len(references.length_steps), len(environment_ids))
        latest_start_steps = references.length_steps[reference_indices] - MIN_REMAINING_STEPS_AT_RESET
        step_indices = (self.random_generator.random(len(environment_ids)) * latest_start_steps).astype(numpy.int64)
        self.reset_to_reference_states(environment_ids, reference_indices, step_indices)
        distances = numpy.linalg.norm(
            references.hand_positions[reference_indices, step_indices]
            - references.block_positions[reference_indices, step_indices],
            axis=1,
        )
        is_at_rest = references.path_fractions[reference_indices, step_indices] < MAX_PATH_FRACTION_AT_REST
        can_move_block = is_at_rest & (distances > HAND_DISTANCE_TO_MOVE_BLOCK_M)
        offsets_m = self.random_generator.uniform(-MAX_BLOCK_OFFSET_M, MAX_BLOCK_OFFSET_M, (len(environment_ids), 2))
        yaws_rad = self.random_generator.uniform(-MAX_BLOCK_YAW_RAD, MAX_BLOCK_YAW_RAD, len(environment_ids))
        self.move_blocks(environment_ids, offsets_m * can_move_block[:, None], yaws_rad * can_move_block)
        self.pick_environment.seen = self.pick_environment.sensors_without_moving()

    def reset_to_reference_states(
        self, environment_ids: numpy.ndarray, reference_indices: numpy.ndarray, step_indices: numpy.ndarray
    ) -> None:
        """주어진 환경들을, 지정한 기준 동작의 지정한 스텝의 상태로 만든다."""
        environment = self.pick_environment
        if environment.motors.are_random():
            environment.change_the_motors(environment_ids)
        environment.states[environment_ids] = self.references.states[reference_indices, step_indices]
        environment.targets_of_the_joints[environment_ids] = self.references.joint_targets[
            reference_indices, step_indices
        ]
        environment.steps_done[environment_ids] = 0
        self.reference_cursor.reference_indices[environment_ids] = reference_indices
        self.reference_cursor.step_indices[environment_ids] = step_indices
        self.reference_cursor.block_offsets_m[environment_ids] = 0.0

    def move_blocks(self, environment_ids: numpy.ndarray, offsets_m: numpy.ndarray, yaws_rad: numpy.ndarray) -> None:
        """블록을 지금 위치에서 옮기고, 위에서 볼 때 주어진 각도만큼 회전시킨다."""
        environment = self.pick_environment
        block_column = environment.first_column_of_the_block
        quaternion_columns = slice(block_column + 3, block_column + 7)
        environment.states[environment_ids, block_column : block_column + 2] += offsets_m
        quaternion_w, quaternion_x, quaternion_y, quaternion_z = environment.states[
            environment_ids, quaternion_columns
        ].T
        half_cosine, half_sine = numpy.cos(yaws_rad / 2.0), numpy.sin(yaws_rad / 2.0)
        environment.states[environment_ids, quaternion_columns] = numpy.stack(
            [
                half_cosine * quaternion_w - half_sine * quaternion_z,
                half_cosine * quaternion_x - half_sine * quaternion_y,
                half_cosine * quaternion_y + half_sine * quaternion_x,
                half_cosine * quaternion_z + half_sine * quaternion_w,
            ],
            axis=1,
        )
        self.reference_cursor.block_offsets_m[environment_ids, :2] = offsets_m

    def observations(self) -> numpy.ndarray:
        return self.reference_cursor.build_policy_observation(self.pick_environment.observations())

    def step(self, actions: numpy.ndarray) -> TrackingStepResult:
        """환경마다 명령(action) 하나를 적용해 1/30초를 시뮬레이션하고, 같은 만큼 진행한 기준 동작과 비교한다."""
        result = self.pick_environment.step(actions)
        self.reference_cursor.step_indices += 1
        observations = result.last_observations
        joint_differences = observations[:, JOINT_POSITION_COLUMNS] - self.reference_cursor.get_values_ahead(
            self.references.joint_positions, 0
        )
        joint_errors_rad = numpy.sqrt(numpy.mean(joint_differences[:, :INDEX_OF_THE_JAW] ** 2, axis=1))
        jaw_errors_rad = numpy.abs(joint_differences[:, INDEX_OF_THE_JAW])
        hand_errors_m = numpy.linalg.norm(self.reference_cursor.compute_hand_errors(observations, 0), axis=1)
        block_errors_m = numpy.linalg.norm(
            observations[:, BLOCK_POSITION_COLUMNS] - self.reference_cursor.compute_desired_block_positions(0), axis=1
        )
        settings = self.reward_settings
        rewards = (
            settings.joint_weight * numpy.exp(-((joint_errors_rad / settings.joint_error_scale_rad) ** 2))
            + settings.hand_weight * numpy.exp(-((hand_errors_m / settings.hand_error_scale_m) ** 2))
            + settings.jaw_weight * numpy.exp(-((jaw_errors_rad / settings.jaw_error_scale_rad) ** 2))
            + settings.block_weight * numpy.exp(-((block_errors_m / settings.block_error_scale_m) ** 2))
            - settings.action_penalty_weight * numpy.sum(numpy.clip(actions, -1.0, 1.0) ** 2, axis=1)
        )
        is_terminated = (hand_errors_m > EARLY_TERMINATION_DISTANCE_M) | (block_errors_m > EARLY_TERMINATION_DISTANCE_M)
        is_at_reference_end = (
            self.reference_cursor.step_indices
            >= self.references.length_steps[self.reference_cursor.reference_indices] - 1
        )
        return TrackingStepResult(
            rewards,
            is_terminated,
            is_at_reference_end & ~is_terminated,
            joint_errors_rad,
            hand_errors_m,
            result.is_in_the_box,
        )


class TrackingPolicyOnNearestReference(EvaluatedPolicy):
    """평가용: 에피소드마다, 블록이 가장 가까이 있던 시범을 기준 동작으로 정해 처음부터 따라간다."""

    def __init__(self, policy: NormalizedPolicy, references: ReferenceMotions, block_positions: numpy.ndarray) -> None:
        self.policy = policy
        self.reference_cursor = ReferenceCursor(references, len(block_positions))
        reference_block_positions = references.block_positions[:, 0, :2]
        for index, block_position in enumerate(block_positions):
            distances = numpy.linalg.norm(reference_block_positions - block_position, axis=1)
            nearest_index = int(numpy.argmin(distances))
            self.reference_cursor.reference_indices[index] = nearest_index
            self.reference_cursor.block_offsets_m[index, :2] = block_position - reference_block_positions[nearest_index]

    def reset(self, is_resetting: numpy.ndarray) -> None:
        self.reference_cursor.step_indices[is_resetting] = 0

    def select_actions(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        del current_targets
        actions = self.policy.select_deterministic_actions(self.reference_cursor.build_policy_observation(observations))
        self.reference_cursor.step_indices += 1
        return actions
