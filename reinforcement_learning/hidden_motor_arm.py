"""모터 값을 에이전트에게 알려 주지 않는 팔. 시뮬레이션에서 학습한 정책을 다른 팔로 옮기는 실험에 쓴다.

실제 팔에서 하기 전에 하는 연습이라, 이 팔도 시뮬레이션이다. 다만 모터 값이 에이전트가 쓰는 시뮬레이션과 다르고,
에이전트는 그 값을 알 수 없다.
에이전트에게 돌려주는 것은 실제 팔에서도 얻을 수 있는 것뿐이다: 보낸 명령, 측정한 관절 각도, 블록을 어디까지 옮겼는지,
걸린 시간. 기본으로는 실제 팔의 기록에서 찾은 모터 값(results/2026-12-29/real_motors)을 숨겨 둔다.
"""

from dataclasses import dataclass

import numpy
from demonstration_replay import BlockPose, compute_actions_toward
from motors_of_the_so101 import MotorValues
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    EPISODES_PER_POSITION,
    EpisodeProgressTracker,
    EvaluatedPolicy,
    EvaluationEpisode,
    EvaluationEpisodeResult,
    RealTable,
    TableEvaluation,
    make_evaluation_episodes,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

# 에피소드 하나에서 기록하는 시간. 사람의 시범은 가장 긴 것이 17초였다.
LOGGED_DURATION_S = 20
MAX_LOGGED_STEPS = LOGGED_DURATION_S * CONTROL_STEPS_PER_SECOND
# 한 스텝 동안 명령이 이 값(rad)보다 적게 바뀌면, 그 관절에는 멈춰 있으라는 명령을 보낸 것으로 본다.
STATIONARY_COMMAND_CHANGE_RAD = 0.002
# 지연을 찾을 때, 명령을 최대 몇 스텝까지 늦춰 볼지(한 스텝은 33ms다).
MAX_LAG_STEPS = 10
CONTROL_STEP_MS = 1000.0 / CONTROL_STEPS_PER_SECOND


@dataclass(frozen=True)
class EpisodeLog:
    """에피소드 하나의 기록. commands와 joint_positions의 첫 축은 스텝, 둘째 축은 관절이다(rad)."""

    commands: numpy.ndarray
    joint_positions: numpy.ndarray
    result: EvaluationEpisodeResult


class HiddenMotorArm:
    """정책을 받아 실행하고, 실제 팔에서도 얻을 수 있는 것만 돌려준다. 팔을 움직인 시간을 합산한다."""

    def __init__(
        self,
        real_table: RealTable,
        hidden_motors: MotorValues,
        thread_count: int | None = None,
        evaluation_episodes_per_position: int = EPISODES_PER_POSITION,
    ) -> None:
        self.real_table = real_table
        self.hidden_motors = hidden_motors
        self.thread_count = thread_count
        self.moved_duration_s = 0.0
        self.evaluation_episodes = make_evaluation_episodes(
            real_table, AREA_BETWEEN_DEMONSTRATIONS, evaluation_episodes_per_position
        )

    def run_episodes(self, policy: EvaluatedPolicy, episodes: list[EvaluationEpisode]) -> list[EpisodeLog]:
        evaluation = TableEvaluation(self.real_table, episodes, self.hidden_motors, self.thread_count)
        commands: list[numpy.ndarray] = []
        joint_positions: list[numpy.ndarray] = []

        def record_step(_: EpisodeProgressTracker) -> None:
            environment = evaluation.environment
            commands.append(environment.targets_of_the_joints.copy())
            joint_positions.append(environment.states[:, environment.columns_of_the_angles].copy())

        logs = []
        for index, result in enumerate(evaluation.run(policy, record_step)):
            logged_steps = min(len(commands), MAX_LOGGED_STEPS)
            if result.is_success:
                logged_steps = min(logged_steps, round(result.duration_s * CONTROL_STEPS_PER_SECOND))
            self.moved_duration_s += logged_steps / CONTROL_STEPS_PER_SECOND
            logs.append(
                EpisodeLog(
                    commands=numpy.array([step_values[index] for step_values in commands[:logged_steps]]),
                    joint_positions=numpy.array([step_values[index] for step_values in joint_positions[:logged_steps]]),
                    result=result,
                )
            )
        return logs

    def evaluate_hidden_from_agent(self, policy: EvaluatedPolicy) -> list[EvaluationEpisodeResult]:
        """평가 에피소드(300개)의 결과.

        실험 결과 표에만 쓴다. 에이전트에게 보여 주지 않고, 팔을 움직인 시간에도 넣지 않는다.
        """
        episodes = self.evaluation_episodes
        return TableEvaluation(self.real_table, episodes, self.hidden_motors, self.thread_count).run(policy)


def sample_episodes(
    real_table: RealTable, episode_count: int, random_generator: numpy.random.Generator
) -> list[EvaluationEpisode]:
    """에이전트가 요청한 에피소드의 블록 위치. 평가 에피소드와는 다른 시드로 무작위로 고른다."""
    episodes = []
    for forward_m, left_m, yaw_rad in real_table.sample_poses_between_demonstrations(episode_count, random_generator):
        block_pose = BlockPose(float(forward_m), float(left_m), float(yaw_rad))
        start_index = int(random_generator.integers(0, len(real_table.start_joint_positions)))
        episodes.append(
            EvaluationEpisode(real_table.find_nearest_position_number(forward_m, left_m), block_pose, start_index)
        )
    return episodes


def replay_commands_in_simulation(
    real_table: RealTable, episodes: list[EvaluationEpisode], logs: list[EpisodeLog], motors: MotorValues
) -> list[numpy.ndarray]:
    """기록된 명령을 motors의 시뮬레이션에 그대로 보냈을 때의 관절 각도. 블록과 팔은 기록과 같은 위치에서 시작한다."""
    evaluation = TableEvaluation(real_table, episodes, motors)
    evaluation.reset()
    environment = evaluation.environment
    max_steps = max(len(episode_log.commands) for episode_log in logs)
    joint_positions = numpy.zeros((max_steps, len(episodes), len(NAMES_OF_THE_ARM_JOINTS)))
    for step in range(max_steps):
        desired_targets = numpy.array(
            [episode_log.commands[min(step, len(episode_log.commands) - 1)] for episode_log in logs]
        )
        environment.step(compute_actions_toward(desired_targets, environment.targets_of_the_joints))
        joint_positions[step] = environment.states[:, environment.columns_of_the_angles]
    return [joint_positions[: len(episode_log.commands), index] for index, episode_log in enumerate(logs)]


@dataclass(frozen=True)
class JointResponse:
    """관절 하나가 명령을 따라가는 특성.

    steady_state_error_deg는 멈춰 있을 때 관절 각도가 명령에서 벗어난 크기다.
    lag_ms는 관절이 명령보다 늦게 움직이는 시간이다.
    """

    steady_state_error_deg: float
    lag_ms: float


def measure_joint_responses(commands: list[numpy.ndarray], joint_positions: list[numpy.ndarray]) -> list[JointResponse]:
    return [
        JointResponse(
            measure_steady_state_error_deg(commands, joint_positions, joint_index),
            measure_lag_ms(commands, joint_positions, joint_index),
        )
        for joint_index in range(len(NAMES_OF_THE_ARM_JOINTS))
    ]


def measure_steady_state_error_deg(
    commands: list[numpy.ndarray], joint_positions: list[numpy.ndarray], joint_index: int
) -> float:
    errors_rad = []
    for episode_commands, episode_positions in zip(commands, joint_positions, strict=True):
        is_stationary = (
            numpy.abs(numpy.diff(episode_commands[:, joint_index], prepend=episode_commands[0, joint_index]))
            < STATIONARY_COMMAND_CHANGE_RAD
        )
        errors_rad.append(
            numpy.abs(episode_commands[is_stationary, joint_index] - episode_positions[is_stationary, joint_index])
        )
    all_errors_rad = numpy.concatenate(errors_rad)
    if len(all_errors_rad) == 0:
        return 0.0
    return float(numpy.rad2deg(all_errors_rad.mean()))


def measure_lag_ms(commands: list[numpy.ndarray], joint_positions: list[numpy.ndarray], joint_index: int) -> float:
    """명령을 몇 ms 늦췄을 때 측정한 각도와 가장 비슷한지 찾는다. 멈춰 있을 때 벗어난 각도만큼은 빼고 비교한다."""
    best_lag_steps = 0
    min_spread = numpy.inf
    for lag_steps in range(MAX_LAG_STEPS + 1):
        spreads = []
        for episode_commands, episode_positions in zip(commands, joint_positions, strict=True):
            end_step = len(episode_commands) - lag_steps
            if end_step > 1:
                spreads.append(
                    float(
                        numpy.std(episode_positions[lag_steps:, joint_index] - episode_commands[:end_step, joint_index])
                    )
                )
        spread = float(numpy.mean(spreads))
        if spread < min_spread:
            best_lag_steps, min_spread = lag_steps, spread
    return best_lag_steps * CONTROL_STEP_MS


def compute_joint_differences_deg(first: list[numpy.ndarray], second: list[numpy.ndarray]) -> numpy.ndarray:
    """두 팔의 관절 각도가 관절마다 얼마나 다른지(차이의 제곱 평균의 제곱근, 도)."""
    differences = numpy.concatenate(
        [first_positions - second_positions for first_positions, second_positions in zip(first, second, strict=True)]
    )
    return numpy.rad2deg(numpy.sqrt(numpy.mean(numpy.square(differences), axis=0)))
