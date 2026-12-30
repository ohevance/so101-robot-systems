"""학습한 팔 뻗기 정책을 파일로 저장하고, 읽고, 탐색 잡음 없이 평가한다.

학습할 때는 정책이 낸 평균에 잡음을 더한 행동을 쓴다(탐색). 평가할 때는 평균을 그대로 쓴다.
평가의 목표는 시드로 정해 두어, 언제 평가해도 같은 목표들로 잰다.
PPO로 학습한 정책과 SAC로 학습한 정책을 같은 평가로 잰다.
정책 파일에 적힌 알고리즘의 이름을 보고 맞는 신경망으로 읽는다.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy
import torch
from keeper_of_the_gaps import KeeperOfTheGaps
from limits_of_the_guard import LimitsOfTheGuard
from motors_of_the_so101 import MotorsOfTheTraining, motors_that_the_policy_learned_with
from ppo import PolicyAndValueNetworks, RunningAverage
from sac import PolicyNetwork
from shape_of_the_arm import WIDEST_GAP_TO_LOOK_AT_IN_METERS, ShapeOfTheArm
from so101_reach_environment import (
    DEFAULT_TASK,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    NUMBER_OF_OBSERVED_VALUES,
    NUMBER_OF_REACHING_JOINTS,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    SettingsOfTheReachTask,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
    random_position_of_a_target,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND, HIGHEST_ACTION, LOWEST_ACTION

NAME_OF_THE_POLICY_FILE = "policy.pt"
NAME_OF_PPO = "PPO"
NAME_OF_SAC = "SAC"
SEED_OF_THE_TARGETS_OF_THE_EVALUATION = 20261223
PERCENT_OF_THE_HIGH_END = 95


class PolicyOfAnyAlgorithm(Protocol):
    """평가가 정책에 바라는 것 하나: 관측 하나를 받아 탐색 잡음 없는 행동을 돌려준다."""

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 잡음 없는 행동을 돌려준다."""


@dataclass
class ReachPolicy:
    """PPO로 학습하는 정책. 정책과 가치의 신경망, 그리고 관측의 크기를 맞추는 데 쓰는 평균과 분산."""

    networks: PolicyAndValueNetworks
    average_of_the_observations: RunningAverage

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 정책이 낸 행동의 평균을 그대로 돌려준다."""
        normalized_observation = self.average_of_the_observations.normalized(observation)
        observations = torch.as_tensor(normalized_observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mean_of_the_actions = self.networks.mean_of_the_actions(observations)
        return mean_of_the_actions.squeeze(0).numpy()


@dataclass
class SacReachPolicy:
    """SAC로 학습하는 정책의 신경망. 관측은 크기를 맞추지 않고 그대로 넣는다."""

    network: PolicyNetwork

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 평균을 tanh로 누른 행동을 돌려준다. 신경망이 GPU에 있으면 거기서 계산한다."""
        device = next(self.network.parameters()).device
        observations = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            actions = self.network.actions_without_noise(observations)
        return actions.squeeze(0).cpu().numpy()


def new_reach_policy(number_of_observed_values: int = NUMBER_OF_OBSERVED_VALUES) -> ReachPolicy:
    """아직 학습하지 않은 PPO의 정책을 만든다. 과제의 설정에 따라 관측의 값의 수가 다를 수 있다."""
    networks = PolicyAndValueNetworks(number_of_observed_values, NUMBER_OF_REACHING_JOINTS)
    return ReachPolicy(networks, RunningAverage((number_of_observed_values,)))


def new_sac_reach_policy() -> SacReachPolicy:
    """아직 학습하지 않은 SAC의 정책을 만든다."""
    return SacReachPolicy(PolicyNetwork(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_REACHING_JOINTS))


def save_the_policy(policy: ReachPolicy, file_of_the_policy: Path, facts_of_the_training: dict[str, object]) -> None:
    """신경망의 가중치, 관측의 평균과 분산, 학습의 기록(스텝 수, 시드 같은 것)을 파일 하나에 저장한다."""
    contents = {
        "networks": policy.networks.state_dict(),
        "mean_of_the_observations": torch.as_tensor(policy.average_of_the_observations.mean),
        "variance_of_the_observations": torch.as_tensor(policy.average_of_the_observations.variance),
        "count_of_the_observations": float(policy.average_of_the_observations.count),
        "facts_of_the_training": facts_of_the_training,
    }
    torch.save(contents, file_of_the_policy)


def save_the_sac_policy(
    policy: SacReachPolicy, file_of_the_policy: Path, facts_of_the_training: dict[str, object]
) -> None:
    """SAC의 정책 신경망의 가중치(CPU로 옮긴 것)와 학습의 기록을 파일 하나에 저장한다."""
    weights_on_the_cpu = {}
    for name, weights in policy.network.state_dict().items():
        weights_on_the_cpu[name] = weights.cpu()
    contents = {"policy_network": weights_on_the_cpu, "facts_of_the_training": facts_of_the_training}
    torch.save(contents, file_of_the_policy)


def load_the_policy(file_of_the_policy: Path) -> tuple[PolicyOfAnyAlgorithm, dict[str, object]]:
    """저장해 둔 정책을 읽는다. 정책과 학습의 기록을 돌려준다.

    학습의 기록에 적힌 알고리즘이 SAC면 SAC의 정책으로 읽고, 아니면(이름이 없는 파일도) PPO의 정책으로 읽는다.
    """
    contents = torch.load(file_of_the_policy, map_location="cpu", weights_only=True)
    facts_of_the_training = contents["facts_of_the_training"]
    if facts_of_the_training.get("algorithm", NAME_OF_PPO) == NAME_OF_SAC:
        sac_policy = new_sac_reach_policy()
        sac_policy.network.load_state_dict(contents["policy_network"])
        return sac_policy, facts_of_the_training
    mean_of_the_observations = contents["mean_of_the_observations"].numpy()
    policy = new_reach_policy(len(mean_of_the_observations))
    policy.networks.load_state_dict(contents["networks"])
    policy.average_of_the_observations.mean = mean_of_the_observations
    policy.average_of_the_observations.variance = contents["variance_of_the_observations"].numpy()
    policy.average_of_the_observations.count = contents["count_of_the_observations"]
    return policy, contents["facts_of_the_training"]


def new_reach_environment(settings: SettingsOfTheReachTask, motors: MotorsOfTheTraining) -> So101ReachEnvironment:
    """과제의 설정과 모터로 환경을 만든다. 틈을 지키는 설정이면 안전 장치의 그 부분도 만들어 넣는다.

    안전 장치는 무게로 처지는 만큼을 가운데 값의 버티는 힘(강성)으로 셈한다. 바뀐 팔의 값은 모른다. 실제 팔에서와 같다.
    팔에서 돌릴 때와 다른 것이 하나 있다. 지금의 빠르기로 앞을 보는 것(steps_to_look_ahead)은 이 정책들이 배운 뒤에
    안전 장치에 더했다. 학습을 그대로 다시 할 수 있게, 여기서는 보지 않는다.
    """
    keeper = None
    if settings.gaps_are_kept:
        shape = ShapeOfTheArm(WIDEST_GAP_TO_LOOK_AT_IN_METERS, motors.center.stiffness)
        keeper = KeeperOfTheGaps(LimitsOfTheGuard(steps_to_look_ahead=0), shape)
    model = build_the_model_of_the_reach_environment()
    return So101ReachEnvironment(model, settings=settings, motors=motors, keeper=keeper)


def environment_for_the_policy_of(
    facts_of_the_training: dict[str, object], motors: MotorsOfTheTraining | None = None
) -> So101ReachEnvironment:
    """정책을 돌려 볼 환경. 행동의 뜻과 관측이 학습할 때와 같아야 하므로, 학습의 기록에 적힌 과제의 설정으로 만든다.

    과제의 설정이 적혀 있지 않은 정책(설정값이 생기기 전에 학습한 것)은 기본 과제로 학습한 것이다.
    motors를 주지 않으면 정책이 배운 팔의 모터로 돌린다.
    """
    settings = dataclasses.replace(DEFAULT_TASK, **facts_of_the_training.get("task", {}))
    if motors is None:
        motors = motors_that_the_policy_learned_with(facts_of_the_training)
    return new_reach_environment(settings, motors)


def environment_on_another_arm(
    facts_of_the_training: dict[str, object], motors: MotorsOfTheTraining, *, joints_are_measured: bool
) -> So101ReachEnvironment:
    """정책이 배운 과제 그대로, 팔의 모터와 관절의 값을 재는 법만 바꾼 환경. 배운 팔이 아닌 팔에서 시험할 때 쓴다."""
    task = dict(facts_of_the_training.get("task", {}))
    task["joints_are_measured_as_on_the_real_arm"] = joints_are_measured
    return environment_for_the_policy_of(facts_of_the_training | {"task": task}, motors)


def targets_of_the_evaluation(number_of_episodes: int) -> numpy.ndarray:
    """평가에 쓰는 목표들. 모양은 (에피소드의 수, 3, 3)이고, 같은 수를 주면 언제나 같은 목표들이다."""
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TARGETS_OF_THE_EVALUATION)
    targets = []
    for _ in range(number_of_episodes * NUMBER_OF_TARGETS_IN_ONE_EPISODE):
        targets.append(random_position_of_a_target(random_numbers))
    return numpy.asarray(targets).reshape(number_of_episodes, NUMBER_OF_TARGETS_IN_ONE_EPISODE, -1)


@dataclass(frozen=True)
class ResultOfOneTarget:
    """목표 하나의 결과. '마지막 1초'는 그 목표에 준 4초 가운데 끝의 1초다."""

    number_of_the_episode: int
    number_of_the_target: int
    position_of_the_target: tuple[float, float, float]
    distance_at_the_end_in_meters: float
    is_success: bool
    stayed_inside_for_the_last_second: bool
    largest_distance_in_the_last_second_in_meters: float
    largest_speed_of_a_joint_in_the_last_second: float
    mean_size_of_the_action_in_the_last_second: float


@dataclass
class StepsOfOneTarget:
    """목표 하나에 준 4초 동안 스텝마다 적어 둔 값."""

    distances_in_meters: list[float] = field(default_factory=list)
    largest_speeds_of_a_joint: list[float] = field(default_factory=list)
    sizes_of_the_action: list[float] = field(default_factory=list)


def result_of_one_target(
    steps: StepsOfOneTarget,
    number_of_the_episode: int,
    number_of_the_target: int,
    position_of_the_target: numpy.ndarray,
) -> ResultOfOneTarget:
    """4초 동안 적어 둔 값으로 그 목표의 결과를 만든다."""
    distances_in_the_last_second = steps.distances_in_meters[-CONTROL_STEPS_PER_SECOND:]
    largest_distance_in_the_last_second = max(distances_in_the_last_second)
    distance_at_the_end = steps.distances_in_meters[-1]
    return ResultOfOneTarget(
        number_of_the_episode=number_of_the_episode,
        number_of_the_target=number_of_the_target,
        position_of_the_target=tuple(float(value) for value in position_of_the_target),
        distance_at_the_end_in_meters=distance_at_the_end,
        is_success=distance_at_the_end <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
        stayed_inside_for_the_last_second=largest_distance_in_the_last_second <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
        largest_distance_in_the_last_second_in_meters=largest_distance_in_the_last_second,
        largest_speed_of_a_joint_in_the_last_second=max(steps.largest_speeds_of_a_joint[-CONTROL_STEPS_PER_SECOND:]),
        mean_size_of_the_action_in_the_last_second=float(
            numpy.mean(steps.sizes_of_the_action[-CONTROL_STEPS_PER_SECOND:])
        ),
    )


def run_one_episode_without_noise(
    policy: PolicyOfAnyAlgorithm,
    environment: So101ReachEnvironment,
    targets: numpy.ndarray,
    number_of_the_episode: int,
) -> list[ResultOfOneTarget]:
    """주어진 목표 3개로 한 에피소드를 돌리고, 목표마다의 결과를 돌려준다.

    행동의 크기는 -1에서 1 사이로 자른 행동 5개의 절댓값의 평균이다.
    1이면 모든 관절의 목표를 가장 큰 폭으로 옮긴 것이다.
    """
    observation, _ = environment.reset(options={"positions_of_the_targets": targets})
    results = []
    steps = StepsOfOneTarget()
    episode_is_over = False
    while not episode_is_over:
        action = policy.action_without_noise(observation)
        observation, _, terminated, truncated, information = environment.step(action)
        episode_is_over = terminated or truncated
        steps.distances_in_meters.append(information["distance_in_meters"])
        steps.largest_speeds_of_a_joint.append(information["largest_speed_of_a_joint"])
        action_inside_the_range = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION)
        steps.sizes_of_the_action.append(float(numpy.mean(numpy.abs(action_inside_the_range))))
        if information["time_for_this_target_is_over"]:
            number_of_the_target = information["number_of_the_target"]
            results.append(
                result_of_one_target(steps, number_of_the_episode, number_of_the_target, targets[number_of_the_target])
            )
            steps = StepsOfOneTarget()
    return results


def evaluate_without_noise(
    policy: PolicyOfAnyAlgorithm, environment: So101ReachEnvironment, number_of_episodes: int
) -> list[ResultOfOneTarget]:
    """정해 둔 목표들로 에피소드를 차례로 돌리고, 모든 목표의 결과를 돌려준다."""
    results = []
    all_targets = targets_of_the_evaluation(number_of_episodes)
    for number_of_the_episode in range(number_of_episodes):
        targets = all_targets[number_of_the_episode]
        results.extend(run_one_episode_without_noise(policy, environment, targets, number_of_the_episode))
    return results


@dataclass(frozen=True)
class SummaryOfAnEvaluation:
    """평가한 목표들의 결과를 요약한 값. 거리의 단위는 m이다."""

    number_of_targets: int
    mean_distance: float
    median_distance: float
    high_end_of_the_distance: float
    largest_distance: float
    fraction_of_successes: float
    fraction_that_stayed_inside_for_the_last_second: float
    median_of_the_largest_speed_of_a_joint_in_the_last_second: float
    median_size_of_the_action_in_the_last_second: float


def summary_of(results: list[ResultOfOneTarget]) -> SummaryOfAnEvaluation:
    """마지막 오차의 평균, 가운데값, 95번째 백분위수, 가장 큰 값, 성공한 비율과, 마지막 1초 동안 머문 정도."""
    distances = numpy.array([result.distance_at_the_end_in_meters for result in results])
    successes = numpy.array([result.is_success for result in results])
    stayed = numpy.array([result.stayed_inside_for_the_last_second for result in results])
    speeds = numpy.array([result.largest_speed_of_a_joint_in_the_last_second for result in results])
    sizes_of_the_action = numpy.array([result.mean_size_of_the_action_in_the_last_second for result in results])
    return SummaryOfAnEvaluation(
        number_of_targets=len(results),
        mean_distance=float(numpy.mean(distances)),
        median_distance=float(numpy.median(distances)),
        high_end_of_the_distance=float(numpy.percentile(distances, PERCENT_OF_THE_HIGH_END)),
        largest_distance=float(numpy.max(distances)),
        fraction_of_successes=float(numpy.mean(successes)),
        fraction_that_stayed_inside_for_the_last_second=float(numpy.mean(stayed)),
        median_of_the_largest_speed_of_a_joint_in_the_last_second=float(numpy.median(speeds)),
        median_size_of_the_action_in_the_last_second=float(numpy.median(sizes_of_the_action)),
    )
