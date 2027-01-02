"""학습한 팔 뻗기 정책을 파일로 저장하고, 읽고, 탐색 잡음 없이 평가한다.

학습할 때는 정책이 낸 평균에 잡음을 더한 명령을 쓴다(탐색). 평가할 때는 평균을 그대로 쓴다.
평가의 목표는 시드로 정해 두어서, 언제 평가해도 같은 목표들을 쓴다.
PPO로 학습한 정책과 SAC로 학습한 정책을 같은 방법으로 평가한다.
정책 파일에 적힌 알고리즘의 이름을 보고, 맞는 신경망으로 읽는다.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy
import torch
from arm_shape import MAX_CHECKED_GAP_M, ArmShape
from gap_keeper import GapKeeper
from guard_limits import GuardLimits
from motors_of_the_so101 import TrainingMotors, get_policy_training_motors
from ppo import ActorCriticNetworks, RunningStatistics
from sac import PolicyNetwork
from so101_reach_environment import (
    DEFAULT_TASK,
    NUMBER_OF_TARGETS_IN_ONE_EPISODE,
    OBSERVATION_SIZE,
    REACHING_JOINT_COUNT,
    SUCCESS_THRESHOLD_M,
    ReachTaskSettings,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
    sample_target_position,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND, HIGHEST_ACTION, LOWEST_ACTION

NAME_OF_THE_POLICY_FILE = "policy.pt"
PPO_NAME = "PPO"
SAC_NAME = "SAC"
EVALUATION_TARGET_SEED = 20261223
HIGH_PERCENTILE = 95


class NoiseFreePolicy(Protocol):
    """평가하는 코드가 정책에 필요로 하는 함수 하나: 관측 하나를 받아 탐색 잡음 없는 명령을 돌려준다."""

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 잡음 없는 명령을 돌려준다."""


@dataclass
class ReachPolicy:
    """PPO로 학습하는 정책. 액터와 크리틱, 그리고 관측의 크기를 맞추는 데 쓰는 평균과 분산."""

    networks: ActorCriticNetworks
    observation_statistics: RunningStatistics

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 정책이 낸 명령의 평균을 그대로 돌려준다."""
        normalized_observation = self.observation_statistics.normalize(observation)
        observations = torch.as_tensor(normalized_observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action_mean = self.networks.predict_action_mean(observations)
        return action_mean.squeeze(0).numpy()


@dataclass
class SacReachPolicy:
    """SAC로 학습하는 정책의 신경망. 관측은 크기를 맞추지 않고 그대로 넣는다."""

    network: PolicyNetwork

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """관측 하나를 받아, 평균에 tanh를 적용한 명령을 돌려준다. 신경망이 GPU에 있으면 GPU에서 계산한다."""
        device = next(self.network.parameters()).device
        observations = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            actions = self.network.predict_actions_without_noise(observations)
        return actions.squeeze(0).cpu().numpy()


def make_reach_policy(observation_size: int = OBSERVATION_SIZE) -> ReachPolicy:
    """아직 학습하지 않은 PPO의 정책을 만든다. 과제의 설정에 따라 관측에 들어 있는 값의 수가 다를 수 있다."""
    networks = ActorCriticNetworks(observation_size, REACHING_JOINT_COUNT)
    return ReachPolicy(networks, RunningStatistics((observation_size,)))


def make_sac_reach_policy() -> SacReachPolicy:
    """아직 학습하지 않은 SAC의 정책을 만든다."""
    return SacReachPolicy(PolicyNetwork(OBSERVATION_SIZE, REACHING_JOINT_COUNT))


def save_policy(policy: ReachPolicy, policy_file: Path, training_facts: dict[str, object]) -> None:
    """신경망의 가중치, 관측의 평균과 분산, 학습 기록(스텝 수, 시드 등)을 파일 하나에 저장한다."""
    contents = {
        "networks": policy.networks.state_dict(),
        "observation_mean": torch.as_tensor(policy.observation_statistics.mean),
        "observation_variance": torch.as_tensor(policy.observation_statistics.variance),
        "observation_count": float(policy.observation_statistics.count),
        "training_facts": training_facts,
    }
    torch.save(contents, policy_file)


def save_sac_policy(policy: SacReachPolicy, policy_file: Path, training_facts: dict[str, object]) -> None:
    """SAC 정책 신경망의 가중치(CPU로 옮긴 것)와 학습 기록을 파일 하나에 저장한다."""
    cpu_weights = {}
    for name, weights in policy.network.state_dict().items():
        cpu_weights[name] = weights.cpu()
    contents = {"policy_network": cpu_weights, "training_facts": training_facts}
    torch.save(contents, policy_file)


def load_the_policy(policy_file: Path) -> tuple[NoiseFreePolicy, dict[str, object]]:
    """저장해 둔 정책을 읽는다. 정책과 학습 기록을 돌려준다.

    학습 기록에 적힌 알고리즘이 SAC이면 SAC의 정책으로 읽고, 아니면(이름이 없는 파일도) PPO의 정책으로 읽는다.
    """
    contents = torch.load(policy_file, map_location="cpu", weights_only=True)
    training_facts = contents["training_facts"]
    if training_facts.get("algorithm", PPO_NAME) == SAC_NAME:
        sac_policy = make_sac_reach_policy()
        sac_policy.network.load_state_dict(contents["policy_network"])
        return sac_policy, training_facts
    observation_mean = contents["observation_mean"].numpy()
    policy = make_reach_policy(len(observation_mean))
    policy.networks.load_state_dict(contents["networks"])
    policy.observation_statistics.mean = observation_mean
    policy.observation_statistics.variance = contents["observation_variance"].numpy()
    policy.observation_statistics.count = contents["observation_count"]
    return policy, contents["training_facts"]


def make_reach_environment(settings: ReachTaskSettings, motors: TrainingMotors) -> So101ReachEnvironment:
    """과제의 설정과 모터로 환경을 만든다. 틈을 지키는 설정이면 안전 장치의 그 부분도 만들어 넣는다.

    안전 장치는 무게 때문에 처지는 각도를 모터의 중심값에 있는 버티는 힘(강성)으로 계산한다. 무작위로 바뀐 팔의 값은
    모른다. 실제 팔에서도 마찬가지다. 팔에서 실행할 때와 다른 점이 하나 있다. 지금 속도로 더 움직인 자세까지 확인하는
    기능(look_ahead_steps)은 이 정책들을 학습한 뒤에 추가했다. 학습을 똑같이 다시 할 수 있게, 여기서는 끈다.
    """
    gap_keeper = None
    if settings.is_gap_keeping_enabled:
        shape = ArmShape(MAX_CHECKED_GAP_M, motors.center.stiffness)
        gap_keeper = GapKeeper(GuardLimits(look_ahead_steps=0), shape)
    model = build_the_model_of_the_reach_environment()
    return So101ReachEnvironment(model, settings=settings, motors=motors, gap_keeper=gap_keeper)


def environment_for_the_policy_of(
    training_facts: dict[str, object], motors: TrainingMotors | None = None
) -> So101ReachEnvironment:
    """정책을 실행해 볼 환경. 명령의 뜻과 관측이 학습할 때와 같아야 하므로, 학습 기록에 적힌 과제의 설정으로 만든다.

    과제의 설정이 적혀 있지 않은 정책(설정값을 만들기 전에 학습한 것)은 기본 과제로 학습한 것이다.
    motors를 주지 않으면 정책을 학습한 팔의 모터 값으로 실행한다.
    """
    settings = dataclasses.replace(DEFAULT_TASK, **training_facts.get("task", {}))
    if motors is None:
        motors = get_policy_training_motors(training_facts)
    return make_reach_environment(settings, motors)


def make_environment_for_other_arm(
    training_facts: dict[str, object], motors: TrainingMotors, *, joints_are_measured: bool
) -> So101ReachEnvironment:
    """정책이 학습한 과제 그대로, 팔의 모터 값과 관절의 값을 측정하는 방법만 바꾼 환경. 학습한 팔과 다른 팔에서 평가할
    때 쓴다."""
    task = dict(training_facts.get("task", {}))
    task["is_joint_measurement_realistic"] = joints_are_measured
    return environment_for_the_policy_of(training_facts | {"task": task}, motors)


def targets_of_the_evaluation(episode_count: int) -> numpy.ndarray:
    """평가에 쓰는 목표들. 형태(shape)는 (에피소드의 수, 3, 3)이고, 같은 수를 주면 항상 같은 목표들이 나온다."""
    random_generator = numpy.random.default_rng(EVALUATION_TARGET_SEED)
    targets = []
    for _ in range(episode_count * NUMBER_OF_TARGETS_IN_ONE_EPISODE):
        targets.append(sample_target_position(random_generator))
    return numpy.asarray(targets).reshape(episode_count, NUMBER_OF_TARGETS_IN_ONE_EPISODE, -1)


@dataclass(frozen=True)
class ResultOfOneTarget:
    """목표 하나의 결과. '마지막 1초'는 그 목표에 준 4초 가운데 마지막 1초다."""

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
class TargetStepRecord:
    """목표 하나를 따라가는 4초 동안 스텝마다 저장한 값."""

    distances_m: list[float] = field(default_factory=list)
    max_joint_speeds_radps: list[float] = field(default_factory=list)
    action_sizes: list[float] = field(default_factory=list)


def make_target_result(
    steps: TargetStepRecord,
    episode_index: int,
    target_index: int,
    target_position: numpy.ndarray,
) -> ResultOfOneTarget:
    """4초 동안 저장한 값으로 그 목표의 결과를 만든다."""
    last_second_distances_m = steps.distances_m[-CONTROL_STEPS_PER_SECOND:]
    max_last_second_distance_m = max(last_second_distances_m)
    final_distance = steps.distances_m[-1]
    return ResultOfOneTarget(
        number_of_the_episode=episode_index,
        number_of_the_target=target_index,
        position_of_the_target=tuple(float(value) for value in target_position),
        distance_at_the_end_in_meters=final_distance,
        is_success=final_distance <= SUCCESS_THRESHOLD_M,
        stayed_inside_for_the_last_second=max_last_second_distance_m <= SUCCESS_THRESHOLD_M,
        largest_distance_in_the_last_second_in_meters=max_last_second_distance_m,
        largest_speed_of_a_joint_in_the_last_second=max(steps.max_joint_speeds_radps[-CONTROL_STEPS_PER_SECOND:]),
        mean_size_of_the_action_in_the_last_second=float(numpy.mean(steps.action_sizes[-CONTROL_STEPS_PER_SECOND:])),
    )


def run_episode_without_noise(
    policy: NoiseFreePolicy,
    environment: So101ReachEnvironment,
    targets: numpy.ndarray,
    episode_index: int,
) -> list[ResultOfOneTarget]:
    """주어진 목표 3개로 한 에피소드를 실행하고, 목표마다의 결과를 돌려준다.

    명령의 크기는 -1에서 1 사이로 제한한 명령 5개의 절댓값의 평균이다.
    1이면 모든 관절의 목표를 최대 폭으로 옮긴 것이다.
    """
    observation, _ = environment.reset(options={"positions_of_the_targets": targets})
    results = []
    steps = TargetStepRecord()
    is_episode_over = False
    while not is_episode_over:
        action = policy.action_without_noise(observation)
        observation, _, terminated, truncated, information = environment.step(action)
        is_episode_over = terminated or truncated
        steps.distances_m.append(information["distance_m"])
        steps.max_joint_speeds_radps.append(information["max_joint_speed_radps"])
        clipped_action = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION)
        steps.action_sizes.append(float(numpy.mean(numpy.abs(clipped_action))))
        if information["time_for_this_target_is_over"]:
            target_index = information["target_index"]
            results.append(make_target_result(steps, episode_index, target_index, targets[target_index]))
            steps = TargetStepRecord()
    return results


def evaluate_without_noise(
    policy: NoiseFreePolicy, environment: So101ReachEnvironment, episode_count: int
) -> list[ResultOfOneTarget]:
    """미리 정한 목표들로 에피소드를 순서대로 실행하고, 모든 목표의 결과를 돌려준다."""
    results = []
    all_targets = targets_of_the_evaluation(episode_count)
    for episode_index in range(episode_count):
        targets = all_targets[episode_index]
        results.extend(run_episode_without_noise(policy, environment, targets, episode_index))
    return results


@dataclass(frozen=True)
class EvaluationSummary:
    """평가한 목표들의 결과를 요약한 값. 거리의 단위는 m이다."""

    target_count: int
    mean_distance_m: float
    median_distance_m: float
    high_percentile_distance_m: float
    max_distance_m: float
    success_rate: float
    stayed_fraction: float
    median_max_last_second_joint_speed_radps: float
    median_last_second_action_size: float


def summarize_results(results: list[ResultOfOneTarget]) -> EvaluationSummary:
    """마지막 오차의 평균, 중앙값, 95번째 백분위수, 최댓값, 성공률과, 마지막 1초 동안 기준 안에 머문 비율."""
    distances = numpy.array([result.distance_at_the_end_in_meters for result in results])
    successes = numpy.array([result.is_success for result in results])
    stayed = numpy.array([result.stayed_inside_for_the_last_second for result in results])
    speeds = numpy.array([result.largest_speed_of_a_joint_in_the_last_second for result in results])
    action_sizes = numpy.array([result.mean_size_of_the_action_in_the_last_second for result in results])
    return EvaluationSummary(
        target_count=len(results),
        mean_distance_m=float(numpy.mean(distances)),
        median_distance_m=float(numpy.median(distances)),
        high_percentile_distance_m=float(numpy.percentile(distances, HIGH_PERCENTILE)),
        max_distance_m=float(numpy.max(distances)),
        success_rate=float(numpy.mean(successes)),
        stayed_fraction=float(numpy.mean(stayed)),
        median_max_last_second_joint_speed_radps=float(numpy.median(speeds)),
        median_last_second_action_size=float(numpy.median(action_sizes)),
    )
