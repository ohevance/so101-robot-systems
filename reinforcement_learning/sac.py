"""SAC(Soft Actor-Critic)의 계산: 정책과 행동 가치의 신경망, 경험을 저장하는 버퍼, 업데이트.

SAC는 저장해 둔 경험을 여러 번 다시 쓰고(off-policy), 보상과 함께 명령의 다양함(엔트로피)도 크게 하도록 학습한다.
설정값과 계산의 순서는 CleanRL의 sac_continuous_action.py를 따랐다.

- 정책: 관측을 받아 명령의 평균과 표준편차를 낸다. 거기서 무작위로 고른 값에 tanh를 적용해 -1에서 1 사이의 명령으로
  만든다.
- 행동 가치(Q): 관측과 명령을 받아, 그 명령을 한 뒤에 받을 것(보상과 엔트로피)을 예측한다. 신경망 2개를 두고 작은 값을
  쓴다.
- 목표 신경망: 행동 가치 신경망을 천천히 따라가는 사본이다. 학습의 목푯값을 계산할 때 쓴다.
- 엔트로피 계수: 보상에 비해 엔트로피를 얼마나 중요하게 볼지 정하는 값이다. 정책의 엔트로피가 정해진 값 근처에 있도록
  학습하면서 조절한다.
"""

import copy
import math
from dataclasses import dataclass

import numpy
import torch

HIDDEN_UNIT_COUNT = 256
MIN_LOG_STANDARD_DEVIATION = -5.0
MAX_LOG_STANDARD_DEVIATION = 2.0
# 로그 안의 값이 0이 되지 않게 더하는 작은 수(tanh의 값이 -1이나 1에 아주 가까우면 1 - tanh²이 0이 된다).
LOG_EPSILON = 1e-6
INITIAL_LOG_ENTROPY_COEFFICIENT = 0.0


@dataclass(frozen=True)
class SacSettings:
    """SAC의 설정값. CleanRL의 sac_continuous_action.py의 기본값이다.

    마지막 2개(학습률을 줄이는 것, 엔트로피 계수를 고정하는 것)는 기본값에서는 쓰지 않는다. 설정을 바꿔 비교할 때
    쓴다.
    """

    discount: float = 0.99
    # 목표 신경망을 한 번에 옮기는 비율(논문의 tau).
    target_update_rate: float = 0.005
    batch_size: int = 256
    replay_buffer_size: int = 1_000_000
    # 처음 이만큼의 스텝은 무작위로 고른 명령으로 경험만 모으고, 그 뒤부터 스텝마다 업데이트한다.
    warmup_step_count: int = 5_000
    policy_learning_rate: float = 3e-4
    action_value_learning_rate: float = 1e-3
    # 정책은 이 수의 스텝마다 한 번에 몰아서 업데이트한다(이 횟수만큼 반복한다).
    policy_update_interval: int = 2
    # 학습률 3개를 학습하는 동안 선형으로 줄여 마지막에 0이 되게 할지(PPO와 같은 방법이다).
    are_learning_rates_annealed: bool = False
    # 엔트로피 계수를 이 값으로 고정한다. None이면 학습하면서 조절한다.
    fixed_entropy_coefficient: float | None = None


class PolicyNetwork(torch.nn.Module):
    """관측을 받아 명령의 평균과 표준편차의 로그를 낸다. 은닉층은 256개씩 2개이고 ReLU를 쓴다."""

    def __init__(self, observation_size: int, action_size: int) -> None:
        super().__init__()
        self.hidden_layers = torch.nn.Sequential(
            torch.nn.Linear(observation_size, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_UNIT_COUNT, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
        )
        self.mean_layer = torch.nn.Linear(HIDDEN_UNIT_COUNT, action_size)
        self.log_standard_deviation_layer = torch.nn.Linear(HIDDEN_UNIT_COUNT, action_size)

    def predict_mean_and_log_standard_deviation(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tanh를 적용하기 전의 평균과, 표준편차의 로그. 로그는 -5에서 2 사이의 값이 되게 한다."""
        hidden_values = self.hidden_layers(observations)
        mean = self.mean_layer(hidden_values)
        squashed_value = torch.tanh(self.log_standard_deviation_layer(hidden_values))
        log_deviation_range = MAX_LOG_STANDARD_DEVIATION - MIN_LOG_STANDARD_DEVIATION
        log_standard_deviation = MIN_LOG_STANDARD_DEVIATION + 0.5 * log_deviation_range * (squashed_value + 1.0)
        return mean, log_standard_deviation

    def sample_actions(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """잡음을 넣어 무작위로 고른 명령과, 그 명령이 선택될 확률의 로그(명령 값마다의 로그를 더한 것)를 돌려준다.

        무작위로 고른 값은 평균 + 표준편차 x 잡음이므로, 명령에서 평균과 표준편차까지 기울기를 계산할 수 있다.
        tanh를 적용하면 확률의 밀도가 바뀌므로, 바뀐 만큼(로그(1 - tanh²))을 확률의 로그에서 뺀다.
        """
        mean, log_standard_deviation = self.predict_mean_and_log_standard_deviation(observations)
        distribution = torch.distributions.Normal(mean, torch.exp(log_standard_deviation))
        unsquashed_actions = distribution.rsample()
        actions = torch.tanh(unsquashed_actions)
        log_probabilities = distribution.log_prob(unsquashed_actions)
        log_probabilities = log_probabilities - torch.log(1.0 - actions.pow(2) + LOG_EPSILON)
        return actions, log_probabilities.sum(dim=1, keepdim=True)

    def predict_actions_without_noise(self, observations: torch.Tensor) -> torch.Tensor:
        """잡음 없이, 평균에 tanh를 적용한 명령."""
        mean, _ = self.predict_mean_and_log_standard_deviation(observations)
        return torch.tanh(mean)


class ActionValueNetwork(torch.nn.Module):
    """관측과 명령을 받아 행동 가치(Q) 하나를 낸다. 은닉층은 256개씩 2개이고 ReLU를 쓴다."""

    def __init__(self, observation_size: int, action_size: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(observation_size + action_size, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_UNIT_COUNT, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_UNIT_COUNT, 1),
        )

    def predict_value(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat([observations, actions], dim=1))


class SacNetworks:
    """SAC가 학습하는 것 모두: 정책, 행동 가치 신경망 2개, 그 2개의 목표 신경망, 엔트로피 계수의 로그."""

    def __init__(self, observation_size: int, action_size: int, device: torch.device) -> None:
        self.policy = PolicyNetwork(observation_size, action_size).to(device)
        self.first_action_value = ActionValueNetwork(observation_size, action_size).to(device)
        self.second_action_value = ActionValueNetwork(observation_size, action_size).to(device)
        self.first_target = copy.deepcopy(self.first_action_value)
        self.second_target = copy.deepcopy(self.second_action_value)
        self.log_entropy_coefficient = torch.full(
            (1,), INITIAL_LOG_ENTROPY_COEFFICIENT, requires_grad=True, device=device
        )
        # 정책의 엔트로피를 이 값 근처로 유지한다. 명령 값의 수에 음의 부호를 붙인 값이다(명령 5개면 -5).
        self.target_entropy = -float(action_size)

    def get_entropy_coefficient(self) -> torch.Tensor:
        """엔트로피 계수(논문의 alpha). 기울기를 계산하지 않는 값이다."""
        return torch.exp(self.log_entropy_coefficient.detach())


@dataclass
class SacOptimizers:
    """3가지를 따로 업데이트한다: 행동 가치 신경망 2개(함께), 정책, 엔트로피 계수."""

    action_value_optimizer: torch.optim.Adam
    policy_optimizer: torch.optim.Adam
    entropy_coefficient_optimizer: torch.optim.Adam


def make_optimizers(networks: SacNetworks, settings: SacSettings) -> SacOptimizers:
    action_value_parameters = [
        *networks.first_action_value.parameters(),
        *networks.second_action_value.parameters(),
    ]
    return SacOptimizers(
        action_value_optimizer=torch.optim.Adam(action_value_parameters, lr=settings.action_value_learning_rate),
        policy_optimizer=torch.optim.Adam(networks.policy.parameters(), lr=settings.policy_learning_rate),
        entropy_coefficient_optimizer=torch.optim.Adam(
            [networks.log_entropy_coefficient], lr=settings.action_value_learning_rate
        ),
    )


def set_learning_rates(optimizers: SacOptimizers, settings: SacSettings, learning_rate_fraction: float) -> None:
    """학습률 3개를 설정값의 fraction배로 바꾼다."""
    optimizers_and_learning_rates = (
        (optimizers.action_value_optimizer, settings.action_value_learning_rate),
        (optimizers.policy_optimizer, settings.policy_learning_rate),
        (optimizers.entropy_coefficient_optimizer, settings.action_value_learning_rate),
    )
    for optimizer, learning_rate in optimizers_and_learning_rates:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * learning_rate_fraction


def fix_entropy_coefficient(networks: SacNetworks, value: float) -> None:
    """엔트로피 계수를 주어진 값으로 정한다. 고정하는 설정이면 update_networks가 이 값을 바꾸지 않는다."""
    with torch.no_grad():
        networks.log_entropy_coefficient.fill_(math.log(value))


@dataclass
class ReplayBatch:
    """저장된 경험에서 무작위로 고른 미니배치. 형태(shape)는 (미니배치의 크기, 값의 수)이고, 보상과 끝났는지는
    (미니배치의 크기,)다."""

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    is_terminated: torch.Tensor


class ReplayBuffer:
    """경험을 저장하는 버퍼. 가득 차면 가장 오래된 것부터 덮어쓴다.

    is_terminated는 과제가 끝나서 끝난 것(terminated)이다. 시간이 다 되어 끝난 것(truncated)은 여기에 넣지 않는다.
    시간이 다 된 스텝은 그 뒤에도 보상을 계속 받았을 것이므로, 다음 관측의 가치를 그대로 더해 목푯값을 만든다.
    """

    def __init__(self, capacity: int, observation_size: int, action_size: int) -> None:
        self.observations = numpy.zeros((capacity, observation_size), dtype=numpy.float32)
        self.actions = numpy.zeros((capacity, action_size), dtype=numpy.float32)
        self.rewards = numpy.zeros(capacity, dtype=numpy.float32)
        self.next_observations = numpy.zeros((capacity, observation_size), dtype=numpy.float32)
        self.is_terminated = numpy.zeros(capacity, dtype=numpy.float32)
        self.capacity = capacity
        self.stored_step_count = 0
        self.next_index = 0

    def add(
        self,
        observation: numpy.ndarray,
        action: numpy.ndarray,
        reward: float,
        next_observation: numpy.ndarray,
        *,
        is_terminated: bool,
    ) -> None:
        buffer_index = self.next_index
        self.observations[buffer_index] = observation
        self.actions[buffer_index] = action
        self.rewards[buffer_index] = reward
        self.next_observations[buffer_index] = next_observation
        self.is_terminated[buffer_index] = float(is_terminated)
        self.next_index = (buffer_index + 1) % self.capacity
        self.stored_step_count = min(self.stored_step_count + 1, self.capacity)

    def sample_batch(
        self, batch_size: int, random_generator: numpy.random.Generator, device: torch.device
    ) -> ReplayBatch:
        """저장된 스텝에서 같은 확률로 무작위로 고른 미니배치(같은 스텝이 여러 번 나올 수 있다)."""
        buffer_indices = random_generator.integers(0, self.stored_step_count, size=batch_size)
        return ReplayBatch(
            observations=torch.as_tensor(self.observations[buffer_indices], device=device),
            actions=torch.as_tensor(self.actions[buffer_indices], device=device),
            rewards=torch.as_tensor(self.rewards[buffer_indices], device=device),
            next_observations=torch.as_tensor(self.next_observations[buffer_indices], device=device),
            is_terminated=torch.as_tensor(self.is_terminated[buffer_indices], device=device),
        )


def compute_action_value_targets(networks: SacNetworks, batch: ReplayBatch, settings: SacSettings) -> torch.Tensor:
    """행동 가치의 학습 목푯값. 형태(shape)는 (미니배치의 크기,)다.

    보상 + 할인율 x (다음 관측에서 지금 정책이 고른 명령의 가치 - 엔트로피 계수 x 그 명령의 확률의 로그).
    명령의 가치는 목표 신경망 2개 가운데 작은 값을 쓴다(가치를 실제보다 크게 예측하는 것을 줄인다).
    과제가 끝난 스텝은 그 뒤가 없으므로 보상만 남는다.
    """
    with torch.no_grad():
        next_actions, next_log_probabilities = networks.policy.sample_actions(batch.next_observations)
        first_value = networks.first_target.predict_value(batch.next_observations, next_actions)
        second_value = networks.second_target.predict_value(batch.next_observations, next_actions)
        next_value = torch.min(first_value, second_value) - networks.get_entropy_coefficient() * next_log_probabilities
        continuation_mask = 1.0 - batch.is_terminated
        return batch.rewards + continuation_mask * settings.discount * next_value.squeeze(1)


def update_action_values(
    networks: SacNetworks, optimizers: SacOptimizers, batch: ReplayBatch, settings: SacSettings
) -> tuple[float, float]:
    """행동 가치 신경망 2개를 목푯값에 가까워지게 한 번 업데이트한다. 손실(2개의 합)과, 첫 번째 신경망이 낸 가치의
    평균을 돌려준다."""
    targets = compute_action_value_targets(networks, batch, settings)
    first_values = networks.first_action_value.predict_value(batch.observations, batch.actions).squeeze(1)
    second_values = networks.second_action_value.predict_value(batch.observations, batch.actions).squeeze(1)
    first_loss = torch.nn.functional.mse_loss(first_values, targets)
    second_loss = torch.nn.functional.mse_loss(second_values, targets)
    loss = first_loss + second_loss
    optimizers.action_value_optimizer.zero_grad()
    loss.backward()
    optimizers.action_value_optimizer.step()
    return float(loss.detach()), float(first_values.detach().mean())


def update_policy(networks: SacNetworks, optimizers: SacOptimizers, batch: ReplayBatch) -> float:
    """정책을 한 번 업데이트한다. 가치가 큰 명령을 내면서 엔트로피도 크게 하는 방향이다."""
    actions, log_probabilities = networks.policy.sample_actions(batch.observations)
    first_values = networks.first_action_value.predict_value(batch.observations, actions)
    second_values = networks.second_action_value.predict_value(batch.observations, actions)
    min_values = torch.min(first_values, second_values)
    loss = (networks.get_entropy_coefficient() * log_probabilities - min_values).mean()
    optimizers.policy_optimizer.zero_grad()
    loss.backward()
    optimizers.policy_optimizer.step()
    return float(loss.detach())


def update_entropy_coefficient(
    networks: SacNetworks, optimizers: SacOptimizers, batch: ReplayBatch, settings: SacSettings
) -> float:
    """엔트로피 계수를 한 번 업데이트하고, 정책의 엔트로피를 추정한 값(확률의 로그의 평균에 음의 부호)을 돌려준다.

    엔트로피가 정해진 값보다 작으면 계수가 커지고(엔트로피를 더 중요하게 본다), 크면 작아진다.
    계수를 고정하는 설정이면 업데이트하지 않고 엔트로피를 추정한 값만 돌려준다.
    """
    with torch.no_grad():
        _, log_probabilities = networks.policy.sample_actions(batch.observations)
    if settings.fixed_entropy_coefficient is not None:
        return float(-log_probabilities.mean())
    entropy_coefficient = torch.exp(networks.log_entropy_coefficient)
    loss = (-entropy_coefficient * (log_probabilities + networks.target_entropy)).mean()
    optimizers.entropy_coefficient_optimizer.zero_grad()
    loss.backward()
    optimizers.entropy_coefficient_optimizer.step()
    return float(-log_probabilities.mean())


def update_target_networks(networks: SacNetworks, settings: SacSettings) -> None:
    """목표 신경망의 가중치를 학습하는 신경망 쪽으로 조금(0.5%) 옮긴다."""
    update_rate = settings.target_update_rate
    network_pairs = (
        (networks.first_action_value, networks.first_target),
        (networks.second_action_value, networks.second_target),
    )
    with torch.no_grad():
        for online_network, target_network in network_pairs:
            weight_pairs = zip(online_network.parameters(), target_network.parameters(), strict=True)
            for online_weights, target_weights in weight_pairs:
                target_weights.mul_(1.0 - update_rate)
                target_weights.add_(online_weights, alpha=update_rate)


@dataclass
class UpdateResult:
    """업데이트 한 번에서 나온 숫자. 학습이 잘 진행되는지 확인하려고 표에 적는다."""

    action_value_loss: float
    mean_action_value: float
    policy_loss: float
    policy_entropy: float
    entropy_coefficient: float


def update_networks(
    networks: SacNetworks,
    optimizers: SacOptimizers,
    batch: ReplayBatch,
    settings: SacSettings,
    step_number: int,
    previous_result: UpdateResult,
) -> UpdateResult:
    """환경을 한 스텝 실행한 뒤에 하는 업데이트 한 번.

    행동 가치는 매번 업데이트한다. 정책과 엔트로피 계수는 2스텝마다 두 번씩 몰아서 업데이트한다(같은 미니배치로).
    목표 신경망은 매번 조금 옮긴다. 정책을 업데이트하지 않은 스텝은 정책의 숫자를 직전 값 그대로 둔다.
    """
    action_value_loss, mean_action_value = update_action_values(networks, optimizers, batch, settings)
    policy_loss = previous_result.policy_loss
    policy_entropy = previous_result.policy_entropy
    if step_number % settings.policy_update_interval == 0:
        for _ in range(settings.policy_update_interval):
            policy_loss = update_policy(networks, optimizers, batch)
            policy_entropy = update_entropy_coefficient(networks, optimizers, batch, settings)
    update_target_networks(networks, settings)
    return UpdateResult(
        action_value_loss=action_value_loss,
        mean_action_value=mean_action_value,
        policy_loss=policy_loss,
        policy_entropy=policy_entropy,
        entropy_coefficient=float(networks.get_entropy_coefficient()),
    )
