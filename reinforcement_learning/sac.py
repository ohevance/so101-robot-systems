"""SAC(Soft Actor-Critic)의 계산: 정책과 행동 가치의 신경망, 경험을 모아 두는 곳, 갱신.

SAC는 모아 둔 경험을 여러 번 다시 쓰고(off-policy), 보상에 더해 행동의 다양함(엔트로피)도 크게 하려고 한다.
값과 계산의 순서는 CleanRL의 sac_continuous_action.py를 따랐다.

- 정책: 관측을 받아 행동의 평균과 표준편차를 낸다. 거기서 뽑은 값을 tanh로 눌러 -1에서 1 사이의 행동으로 만든다.
- 행동 가치(Q): 관측과 행동을 받아, 그 행동을 한 뒤로 받을 것(보상과 엔트로피)의 예측을 낸다. 둘을 두고 작은 쪽을 쓴다.
- 목표 신경망: 행동 가치 신경망을 천천히 따라가는 사본이다. 학습의 목표값을 계산할 때 쓴다.
- 엔트로피 계수: 보상과 엔트로피의 비중이다. 정책의 엔트로피가 정해 둔 값 근처에 있도록 학습하면서 맞춘다.
"""

import copy
import math
from dataclasses import dataclass

import numpy
import torch

NUMBER_OF_HIDDEN_UNITS = 256
LOWEST_LOGARITHM_OF_THE_STANDARD_DEVIATION = -5.0
HIGHEST_LOGARITHM_OF_THE_STANDARD_DEVIATION = 2.0
# 로그 안의 값이 0이 되지 않게 더하는 작은 수(tanh가 -1이나 1에 붙으면 1 - tanh²이 0이 된다).
SMALL_NUMBER_INSIDE_THE_LOGARITHM = 1e-6
FIRST_LOGARITHM_OF_THE_ENTROPY_COEFFICIENT = 0.0


@dataclass(frozen=True)
class SettingsOfSac:
    """SAC의 값. CleanRL의 sac_continuous_action.py의 기본값이다.

    마지막 둘(학습률을 줄이는 것, 엔트로피 계수를 고정하는 것)은 기본값에서는 쓰지 않는다. 값을 바꿔 견줄 때 쓴다.
    """

    discount: float = 0.99
    # 목표 신경망을 한 번에 옮기는 비율(논문의 tau).
    step_of_the_target_networks: float = 0.005
    size_of_a_batch: int = 256
    size_of_the_memory: int = 1_000_000
    # 처음 이만큼의 스텝은 고르게 뽑은 행동으로 경험만 모으고, 그 뒤부터 스텝마다 갱신한다.
    steps_before_the_updates: int = 5_000
    learning_rate_of_the_policy: float = 3e-4
    learning_rate_of_the_action_values: float = 1e-3
    # 정책은 이만큼의 스텝마다 몰아서 고친다(고칠 때 이 횟수만큼 고친다).
    steps_between_updates_of_the_policy: int = 2
    # 학습률 셋을 학습하는 동안 곧게 줄여 끝에 0이 되게 할 것인가(PPO가 하는 것과 같다).
    learning_rates_go_down_to_zero: bool = False
    # 엔트로피 계수를 이 값에 고정한다. None이면 학습하면서 맞춘다.
    fixed_entropy_coefficient: float | None = None


class PolicyNetwork(torch.nn.Module):
    """관측을 받아 행동의 평균과 표준편차의 로그를 낸다. 은닉층은 256개씩 둘이고 ReLU를 쓴다."""

    def __init__(self, number_of_observed_values: int, number_of_action_values: int) -> None:
        super().__init__()
        self.hidden_layers = torch.nn.Sequential(
            torch.nn.Linear(number_of_observed_values, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
            torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
        )
        self.layer_of_the_mean = torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, number_of_action_values)
        self.layer_of_the_logarithm = torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, number_of_action_values)

    def mean_and_logarithm_of_the_standard_deviation(
        self, observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """tanh로 누르기 전의 평균과, 표준편차의 로그. 로그는 -5에서 2 사이에 들어오게 한다."""
        hidden_values = self.hidden_layers(observations)
        mean = self.layer_of_the_mean(hidden_values)
        value_between_minus_one_and_one = torch.tanh(self.layer_of_the_logarithm(hidden_values))
        width = HIGHEST_LOGARITHM_OF_THE_STANDARD_DEVIATION - LOWEST_LOGARITHM_OF_THE_STANDARD_DEVIATION
        logarithm = LOWEST_LOGARITHM_OF_THE_STANDARD_DEVIATION + 0.5 * width * (value_between_minus_one_and_one + 1.0)
        return mean, logarithm

    def sampled_actions(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """잡음을 넣어 뽑은 행동과, 그 행동이 뽑힐 확률의 로그(행동 값마다의 로그를 더한 것)를 돌려준다.

        뽑은 값은 평균 + 표준편차 x 잡음의 꼴이라, 행동에서 평균과 표준편차까지 기울기가 이어진다.
        tanh로 누르면 확률의 밀도가 바뀌므로, 그만큼(로그(1 - tanh²))을 확률의 로그에서 뺀다.
        """
        mean, logarithm = self.mean_and_logarithm_of_the_standard_deviation(observations)
        distribution = torch.distributions.Normal(mean, torch.exp(logarithm))
        values_before_the_squash = distribution.rsample()
        actions = torch.tanh(values_before_the_squash)
        logarithms_of_the_probabilities = distribution.log_prob(values_before_the_squash)
        logarithms_of_the_probabilities = logarithms_of_the_probabilities - torch.log(
            1.0 - actions.pow(2) + SMALL_NUMBER_INSIDE_THE_LOGARITHM
        )
        return actions, logarithms_of_the_probabilities.sum(dim=1, keepdim=True)

    def actions_without_noise(self, observations: torch.Tensor) -> torch.Tensor:
        """잡음 없이, 평균을 tanh로 누른 행동."""
        mean, _ = self.mean_and_logarithm_of_the_standard_deviation(observations)
        return torch.tanh(mean)


class ActionValueNetwork(torch.nn.Module):
    """관측과 행동을 받아 행동 가치(Q) 하나를 낸다. 은닉층은 256개씩 둘이고 ReLU를 쓴다."""

    def __init__(self, number_of_observed_values: int, number_of_action_values: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(number_of_observed_values + number_of_action_values, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
            torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
            torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, 1),
        )

    def value_of(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat([observations, actions], dim=1))


class NetworksOfSac:
    """SAC가 학습하는 것 모두: 정책, 행동 가치 둘, 그 둘의 목표 신경망, 엔트로피 계수의 로그."""

    def __init__(self, number_of_observed_values: int, number_of_action_values: int, device: torch.device) -> None:
        self.policy = PolicyNetwork(number_of_observed_values, number_of_action_values).to(device)
        self.first_action_value = ActionValueNetwork(number_of_observed_values, number_of_action_values).to(device)
        self.second_action_value = ActionValueNetwork(number_of_observed_values, number_of_action_values).to(device)
        self.first_target = copy.deepcopy(self.first_action_value)
        self.second_target = copy.deepcopy(self.second_action_value)
        self.logarithm_of_the_entropy_coefficient = torch.full(
            (1,), FIRST_LOGARITHM_OF_THE_ENTROPY_COEFFICIENT, requires_grad=True, device=device
        )
        # 정책의 엔트로피를 이 값 근처에 두려고 한다. 행동 값의 수에 음의 부호를 붙인 값이다(행동 5개면 -5).
        self.target_entropy = -float(number_of_action_values)

    def entropy_coefficient(self) -> torch.Tensor:
        """엔트로피 계수(논문의 alpha). 기울기가 이어지지 않는 값이다."""
        return torch.exp(self.logarithm_of_the_entropy_coefficient.detach())


@dataclass
class OptimizersOfSac:
    """세 가지를 따로 고친다: 행동 가치 둘(함께), 정책, 엔트로피 계수."""

    of_the_action_values: torch.optim.Adam
    of_the_policy: torch.optim.Adam
    of_the_entropy_coefficient: torch.optim.Adam


def optimizers_for(networks: NetworksOfSac, settings: SettingsOfSac) -> OptimizersOfSac:
    weights_of_the_action_values = [
        *networks.first_action_value.parameters(),
        *networks.second_action_value.parameters(),
    ]
    return OptimizersOfSac(
        of_the_action_values=torch.optim.Adam(
            weights_of_the_action_values, lr=settings.learning_rate_of_the_action_values
        ),
        of_the_policy=torch.optim.Adam(networks.policy.parameters(), lr=settings.learning_rate_of_the_policy),
        of_the_entropy_coefficient=torch.optim.Adam(
            [networks.logarithm_of_the_entropy_coefficient], lr=settings.learning_rate_of_the_action_values
        ),
    )


def set_the_learning_rates(optimizers: OptimizersOfSac, settings: SettingsOfSac, fraction: float) -> None:
    """세 가지의 학습률을 설정값의 fraction배로 바꾼다."""
    pairs_of_an_optimizer_and_a_rate = (
        (optimizers.of_the_action_values, settings.learning_rate_of_the_action_values),
        (optimizers.of_the_policy, settings.learning_rate_of_the_policy),
        (optimizers.of_the_entropy_coefficient, settings.learning_rate_of_the_action_values),
    )
    for optimizer, learning_rate in pairs_of_an_optimizer_and_a_rate:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * fraction


def hold_the_entropy_coefficient_at(networks: NetworksOfSac, value: float) -> None:
    """엔트로피 계수를 주어진 값으로 놓는다. 고정하는 설정이면 update_the_networks가 이 값을 고치지 않는다."""
    with torch.no_grad():
        networks.logarithm_of_the_entropy_coefficient.fill_(math.log(value))


@dataclass
class BatchOfExperience:
    """모아 둔 경험에서 뽑은 묶음. 모양은 (묶음의 크기, 값의 수)이고 보상과 끝남은 (묶음의 크기,)다."""

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    ended_by_itself: torch.Tensor


class MemoryOfExperience:
    """겪은 스텝을 모아 두는 곳. 가득 차면 가장 오래된 것부터 덮어쓴다.

    '스스로 끝남'은 과제가 끝나서 끝난 것(terminated)이다. 시간이 다 되어 끝난 것(truncated)은 여기에 넣지 않는다.
    시간이 다 된 스텝은 그 뒤에도 보상이 이어졌을 것이므로, 다음 관측의 가치를 그대로 이어 붙여 목표값을 만든다.
    """

    def __init__(self, capacity: int, number_of_observed_values: int, number_of_action_values: int) -> None:
        self.observations = numpy.zeros((capacity, number_of_observed_values), dtype=numpy.float32)
        self.actions = numpy.zeros((capacity, number_of_action_values), dtype=numpy.float32)
        self.rewards = numpy.zeros(capacity, dtype=numpy.float32)
        self.next_observations = numpy.zeros((capacity, number_of_observed_values), dtype=numpy.float32)
        self.ended_by_itself = numpy.zeros(capacity, dtype=numpy.float32)
        self.capacity = capacity
        self.number_of_stored_steps = 0
        self.place_of_the_next_step = 0

    def add(
        self,
        observation: numpy.ndarray,
        action: numpy.ndarray,
        reward: float,
        next_observation: numpy.ndarray,
        *,
        ended_by_itself: bool,
    ) -> None:
        place = self.place_of_the_next_step
        self.observations[place] = observation
        self.actions[place] = action
        self.rewards[place] = reward
        self.next_observations[place] = next_observation
        self.ended_by_itself[place] = float(ended_by_itself)
        self.place_of_the_next_step = (place + 1) % self.capacity
        self.number_of_stored_steps = min(self.number_of_stored_steps + 1, self.capacity)

    def random_batch(
        self, size: int, random_numbers: numpy.random.Generator, device: torch.device
    ) -> BatchOfExperience:
        """모아 둔 스텝에서 고르게(같은 것이 또 뽑힐 수 있게) 뽑은 묶음."""
        places = random_numbers.integers(0, self.number_of_stored_steps, size=size)
        return BatchOfExperience(
            observations=torch.as_tensor(self.observations[places], device=device),
            actions=torch.as_tensor(self.actions[places], device=device),
            rewards=torch.as_tensor(self.rewards[places], device=device),
            next_observations=torch.as_tensor(self.next_observations[places], device=device),
            ended_by_itself=torch.as_tensor(self.ended_by_itself[places], device=device),
        )


def targets_of_the_action_values(
    networks: NetworksOfSac, batch: BatchOfExperience, settings: SettingsOfSac
) -> torch.Tensor:
    """행동 가치의 학습 목표값. 모양은 (묶음의 크기,)다.

    보상 + 할인율 x (다음 관측에서 지금의 정책이 뽑은 행동의 가치 - 엔트로피 계수 x 그 행동의 확률의 로그).
    행동의 가치는 목표 신경망 둘 가운데 작은 쪽을 쓴다(가치를 실제보다 크게 보는 것을 줄인다).
    스스로 끝난 스텝은 그 뒤가 없으므로 보상만 남는다.
    """
    with torch.no_grad():
        next_actions, next_logarithms = networks.policy.sampled_actions(batch.next_observations)
        first_value = networks.first_target.value_of(batch.next_observations, next_actions)
        second_value = networks.second_target.value_of(batch.next_observations, next_actions)
        value_of_the_next_step = torch.min(first_value, second_value) - networks.entropy_coefficient() * next_logarithms
        fraction_that_goes_on = 1.0 - batch.ended_by_itself
        return batch.rewards + fraction_that_goes_on * settings.discount * value_of_the_next_step.squeeze(1)


def update_the_action_values(
    networks: NetworksOfSac, optimizers: OptimizersOfSac, batch: BatchOfExperience, settings: SettingsOfSac
) -> tuple[float, float]:
    """행동 가치 둘을 목표값에 가까워지게 한 번 고친다. 손실(둘의 합)과, 첫째가 낸 가치의 평균을 돌려준다."""
    targets = targets_of_the_action_values(networks, batch, settings)
    first_values = networks.first_action_value.value_of(batch.observations, batch.actions).squeeze(1)
    second_values = networks.second_action_value.value_of(batch.observations, batch.actions).squeeze(1)
    loss_of_the_first = torch.nn.functional.mse_loss(first_values, targets)
    loss_of_the_second = torch.nn.functional.mse_loss(second_values, targets)
    loss = loss_of_the_first + loss_of_the_second
    optimizers.of_the_action_values.zero_grad()
    loss.backward()
    optimizers.of_the_action_values.step()
    return float(loss.detach()), float(first_values.detach().mean())


def update_the_policy(networks: NetworksOfSac, optimizers: OptimizersOfSac, batch: BatchOfExperience) -> float:
    """정책을 한 번 고친다. 가치가 큰 행동을 내면서 확률의 로그는 작게(엔트로피는 크게) 하는 쪽이다."""
    actions, logarithms = networks.policy.sampled_actions(batch.observations)
    first_values = networks.first_action_value.value_of(batch.observations, actions)
    second_values = networks.second_action_value.value_of(batch.observations, actions)
    smaller_values = torch.min(first_values, second_values)
    loss = (networks.entropy_coefficient() * logarithms - smaller_values).mean()
    optimizers.of_the_policy.zero_grad()
    loss.backward()
    optimizers.of_the_policy.step()
    return float(loss.detach())


def update_the_entropy_coefficient(
    networks: NetworksOfSac, optimizers: OptimizersOfSac, batch: BatchOfExperience, settings: SettingsOfSac
) -> float:
    """엔트로피 계수를 한 번 고치고, 정책의 엔트로피의 추정(확률의 로그의 평균에 음의 부호)을 돌려준다.

    엔트로피가 정해 둔 값보다 작으면 계수가 커지고(엔트로피를 더 쳐 준다), 크면 작아진다.
    계수를 고정하는 설정이면 고치지 않고 엔트로피의 추정만 돌려준다.
    """
    with torch.no_grad():
        _, logarithms = networks.policy.sampled_actions(batch.observations)
    if settings.fixed_entropy_coefficient is not None:
        return float(-logarithms.mean())
    coefficient = torch.exp(networks.logarithm_of_the_entropy_coefficient)
    loss = (-coefficient * (logarithms + networks.target_entropy)).mean()
    optimizers.of_the_entropy_coefficient.zero_grad()
    loss.backward()
    optimizers.of_the_entropy_coefficient.step()
    return float(-logarithms.mean())


def move_the_target_networks(networks: NetworksOfSac, settings: SettingsOfSac) -> None:
    """목표 신경망의 가중치를 학습하는 신경망 쪽으로 조금(0.5%) 옮긴다."""
    step = settings.step_of_the_target_networks
    pairs_of_networks = (
        (networks.first_action_value, networks.first_target),
        (networks.second_action_value, networks.second_target),
    )
    with torch.no_grad():
        for learning_network, target_network in pairs_of_networks:
            pairs_of_weights = zip(learning_network.parameters(), target_network.parameters(), strict=True)
            for learning_weights, target_weights in pairs_of_weights:
                target_weights.mul_(1.0 - step)
                target_weights.add_(learning_weights, alpha=step)


@dataclass
class ResultOfAnUpdate:
    """한 번 고칠 때의 숫자. 학습이 어떻게 가는지 보려고 표에 적는다."""

    loss_of_the_action_values: float
    mean_action_value: float
    loss_of_the_policy: float
    entropy_of_the_policy: float
    entropy_coefficient: float


def update_the_networks(
    networks: NetworksOfSac,
    optimizers: OptimizersOfSac,
    batch: BatchOfExperience,
    settings: SettingsOfSac,
    number_of_the_step: int,
    result_before: ResultOfAnUpdate,
) -> ResultOfAnUpdate:
    """환경을 한 스텝 돌린 뒤의 갱신 한 번.

    행동 가치는 매번 고친다. 정책과 엔트로피 계수는 2스텝마다 두 번씩 몰아서 고친다(같은 묶음으로).
    목표 신경망은 매번 조금 옮긴다. 정책을 고치지 않은 스텝은 정책의 숫자를 앞의 값 그대로 둔다.
    """
    loss_of_the_action_values, mean_action_value = update_the_action_values(networks, optimizers, batch, settings)
    loss_of_the_policy = result_before.loss_of_the_policy
    entropy_of_the_policy = result_before.entropy_of_the_policy
    if number_of_the_step % settings.steps_between_updates_of_the_policy == 0:
        for _ in range(settings.steps_between_updates_of_the_policy):
            loss_of_the_policy = update_the_policy(networks, optimizers, batch)
            entropy_of_the_policy = update_the_entropy_coefficient(networks, optimizers, batch, settings)
    move_the_target_networks(networks, settings)
    return ResultOfAnUpdate(
        loss_of_the_action_values=loss_of_the_action_values,
        mean_action_value=mean_action_value,
        loss_of_the_policy=loss_of_the_policy,
        entropy_of_the_policy=entropy_of_the_policy,
        entropy_coefficient=float(networks.entropy_coefficient()),
    )
