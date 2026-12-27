"""PPO(Proximal Policy Optimization)의 계산 부분. 환경과 상관없는 것만 둔다.

- RunningAverage: 값이 들어올 때마다 고쳐 가는 평균과 분산. 관측과 보상의 크기를 고르게 맞추는 데 쓴다.
- ScaleOfTheRewards: 보상을, 할인해서 더한 보상의 표준편차로 나눈다.
- PolicyAndValueNetworks: 정책(행동의 평균과 표준편차)과 가치(앞으로 받을 보상의 합의 예측)를 내는 신경망 둘.
- advantages_and_returns: 모은 보상과 가치의 예측으로 이득(advantage)을 계산한다(GAE).
- update_the_networks: 모은 경험으로 신경망을 고친다. 정책이 한 번에 바뀌는 폭을 자르는 것이 PPO의 핵심이다.

설정값과 신경망의 모양은 CleanRL의 ppo_continuous_action.py를 따랐다(SettingsOfPpo의 주석에 원래의 이름을 적었다).
"""

from dataclasses import dataclass

import numpy
import torch

LARGEST_NORMALIZED_VALUE = 10.0
SMALLEST_VARIANCE = 1e-8
FIRST_COUNT_OF_A_RUNNING_AVERAGE = 1e-4
NUMBER_OF_HIDDEN_UNITS = 64
SCALE_OF_THE_HIDDEN_WEIGHTS = float(numpy.sqrt(2.0))
SCALE_OF_THE_WEIGHTS_OF_THE_VALUE = 1.0
SCALE_OF_THE_WEIGHTS_OF_THE_ACTION_MEAN = 0.01
FIRST_LOGARITHM_OF_THE_STANDARD_DEVIATION = 0.0
EPSILON_OF_THE_OPTIMIZER = 1e-5


@dataclass(frozen=True)
class SettingsOfPpo:
    """PPO의 하이퍼파라미터. 괄호 안은 CleanRL에서의 이름이다."""

    learning_rate: float = 3e-4  # 학습률(learning_rate). 신경망을 한 번 고칠 때의 폭을 정한다.
    learning_rate_goes_down_to_zero: bool = True  # 학습률을 끝에 0이 되도록 줄일 것인가(anneal_lr).
    discount: float = 0.99  # 할인율(gamma). 한 스텝 뒤의 보상을 지금의 보상보다 얼마나 덜 치는가.
    lambda_of_the_advantage: float = 0.95  # GAE의 람다(gae_lambda). 이득을 몇 스텝 앞까지의 보상으로 잴 것인가.
    number_of_minibatches: int = 32  # 모은 경험을 몇 묶음으로 나눠 고칠 것인가(num_minibatches).
    number_of_epochs: int = 10  # 모은 경험을 몇 번 되풀이해 쓸 것인가(update_epochs).
    clip_range: float = 0.2  # 새 정책과 옛 정책의 확률 비율을 1에서 얼마까지 벗어나게 둘 것인가(clip_coef).
    weight_of_the_value_loss: float = 0.5  # 가치의 손실에 곱하는 값(vf_coef).
    weight_of_the_entropy: float = 0.0  # 행동이 다양할수록 주는 덤(ent_coef). 0이면 주지 않는다.
    largest_norm_of_the_gradient: float = 0.5  # 기울기의 크기가 이 값을 넘으면 줄인다(max_grad_norm).


class RunningAverage:
    """값의 묶음이 들어올 때마다 평균과 분산을 고쳐 간다. 처음 보는 값도 크게 튀지 않게, 아주 작은 수로 시작한다."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = numpy.zeros(shape, dtype=numpy.float64)
        self.variance = numpy.ones(shape, dtype=numpy.float64)
        self.count = FIRST_COUNT_OF_A_RUNNING_AVERAGE

    def add(self, values: numpy.ndarray) -> None:
        """값의 묶음(첫 축이 개수)을 더해 평균과 분산을 고친다."""
        mean_of_the_values = numpy.mean(values, axis=0)
        variance_of_the_values = numpy.var(values, axis=0)
        count_of_the_values = values.shape[0]
        new_count = self.count + count_of_the_values
        difference_of_the_means = mean_of_the_values - self.mean
        sum_of_the_squares = (
            self.variance * self.count
            + variance_of_the_values * count_of_the_values
            + difference_of_the_means**2 * self.count * count_of_the_values / new_count
        )
        self.mean = self.mean + difference_of_the_means * count_of_the_values / new_count
        self.variance = sum_of_the_squares / new_count
        self.count = new_count

    def normalized(self, values: numpy.ndarray) -> numpy.ndarray:
        """평균을 빼고 표준편차로 나눈 뒤 -10에서 10 사이로 자른다."""
        standard_deviation = numpy.sqrt(self.variance + SMALLEST_VARIANCE)
        normalized_values = (values - self.mean) / standard_deviation
        return numpy.clip(normalized_values, -LARGEST_NORMALIZED_VALUE, LARGEST_NORMALIZED_VALUE)


class ScaleOfTheRewards:
    """보상을, 할인해서 더한 보상의 표준편차로 나눈다. 보상의 크기가 과제마다 달라도 같은 설정으로 학습하기 위해서다."""

    def __init__(self, number_of_environments: int, discount: float) -> None:
        self.discount = discount
        self.discounted_sums = numpy.zeros(number_of_environments, dtype=numpy.float64)
        self.average_of_the_sums = RunningAverage(())

    def scaled(self, rewards: numpy.ndarray, episode_ended: numpy.ndarray) -> numpy.ndarray:
        """환경마다의 보상을 받아 나눈 값을 돌려준다. 에피소드가 끝난 환경은 더해 온 합을 0으로 되돌린다."""
        self.discounted_sums = self.discounted_sums * self.discount + rewards
        self.average_of_the_sums.add(self.discounted_sums)
        standard_deviation = numpy.sqrt(self.average_of_the_sums.variance + SMALLEST_VARIANCE)
        scaled_rewards = numpy.clip(rewards / standard_deviation, -LARGEST_NORMALIZED_VALUE, LARGEST_NORMALIZED_VALUE)
        self.discounted_sums[episode_ended] = 0.0
        return scaled_rewards


def layer_with_orthogonal_weights(number_of_inputs: int, number_of_outputs: int, scale: float) -> torch.nn.Linear:
    """가중치를 직교 행렬로, 편향을 0으로 시작하는 층."""
    layer = torch.nn.Linear(number_of_inputs, number_of_outputs)
    torch.nn.init.orthogonal_(layer.weight, scale)
    torch.nn.init.constant_(layer.bias, 0.0)
    return layer


def network_of_two_hidden_layers(
    number_of_inputs: int, number_of_outputs: int, scale: float, number_of_hidden_units: int
) -> torch.nn.Sequential:
    """은닉층 둘(tanh)을 지나 값을 내는 신경망. 마지막 층의 가중치 크기만 따로 정한다."""
    return torch.nn.Sequential(
        layer_with_orthogonal_weights(number_of_inputs, number_of_hidden_units, SCALE_OF_THE_HIDDEN_WEIGHTS),
        torch.nn.Tanh(),
        layer_with_orthogonal_weights(number_of_hidden_units, number_of_hidden_units, SCALE_OF_THE_HIDDEN_WEIGHTS),
        torch.nn.Tanh(),
        layer_with_orthogonal_weights(number_of_hidden_units, number_of_outputs, scale),
    )


class PolicyAndValueNetworks(torch.nn.Module):
    """정책의 신경망과 가치의 신경망. 둘은 가중치를 나누어 쓰지 않는다.

    정책은 관측을 받아 행동의 평균을 낸다. 표준편차는 관측과 상관없는 값(행동마다 하나)이고 학습으로 바뀐다.
    """

    def __init__(
        self,
        number_of_observed_values: int,
        number_of_action_values: int,
        number_of_hidden_units: int = NUMBER_OF_HIDDEN_UNITS,
        first_logarithm_of_the_standard_deviation: float = FIRST_LOGARITHM_OF_THE_STANDARD_DEVIATION,
    ) -> None:
        super().__init__()
        self.network_of_the_value = network_of_two_hidden_layers(
            number_of_observed_values, 1, SCALE_OF_THE_WEIGHTS_OF_THE_VALUE, number_of_hidden_units
        )
        self.network_of_the_action_mean = network_of_two_hidden_layers(
            number_of_observed_values,
            number_of_action_values,
            SCALE_OF_THE_WEIGHTS_OF_THE_ACTION_MEAN,
            number_of_hidden_units,
        )
        first_logarithms = torch.full((1, number_of_action_values), first_logarithm_of_the_standard_deviation)
        self.logarithm_of_the_standard_deviation = torch.nn.Parameter(first_logarithms)

    def value_of(self, observations: torch.Tensor) -> torch.Tensor:
        """관측마다 가치의 예측 하나를 돌려준다(모양: 관측의 수)."""
        return self.network_of_the_value(observations).squeeze(-1)

    def mean_of_the_actions(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network_of_the_action_mean(observations)

    def distribution_of_the_actions(self, observations: torch.Tensor) -> torch.distributions.Normal:
        """관측마다 행동의 정규분포를 돌려준다."""
        mean = self.mean_of_the_actions(observations)
        standard_deviation = torch.exp(self.logarithm_of_the_standard_deviation).expand_as(mean)
        return torch.distributions.Normal(mean, standard_deviation)


def advantages_and_returns(
    rewards: numpy.ndarray,
    values: numpy.ndarray,
    values_after_the_last_step: numpy.ndarray,
    episode_ended: numpy.ndarray,
    settings: SettingsOfPpo,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """이득(advantage)과, 가치의 신경망이 맞혀야 할 값(return)을 계산한다(GAE).

    배열의 모양은 (스텝의 수, 환경의 수)이다. episode_ended는 그 스텝에서 에피소드가 끝났으면 참이다.
    이득은 '받은 보상 + 다음 가치의 예측 - 지금 가치의 예측'을 뒤 스텝에서 앞 스텝으로 할인하며 더한 값이다.
    에피소드가 끝난 스텝에서는 다음 스텝의 값을 더하지 않는다.
    """
    number_of_steps = rewards.shape[0]
    advantages = numpy.zeros_like(rewards, dtype=numpy.float64)
    advantage_of_the_next_step = numpy.zeros_like(values_after_the_last_step, dtype=numpy.float64)
    value_of_the_next_step = values_after_the_last_step
    for step in reversed(range(number_of_steps)):
        episode_goes_on = 1.0 - episode_ended[step].astype(numpy.float64)
        value_to_come = settings.discount * value_of_the_next_step * episode_goes_on
        error_of_the_prediction = rewards[step] + value_to_come - values[step]
        advantage_to_come = settings.discount * settings.lambda_of_the_advantage * episode_goes_on
        advantages[step] = error_of_the_prediction + advantage_to_come * advantage_of_the_next_step
        advantage_of_the_next_step = advantages[step]
        value_of_the_next_step = values[step]
    returns = advantages + values
    return advantages, returns


@dataclass(frozen=True)
class CollectedExperience:
    """한 번 모은 경험을 한 줄로 편 것. 첫 축이 (스텝의 수 x 환경의 수)이다."""

    observations: torch.Tensor
    actions: torch.Tensor
    logarithms_of_the_probabilities: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass(frozen=True)
class ResultOfAnUpdate:
    """한 번의 갱신에서 마지막 묶음의 값들. 학습이 어떻게 가는지 보는 데 쓴다."""

    loss_of_the_policy: float
    loss_of_the_value: float
    entropy: float
    approximate_divergence: float
    fraction_of_clipped_ratios: float


def loss_of_the_policy_for(ratios: torch.Tensor, advantages: torch.Tensor, clip_range: float) -> torch.Tensor:
    """잘린 목적 함수(clipped surrogate objective)의 손실.

    비율(새 정책의 확률 / 옛 정책의 확률)에 이득을 곱한 값과, 비율을 1 - clip_range에서 1 + clip_range 사이로 자른 뒤
    이득을 곱한 값 가운데 작은 쪽을 키운다. 정책이 한 번에 너무 멀리 가는 것을 막는다.
    """
    normalized_advantages = (advantages - advantages.mean()) / (advantages.std() + SMALLEST_VARIANCE)
    gain_without_the_clip = normalized_advantages * ratios
    gain_with_the_clip = normalized_advantages * torch.clamp(ratios, 1.0 - clip_range, 1.0 + clip_range)
    return -torch.min(gain_without_the_clip, gain_with_the_clip).mean()


def loss_of_the_value_for(
    new_values: torch.Tensor, old_values: torch.Tensor, returns: torch.Tensor, clip_range: float
) -> torch.Tensor:
    """가치의 손실. 예측을 옛 예측에서 clip_range 안으로 자른 것과 자르지 않은 것 가운데 손실이 큰 쪽을 줄인다."""
    loss_without_the_clip = (new_values - returns) ** 2
    values_near_the_old_ones = old_values + torch.clamp(new_values - old_values, -clip_range, clip_range)
    loss_with_the_clip = (values_near_the_old_ones - returns) ** 2
    return 0.5 * torch.max(loss_without_the_clip, loss_with_the_clip).mean()


def update_with_one_minibatch(
    networks: PolicyAndValueNetworks,
    optimizer: torch.optim.Optimizer,
    experience: CollectedExperience,
    indices: torch.Tensor,
    settings: SettingsOfPpo,
) -> ResultOfAnUpdate:
    """경험의 한 묶음으로 손실을 계산하고 신경망을 한 번 고친다."""
    distribution = networks.distribution_of_the_actions(experience.observations[indices])
    new_logarithms = distribution.log_prob(experience.actions[indices]).sum(dim=1)
    entropy = distribution.entropy().sum(dim=1).mean()
    new_values = networks.value_of(experience.observations[indices])
    difference_of_the_logarithms = new_logarithms - experience.logarithms_of_the_probabilities[indices]
    ratios = torch.exp(difference_of_the_logarithms)

    loss_of_the_policy = loss_of_the_policy_for(ratios, experience.advantages[indices], settings.clip_range)
    loss_of_the_value = loss_of_the_value_for(
        new_values, experience.values[indices], experience.returns[indices], settings.clip_range
    )
    loss = (
        loss_of_the_policy
        - settings.weight_of_the_entropy * entropy
        + settings.weight_of_the_value_loss * loss_of_the_value
    )
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(networks.parameters(), settings.largest_norm_of_the_gradient)
    optimizer.step()

    with torch.no_grad():
        approximate_divergence = ((ratios - 1.0) - difference_of_the_logarithms).mean()
        ratios_outside_the_range = (torch.abs(ratios - 1.0) > settings.clip_range).float().mean()
    return ResultOfAnUpdate(
        loss_of_the_policy=float(loss_of_the_policy.detach()),
        loss_of_the_value=float(loss_of_the_value.detach()),
        entropy=float(entropy.detach()),
        approximate_divergence=float(approximate_divergence),
        fraction_of_clipped_ratios=float(ratios_outside_the_range),
    )


def update_the_networks(
    networks: PolicyAndValueNetworks,
    optimizer: torch.optim.Optimizer,
    experience: CollectedExperience,
    settings: SettingsOfPpo,
    random_numbers: torch.Generator,
) -> ResultOfAnUpdate:
    """모은 경험을 정해 둔 횟수만큼 되풀이해 쓰며 신경망을 고친다. 되풀이할 때마다 순서를 섞어 묶음으로 나눈다."""
    number_of_samples = experience.observations.shape[0]
    size_of_a_minibatch = number_of_samples // settings.number_of_minibatches
    result = ResultOfAnUpdate(0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(settings.number_of_epochs):
        shuffled_indices = torch.randperm(number_of_samples, generator=random_numbers)
        for first in range(0, number_of_samples, size_of_a_minibatch):
            indices = shuffled_indices[first : first + size_of_a_minibatch]
            result = update_with_one_minibatch(networks, optimizer, experience, indices, settings)
    return result


def optimizer_for(networks: PolicyAndValueNetworks, settings: SettingsOfPpo) -> torch.optim.Adam:
    return torch.optim.Adam(networks.parameters(), lr=settings.learning_rate, eps=EPSILON_OF_THE_OPTIMIZER)


def set_the_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group_of_parameters in optimizer.param_groups:
        group_of_parameters["lr"] = learning_rate
