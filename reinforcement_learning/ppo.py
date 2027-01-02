"""PPO(Proximal Policy Optimization)의 계산 부분. 환경과 관계없는 계산만 둔다.

- RunningStatistics: 값이 들어올 때마다 업데이트하는 평균과 분산. 관측과 보상의 크기를 비슷하게 맞추는 데(정규화) 쓴다.
- RewardScaler: 보상을, 할인해서 더한 보상의 표준편차로 나눈다.
- ActorCriticNetworks: 명령의 평균과 표준편차를 내는 액터(actor)와, 앞으로 받을 보상의 합을 예측하는 크리틱(critic).
- compute_advantages_and_returns: 모은 보상과 가치의 예측으로 어드밴티지(advantage)를 계산한다(GAE).
- update_networks: 모은 경험으로 신경망을 업데이트한다. 정책이 한 번에 바뀌는 크기를 제한하는 것이 PPO의 핵심이다.

설정값과 신경망의 구조는 CleanRL의 ppo_continuous_action.py를 따랐다(PpoSettings의 주석에 원래 이름을 적었다).
"""

from dataclasses import dataclass

import numpy
import torch

MAX_NORMALIZED_VALUE = 10.0
MIN_VARIANCE = 1e-8
INITIAL_SAMPLE_COUNT = 1e-4
HIDDEN_UNIT_COUNT = 64
HIDDEN_WEIGHT_SCALE = float(numpy.sqrt(2.0))
VALUE_WEIGHT_SCALE = 1.0
ACTION_MEAN_WEIGHT_SCALE = 0.01
INITIAL_LOG_STANDARD_DEVIATION = 0.0
OPTIMIZER_EPSILON = 1e-5


@dataclass(frozen=True)
class PpoSettings:
    """PPO의 하이퍼파라미터. 괄호 안은 CleanRL에서 쓰는 이름이다."""

    learning_rate: float = 3e-4  # 학습률(learning_rate). 신경망을 한 번에 얼마나 바꿀지 정한다.
    is_learning_rate_annealed: bool = True  # 학습률을 줄여서 학습이 끝날 때 0이 되게 할지(anneal_lr).
    discount: float = 0.99  # 할인율(gamma). 한 스텝 뒤의 보상에 곱하는 값이다.
    gae_lambda: float = 0.95  # GAE의 람다(gae_lambda). 클수록 더 먼 스텝의 보상까지 계산에 넣는다.
    minibatch_count: int = 32  # 모은 경험을 나누는 미니배치의 수(num_minibatches).
    epoch_count: int = 10  # 모은 경험을 반복해서 쓰는 횟수, 에포크의 수(update_epochs).
    clip_range: float = 0.2  # 새 정책과 이전 정책의 확률 비율이 1에서 벗어날 수 있는 범위(clip_coef).
    value_loss_weight: float = 0.5  # 크리틱의 손실에 곱하는 값(vf_coef).
    entropy_weight: float = 0.0  # 명령이 다양할수록 더하는 항의 가중치(ent_coef). 0이면 더하지 않는다.
    max_gradient_norm: float = 0.5  # 기울기의 크기가 이 값을 넘으면 줄인다(max_grad_norm).


class RunningStatistics:
    """값이 여러 개씩 들어올 때마다 평균과 분산을 업데이트한다. 처음 보는 값도 지나치게 커지지 않게, 아주 작은 개수로
    시작한다."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = numpy.zeros(shape, dtype=numpy.float64)
        self.variance = numpy.ones(shape, dtype=numpy.float64)
        self.count = INITIAL_SAMPLE_COUNT

    def update(self, values: numpy.ndarray) -> None:
        """값들(첫 번째 축이 개수)을 더해 평균과 분산을 업데이트한다."""
        batch_mean = numpy.mean(values, axis=0)
        batch_variance = numpy.var(values, axis=0)
        batch_count = values.shape[0]
        new_count = self.count + batch_count
        mean_difference = batch_mean - self.mean
        squared_deviation_sum = (
            self.variance * self.count
            + batch_variance * batch_count
            + mean_difference**2 * self.count * batch_count / new_count
        )
        self.mean = self.mean + mean_difference * batch_count / new_count
        self.variance = squared_deviation_sum / new_count
        self.count = new_count

    def normalize(self, values: numpy.ndarray) -> numpy.ndarray:
        """평균을 빼고 표준편차로 나눈 뒤 -10에서 10 사이로 제한한다."""
        standard_deviation = numpy.sqrt(self.variance + MIN_VARIANCE)
        normalized_values = (values - self.mean) / standard_deviation
        return numpy.clip(normalized_values, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)


class RewardScaler:
    """보상을, 할인해서 더한 보상의 표준편차로 나눈다. 과제마다 보상의 크기가 달라도 같은 설정으로 학습하기
    위해서다."""

    def __init__(self, environment_count: int, discount: float) -> None:
        self.discount = discount
        self.discounted_sums = numpy.zeros(environment_count, dtype=numpy.float64)
        self.sum_statistics = RunningStatistics(())

    def scale(self, rewards: numpy.ndarray, is_episode_ended: numpy.ndarray) -> numpy.ndarray:
        """환경마다의 보상을 받아 나눈 값을 돌려준다. 에피소드가 끝난 환경은 더해 온 합을 0으로 되돌린다."""
        self.discounted_sums = self.discounted_sums * self.discount + rewards
        self.sum_statistics.update(self.discounted_sums)
        standard_deviation = numpy.sqrt(self.sum_statistics.variance + MIN_VARIANCE)
        scaled_rewards = numpy.clip(rewards / standard_deviation, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)
        self.discounted_sums[is_episode_ended] = 0.0
        return scaled_rewards


def make_orthogonal_layer(input_count: int, output_count: int, weight_scale: float) -> torch.nn.Linear:
    """가중치는 직교 행렬로, 편향은 0으로 시작하는 층."""
    layer = torch.nn.Linear(input_count, output_count)
    torch.nn.init.orthogonal_(layer.weight, weight_scale)
    torch.nn.init.constant_(layer.bias, 0.0)
    return layer


def make_two_hidden_layer_network(
    input_count: int, output_count: int, weight_scale: float, hidden_unit_count: int
) -> torch.nn.Sequential:
    """은닉층 2개(tanh)를 지나 값을 내는 신경망. 마지막 층의 가중치 크기만 따로 정한다."""
    return torch.nn.Sequential(
        make_orthogonal_layer(input_count, hidden_unit_count, HIDDEN_WEIGHT_SCALE),
        torch.nn.Tanh(),
        make_orthogonal_layer(hidden_unit_count, hidden_unit_count, HIDDEN_WEIGHT_SCALE),
        torch.nn.Tanh(),
        make_orthogonal_layer(hidden_unit_count, output_count, weight_scale),
    )


class ActorCriticNetworks(torch.nn.Module):
    """액터(정책 신경망)와 크리틱(가치 신경망). 둘은 가중치를 공유하지 않는다.

    액터는 관측을 받아 명령의 평균을 낸다. 표준편차는 관측과 관계없이 명령 값마다 하나이고, 학습하면서 바뀐다.
    """

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_unit_count: int = HIDDEN_UNIT_COUNT,
        initial_log_standard_deviation: float = INITIAL_LOG_STANDARD_DEVIATION,
    ) -> None:
        super().__init__()
        self.value_network = make_two_hidden_layer_network(observation_size, 1, VALUE_WEIGHT_SCALE, hidden_unit_count)
        self.action_mean_network = make_two_hidden_layer_network(
            observation_size,
            action_size,
            ACTION_MEAN_WEIGHT_SCALE,
            hidden_unit_count,
        )
        initial_log_deviations = torch.full((1, action_size), initial_log_standard_deviation)
        self.log_standard_deviation = torch.nn.Parameter(initial_log_deviations)

    def predict_value(self, observations: torch.Tensor) -> torch.Tensor:
        """관측마다 가치의 예측을 하나씩 돌려준다(형태: 관측의 수)."""
        return self.value_network(observations).squeeze(-1)

    def predict_action_mean(self, observations: torch.Tensor) -> torch.Tensor:
        return self.action_mean_network(observations)

    def make_action_distribution(self, observations: torch.Tensor) -> torch.distributions.Normal:
        """관측마다 명령의 정규분포를 돌려준다."""
        mean = self.predict_action_mean(observations)
        standard_deviation = torch.exp(self.log_standard_deviation).expand_as(mean)
        return torch.distributions.Normal(mean, standard_deviation)


def compute_advantages_and_returns(
    rewards: numpy.ndarray,
    values: numpy.ndarray,
    final_values: numpy.ndarray,
    is_episode_ended: numpy.ndarray,
    settings: PpoSettings,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """어드밴티지(advantage)와, 크리틱이 맞혀야 할 값(return)을 계산한다(GAE).

    배열의 형태(shape)는 (스텝의 수, 환경의 수)다. is_episode_ended는 그 스텝에서 에피소드가 끝났으면 참이다.
    어드밴티지는 '받은 보상 + 다음 상태의 가치 - 지금 상태의 가치'를 뒤 스텝에서 앞 스텝으로 할인하며 더한 값이다.
    에피소드가 끝난 스텝에서는 다음 스텝의 값을 더하지 않는다.
    """
    step_count = rewards.shape[0]
    advantages = numpy.zeros_like(rewards, dtype=numpy.float64)
    next_advantage = numpy.zeros_like(final_values, dtype=numpy.float64)
    next_value = final_values
    for step in reversed(range(step_count)):
        continuation_mask = 1.0 - is_episode_ended[step].astype(numpy.float64)
        discounted_next_value = settings.discount * next_value * continuation_mask
        prediction_error = rewards[step] + discounted_next_value - values[step]
        advantage_decay = settings.discount * settings.gae_lambda * continuation_mask
        advantages[step] = prediction_error + advantage_decay * next_advantage
        next_advantage = advantages[step]
        next_value = values[step]
    returns = advantages + values
    return advantages, returns


@dataclass(frozen=True)
class ExperienceBatch:
    """한 번 모은 경험을 한 줄로 펼친 것. 첫 번째 축이 (스텝의 수 x 환경의 수)다."""

    observations: torch.Tensor
    actions: torch.Tensor
    log_probabilities: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass(frozen=True)
class UpdateResult:
    """업데이트 한 번에서 마지막 미니배치의 값들. 학습이 잘 진행되는지 확인하는 데 쓴다."""

    policy_loss: float
    value_loss: float
    entropy: float
    approximate_kl_divergence: float
    clipped_fraction: float


def compute_policy_loss(ratios: torch.Tensor, advantages: torch.Tensor, clip_range: float) -> torch.Tensor:
    """클리핑한 목적 함수(clipped surrogate objective)의 손실.

    비율(새 정책의 확률 / 이전 정책의 확률)에 어드밴티지를 곱한 값과, 비율을 1 - clip_range에서 1 + clip_range 사이로
    제한한 뒤 어드밴티지를 곱한 값 가운데 작은 쪽을 크게 만든다. 정책이 한 번에 너무 많이 바뀌는 것을 막는다.
    """
    normalized_advantages = (advantages - advantages.mean()) / (advantages.std() + MIN_VARIANCE)
    unclipped_objective = normalized_advantages * ratios
    clipped_objective = normalized_advantages * torch.clamp(ratios, 1.0 - clip_range, 1.0 + clip_range)
    return -torch.min(unclipped_objective, clipped_objective).mean()


def compute_value_loss(
    new_values: torch.Tensor, old_values: torch.Tensor, returns: torch.Tensor, clip_range: float
) -> torch.Tensor:
    """크리틱의 손실. 예측을 이전 예측에서 clip_range 안으로 제한한 것과 제한하지 않은 것 가운데 손실이 큰 쪽을
    줄인다."""
    unclipped_loss = (new_values - returns) ** 2
    clipped_values = old_values + torch.clamp(new_values - old_values, -clip_range, clip_range)
    clipped_loss = (clipped_values - returns) ** 2
    return 0.5 * torch.max(unclipped_loss, clipped_loss).mean()


def update_with_minibatch(
    networks: ActorCriticNetworks,
    optimizer: torch.optim.Optimizer,
    experience: ExperienceBatch,
    indices: torch.Tensor,
    settings: PpoSettings,
) -> UpdateResult:
    """미니배치 하나로 손실을 계산하고 신경망을 한 번 업데이트한다."""
    distribution = networks.make_action_distribution(experience.observations[indices])
    new_log_probabilities = distribution.log_prob(experience.actions[indices]).sum(dim=1)
    entropy = distribution.entropy().sum(dim=1).mean()
    new_values = networks.predict_value(experience.observations[indices])
    log_ratios = new_log_probabilities - experience.log_probabilities[indices]
    ratios = torch.exp(log_ratios)

    policy_loss = compute_policy_loss(ratios, experience.advantages[indices], settings.clip_range)
    value_loss = compute_value_loss(
        new_values, experience.values[indices], experience.returns[indices], settings.clip_range
    )
    loss = policy_loss - settings.entropy_weight * entropy + settings.value_loss_weight * value_loss
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(networks.parameters(), settings.max_gradient_norm)
    optimizer.step()

    with torch.no_grad():
        approximate_kl_divergence = ((ratios - 1.0) - log_ratios).mean()
        clipped_fraction = (torch.abs(ratios - 1.0) > settings.clip_range).float().mean()
    return UpdateResult(
        policy_loss=float(policy_loss.detach()),
        value_loss=float(value_loss.detach()),
        entropy=float(entropy.detach()),
        approximate_kl_divergence=float(approximate_kl_divergence),
        clipped_fraction=float(clipped_fraction),
    )


def update_networks(
    networks: ActorCriticNetworks,
    optimizer: torch.optim.Optimizer,
    experience: ExperienceBatch,
    settings: PpoSettings,
    random_generator: torch.Generator,
) -> UpdateResult:
    """모은 경험을 정해진 횟수만큼 반복해 쓰면서 신경망을 업데이트한다. 반복할 때마다 순서를 섞어 미니배치로
    나눈다."""
    sample_count = experience.observations.shape[0]
    minibatch_size = sample_count // settings.minibatch_count
    update_result = UpdateResult(0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(settings.epoch_count):
        shuffled_indices = torch.randperm(sample_count, generator=random_generator)
        for first_index in range(0, sample_count, minibatch_size):
            indices = shuffled_indices[first_index : first_index + minibatch_size]
            update_result = update_with_minibatch(networks, optimizer, experience, indices, settings)
    return update_result


def make_optimizer(networks: ActorCriticNetworks, settings: PpoSettings) -> torch.optim.Adam:
    return torch.optim.Adam(networks.parameters(), lr=settings.learning_rate, eps=OPTIMIZER_EPSILON)


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate
