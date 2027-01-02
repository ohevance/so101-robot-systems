"""PPO의 계산 부분(reinforcement_learning/ppo.py)의 테스트. PyTorch가 설치돼 있지 않은 곳에서는 건너뛴다."""

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import ppo  # noqa: E402  torch가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

TEST_SEED = 3
OBSERVATION_SIZE = 4
ACTION_SIZE = 2
OBSERVATION_COUNT = 16
SMALL_DIFFERENCE = 1e-3
MAX_FIRST_ACTION_MEAN = 0.1
HALF = 0.5
SMALL_PROBLEM_TARGET = 0.5
SMALL_PROBLEM_SAMPLES = 256
SMALL_PROBLEM_ROUNDS = 30
MAX_ERROR_AFTER_TRAINING = 0.15


def test_running_statistics_match_mean_and_variance_of_all_values() -> None:
    random_generator = numpy.random.default_rng(TEST_SEED)
    first_values = random_generator.normal(2.0, 3.0, size=(500, 3))
    second_values = random_generator.normal(-1.0, 0.5, size=(300, 3))
    running_statistics = ppo.RunningStatistics((3,))
    running_statistics.update(first_values)
    running_statistics.update(second_values)
    all_values = numpy.concatenate([first_values, second_values])
    assert numpy.allclose(running_statistics.mean, numpy.mean(all_values, axis=0), atol=SMALL_DIFFERENCE)
    assert numpy.allclose(running_statistics.variance, numpy.var(all_values, axis=0), atol=SMALL_DIFFERENCE)


def test_normalized_values_are_clipped_at_ten() -> None:
    running_statistics = ppo.RunningStatistics((1,))
    running_statistics.update(numpy.array([[0.0], [1.0], [2.0]]))
    normalized = running_statistics.normalize(numpy.array([[1000.0], [-1000.0], [1.0]]))
    assert normalized[0, 0] == ppo.MAX_NORMALIZED_VALUE
    assert normalized[1, 0] == -ppo.MAX_NORMALIZED_VALUE
    assert abs(normalized[2, 0]) < SMALL_DIFFERENCE


def test_reward_scaler_resets_sum_after_episode_end() -> None:
    scale = ppo.RewardScaler(environment_count=2, discount=HALF)
    scale.scale(numpy.array([1.0, 1.0]), numpy.array([False, False]))
    scale.scale(numpy.array([1.0, 1.0]), numpy.array([True, False]))
    assert scale.discounted_sums[0] == 0.0
    assert scale.discounted_sums[1] == pytest.approx(1.0 * HALF + 1.0)


def test_advantages_match_hand_calculated_example() -> None:
    settings = ppo.PpoSettings(discount=HALF, gae_lambda=HALF)
    rewards = numpy.array([[1.0], [1.0], [1.0]])
    values = numpy.array([[0.0], [2.0], [4.0]])
    final_values = numpy.array([8.0])
    is_episode_ended = numpy.array([[False], [False], [False]])
    advantages, returns = ppo.compute_advantages_and_returns(rewards, values, final_values, is_episode_ended, settings)
    # 뒤에서 앞으로: 스텝 2의 오차 = 1 + 0.5 x 8 - 4 = 1, 어드밴티지 = 1
    # 스텝 1의 오차 = 1 + 0.5 x 4 - 2 = 1, 어드밴티지 = 1 + 0.25 x 1 = 1.25
    # 스텝 0의 오차 = 1 + 0.5 x 2 - 0 = 2, 어드밴티지 = 2 + 0.25 x 1.25 = 2.3125
    assert advantages[:, 0] == pytest.approx([2.3125, 1.25, 1.0])
    assert returns[:, 0] == pytest.approx([2.3125, 3.25, 5.0])


def test_advantages_do_not_cross_episode_end() -> None:
    settings = ppo.PpoSettings(discount=HALF, gae_lambda=HALF)
    rewards = numpy.array([[1.0], [1.0], [1.0]])
    values = numpy.array([[0.0], [2.0], [4.0]])
    final_values = numpy.array([8.0])
    is_episode_ended = numpy.array([[False], [True], [False]])
    advantages, _ = ppo.compute_advantages_and_returns(rewards, values, final_values, is_episode_ended, settings)
    # 스텝 1에서 에피소드가 끝났다: 스텝 1의 어드밴티지 = 1 - 2 = -1 (스텝 2의 값은 더하지 않는다)
    # 스텝 0의 오차 = 1 + 0.5 x 2 - 0 = 2, 어드밴티지 = 2 + 0.25 x (-1) = 1.75
    assert advantages[:, 0] == pytest.approx([1.75, -1.0, 1.0])


def test_network_output_shapes() -> None:
    torch.manual_seed(TEST_SEED)
    networks = ppo.ActorCriticNetworks(OBSERVATION_SIZE, ACTION_SIZE)
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE)
    distribution = networks.make_action_distribution(observations)
    assert networks.predict_value(observations).shape == (OBSERVATION_COUNT,)
    assert distribution.mean.shape == (OBSERVATION_COUNT, ACTION_SIZE)
    assert torch.allclose(distribution.stddev, torch.ones_like(distribution.stddev))


def test_new_policy_gives_actions_near_zero() -> None:
    torch.manual_seed(TEST_SEED)
    networks = ppo.ActorCriticNetworks(OBSERVATION_SIZE, ACTION_SIZE)
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE)
    with torch.no_grad():
        max_mean = float(torch.max(torch.abs(networks.predict_action_mean(observations))))
    assert max_mean < MAX_FIRST_ACTION_MEAN


def test_policy_loss_uses_smaller_objective() -> None:
    ratios = torch.tensor([2.0, 2.0])
    advantages = torch.tensor([1.0, -1.0])
    loss = ppo.compute_policy_loss(ratios, advantages, clip_range=0.2)
    # 정규화한 어드밴티지는 +0.7071과 -0.7071이다.
    # 제한하지 않은 값은 +1.4142와 -1.4142, 제한한 값(비율 1.2)은 +0.8485와 -0.8485다.
    # 작은 쪽은 +0.8485와 -1.4142이고 그 평균은 -0.2828이므로 손실은 +0.2828이다.
    assert float(loss) == pytest.approx(0.2828, abs=SMALL_DIFFERENCE)


def test_value_loss_uses_larger_loss() -> None:
    old_values = torch.tensor([0.0])
    returns = torch.tensor([1.0])
    loss_at_overshoot = ppo.compute_value_loss(torch.tensor([2.0]), old_values, returns, 0.2)
    loss_at_correct_value = ppo.compute_value_loss(torch.tensor([1.0]), old_values, returns, 0.2)
    # 예측 2.0: 제한하지 않은 손실 (2 - 1)^2 = 1, 제한한 예측 0.2의 손실 0.64, 큰 값 1의 절반 0.5
    # 예측 1.0: 제한하지 않은 손실 0, 제한한 예측 0.2의 손실 0.64, 큰 값 0.64의 절반 0.32
    assert float(loss_at_overshoot) == pytest.approx(0.5)
    assert float(loss_at_correct_value) == pytest.approx(0.32)


def test_learning_rate_is_set_on_optimizer() -> None:
    networks = ppo.ActorCriticNetworks(OBSERVATION_SIZE, ACTION_SIZE)
    optimizer = ppo.make_optimizer(networks, ppo.PpoSettings())
    ppo.set_learning_rate(optimizer, 1e-5)
    for parameter_group in optimizer.param_groups:
        assert parameter_group["lr"] == pytest.approx(1e-5)


def make_small_problem_experience(networks: ppo.ActorCriticNetworks) -> ppo.ExperienceBatch:
    """관측은 항상 0이고, 명령이 0.5에 가까울수록 보상이 큰 한 스텝짜리 문제에서 경험을 모은다."""
    observations = torch.zeros(SMALL_PROBLEM_SAMPLES, 1)
    with torch.no_grad():
        distribution = networks.make_action_distribution(observations)
        actions = distribution.sample()
        log_probabilities = distribution.log_prob(actions).sum(dim=1)
        values = networks.predict_value(observations)
    rewards = -((actions[:, 0] - SMALL_PROBLEM_TARGET) ** 2)
    return ppo.ExperienceBatch(
        observations=observations,
        actions=actions,
        log_probabilities=log_probabilities,
        values=values,
        advantages=rewards - values,
        returns=rewards,
    )


def test_updates_move_policy_toward_better_action() -> None:
    torch.manual_seed(TEST_SEED)
    random_generator = torch.Generator().manual_seed(TEST_SEED)
    settings = ppo.PpoSettings(minibatch_count=4, epoch_count=4)
    networks = ppo.ActorCriticNetworks(1, 1)
    optimizer = ppo.make_optimizer(networks, settings)
    for _ in range(SMALL_PROBLEM_ROUNDS):
        experience = make_small_problem_experience(networks)
        result = ppo.update_networks(networks, optimizer, experience, settings, random_generator)
    with torch.no_grad():
        action_mean = float(networks.predict_action_mean(torch.zeros(1, 1))[0, 0])
    assert abs(action_mean - SMALL_PROBLEM_TARGET) < MAX_ERROR_AFTER_TRAINING
    assert numpy.isfinite(result.policy_loss)
    assert numpy.isfinite(result.value_loss)
    assert 0.0 <= result.clipped_fraction <= 1.0
