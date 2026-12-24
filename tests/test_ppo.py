"""PPO의 계산 부분(reinforcement_learning/ppo.py)의 테스트. PyTorch가 설치돼 있지 않은 곳에서는 건너뛴다."""

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import ppo  # noqa: E402  torch가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

SEED_OF_THE_TEST = 3
NUMBER_OF_OBSERVED_VALUES = 4
NUMBER_OF_ACTION_VALUES = 2
NUMBER_OF_OBSERVATIONS = 16
SMALL_DIFFERENCE = 1e-3
LARGEST_FIRST_MEAN_OF_AN_ACTION = 0.1
HALF = 0.5
TARGET_OF_THE_SMALL_PROBLEM = 0.5
SAMPLES_OF_THE_SMALL_PROBLEM = 256
ROUNDS_OF_THE_SMALL_PROBLEM = 30
LARGEST_DISTANCE_FROM_THE_TARGET_AFTER_LEARNING = 0.15


def test_the_running_average_matches_the_mean_and_variance_of_all_values() -> None:
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    first_values = random_numbers.normal(2.0, 3.0, size=(500, 3))
    second_values = random_numbers.normal(-1.0, 0.5, size=(300, 3))
    average = ppo.RunningAverage((3,))
    average.add(first_values)
    average.add(second_values)
    all_values = numpy.concatenate([first_values, second_values])
    assert numpy.allclose(average.mean, numpy.mean(all_values, axis=0), atol=SMALL_DIFFERENCE)
    assert numpy.allclose(average.variance, numpy.var(all_values, axis=0), atol=SMALL_DIFFERENCE)


def test_normalized_values_are_cut_at_ten() -> None:
    average = ppo.RunningAverage((1,))
    average.add(numpy.array([[0.0], [1.0], [2.0]]))
    normalized = average.normalized(numpy.array([[1000.0], [-1000.0], [1.0]]))
    assert normalized[0, 0] == ppo.LARGEST_NORMALIZED_VALUE
    assert normalized[1, 0] == -ppo.LARGEST_NORMALIZED_VALUE
    assert abs(normalized[2, 0]) < SMALL_DIFFERENCE


def test_the_scale_of_the_rewards_forgets_the_sum_of_an_episode_that_ended() -> None:
    scale = ppo.ScaleOfTheRewards(number_of_environments=2, discount=HALF)
    scale.scaled(numpy.array([1.0, 1.0]), numpy.array([False, False]))
    scale.scaled(numpy.array([1.0, 1.0]), numpy.array([True, False]))
    assert scale.discounted_sums[0] == 0.0
    assert scale.discounted_sums[1] == pytest.approx(1.0 * HALF + 1.0)


def test_the_advantages_of_a_small_example_match_the_values_worked_out_by_hand() -> None:
    settings = ppo.SettingsOfPpo(discount=HALF, lambda_of_the_advantage=HALF)
    rewards = numpy.array([[1.0], [1.0], [1.0]])
    values = numpy.array([[0.0], [2.0], [4.0]])
    values_after_the_last_step = numpy.array([8.0])
    episode_ended = numpy.array([[False], [False], [False]])
    advantages, returns = ppo.advantages_and_returns(
        rewards, values, values_after_the_last_step, episode_ended, settings
    )
    # 뒤에서 앞으로: 스텝 2의 오차 = 1 + 0.5 x 8 - 4 = 1, 이득 = 1
    # 스텝 1의 오차 = 1 + 0.5 x 4 - 2 = 1, 이득 = 1 + 0.25 x 1 = 1.25
    # 스텝 0의 오차 = 1 + 0.5 x 2 - 0 = 2, 이득 = 2 + 0.25 x 1.25 = 2.3125
    assert advantages[:, 0] == pytest.approx([2.3125, 1.25, 1.0])
    assert returns[:, 0] == pytest.approx([2.3125, 3.25, 5.0])


def test_nothing_is_added_across_the_end_of_an_episode() -> None:
    settings = ppo.SettingsOfPpo(discount=HALF, lambda_of_the_advantage=HALF)
    rewards = numpy.array([[1.0], [1.0], [1.0]])
    values = numpy.array([[0.0], [2.0], [4.0]])
    values_after_the_last_step = numpy.array([8.0])
    episode_ended = numpy.array([[False], [True], [False]])
    advantages, _ = ppo.advantages_and_returns(rewards, values, values_after_the_last_step, episode_ended, settings)
    # 스텝 1에서 에피소드가 끝났다: 스텝 1의 이득 = 1 - 2 = -1 (스텝 2의 값은 더하지 않는다)
    # 스텝 0의 오차 = 1 + 0.5 x 2 - 0 = 2, 이득 = 2 + 0.25 x (-1) = 1.75
    assert advantages[:, 0] == pytest.approx([1.75, -1.0, 1.0])


def test_the_shapes_of_what_the_networks_give() -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    networks = ppo.PolicyAndValueNetworks(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES)
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES)
    distribution = networks.distribution_of_the_actions(observations)
    assert networks.value_of(observations).shape == (NUMBER_OF_OBSERVATIONS,)
    assert distribution.mean.shape == (NUMBER_OF_OBSERVATIONS, NUMBER_OF_ACTION_VALUES)
    assert torch.allclose(distribution.stddev, torch.ones_like(distribution.stddev))


def test_a_new_policy_gives_actions_near_zero() -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    networks = ppo.PolicyAndValueNetworks(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES)
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES)
    with torch.no_grad():
        largest_mean = float(torch.max(torch.abs(networks.mean_of_the_actions(observations))))
    assert largest_mean < LARGEST_FIRST_MEAN_OF_AN_ACTION


def test_the_loss_of_the_policy_uses_the_smaller_of_the_clipped_and_the_unclipped_gain() -> None:
    ratios = torch.tensor([2.0, 2.0])
    advantages = torch.tensor([1.0, -1.0])
    loss = ppo.loss_of_the_policy_for(ratios, advantages, clip_range=0.2)
    # 고르게 맞춘 이득은 +0.7071과 -0.7071이다.
    # 자르지 않은 값은 +1.4142와 -1.4142, 자른 값(비율 1.2)은 +0.8485와 -0.8485.
    # 작은 쪽은 +0.8485와 -1.4142이고 그 평균은 -0.2828이므로 손실은 +0.2828이다.
    assert float(loss) == pytest.approx(0.2828, abs=SMALL_DIFFERENCE)


def test_the_loss_of_the_value_uses_the_larger_of_the_clipped_and_the_unclipped_loss() -> None:
    old_values = torch.tensor([0.0])
    returns = torch.tensor([1.0])
    loss_when_the_new_value_overshoots = ppo.loss_of_the_value_for(torch.tensor([2.0]), old_values, returns, 0.2)
    loss_when_the_new_value_is_right = ppo.loss_of_the_value_for(torch.tensor([1.0]), old_values, returns, 0.2)
    # 예측 2.0: 자르지 않은 손실 (2 - 1)^2 = 1, 자른 예측 0.2의 손실 0.64, 큰 쪽 1의 절반 0.5
    # 예측 1.0: 자르지 않은 손실 0, 자른 예측 0.2의 손실 0.64, 큰 쪽 0.64의 절반 0.32
    assert float(loss_when_the_new_value_overshoots) == pytest.approx(0.5)
    assert float(loss_when_the_new_value_is_right) == pytest.approx(0.32)


def test_the_learning_rate_is_set_on_the_optimizer() -> None:
    networks = ppo.PolicyAndValueNetworks(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES)
    optimizer = ppo.optimizer_for(networks, ppo.SettingsOfPpo())
    ppo.set_the_learning_rate(optimizer, 1e-5)
    for group_of_parameters in optimizer.param_groups:
        assert group_of_parameters["lr"] == pytest.approx(1e-5)


def experience_of_the_small_problem(networks: ppo.PolicyAndValueNetworks) -> ppo.CollectedExperience:
    """관측은 언제나 0이고, 행동이 0.5에 가까울수록 보상이 큰 한 스텝짜리 문제에서 경험을 모은다."""
    observations = torch.zeros(SAMPLES_OF_THE_SMALL_PROBLEM, 1)
    with torch.no_grad():
        distribution = networks.distribution_of_the_actions(observations)
        actions = distribution.sample()
        logarithms = distribution.log_prob(actions).sum(dim=1)
        values = networks.value_of(observations)
    rewards = -((actions[:, 0] - TARGET_OF_THE_SMALL_PROBLEM) ** 2)
    return ppo.CollectedExperience(
        observations=observations,
        actions=actions,
        logarithms_of_the_probabilities=logarithms,
        values=values,
        advantages=rewards - values,
        returns=rewards,
    )


def test_the_updates_move_the_policy_toward_the_better_action() -> None:
    torch.manual_seed(SEED_OF_THE_TEST)
    random_numbers = torch.Generator().manual_seed(SEED_OF_THE_TEST)
    settings = ppo.SettingsOfPpo(number_of_minibatches=4, number_of_epochs=4)
    networks = ppo.PolicyAndValueNetworks(1, 1)
    optimizer = ppo.optimizer_for(networks, settings)
    for _ in range(ROUNDS_OF_THE_SMALL_PROBLEM):
        experience = experience_of_the_small_problem(networks)
        result = ppo.update_the_networks(networks, optimizer, experience, settings, random_numbers)
    with torch.no_grad():
        mean_of_the_action = float(networks.mean_of_the_actions(torch.zeros(1, 1))[0, 0])
    assert abs(mean_of_the_action - TARGET_OF_THE_SMALL_PROBLEM) < LARGEST_DISTANCE_FROM_THE_TARGET_AFTER_LEARNING
    assert numpy.isfinite(result.loss_of_the_policy)
    assert numpy.isfinite(result.loss_of_the_value)
    assert 0.0 <= result.fraction_of_clipped_ratios <= 1.0
