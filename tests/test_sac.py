"""SAC의 계산 부분(reinforcement_learning/sac.py)의 테스트. PyTorch가 설치돼 있지 않은 곳에서는 건너뛴다."""

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import sac  # noqa: E402  torch가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

TEST_SEED = 3
OBSERVATION_SIZE = 4
ACTION_SIZE = 2
OBSERVATION_COUNT = 16
SMALL_DIFFERENCE = 1e-4
SMALL_MEMORY_CAPACITY = 3
STEPS_ADDED_TO_SMALL_BUFFER = 5
TEST_BATCH_SIZE = 8
TEST_REWARD = 0.5
NEXT_OBSERVATION_SCALE = 2.0
ONLINE_WEIGHT_VALUE = 1.0
TARGET_WEIGHT_VALUE = 0.0
ENTROPY_NO_POLICY_REACHES = 100.0
VERY_LOW_ENTROPY = -100.0
SMALL_PROBLEM_TARGET = 0.5
SMALL_PROBLEM_BUFFER_STEPS = 512
SMALL_PROBLEM_BATCH_SIZE = 64
SMALL_PROBLEM_UPDATES = 600
MAX_ERROR_AFTER_TRAINING = 0.15
TEST_FIXED_ENTROPY_COEFFICIENT = 0.2
TEST_LEARNING_RATE_FRACTION = 0.25
CPU = torch.device("cpu")


def make_test_networks() -> sac.SacNetworks:
    torch.manual_seed(TEST_SEED)
    return sac.SacNetworks(OBSERVATION_SIZE, ACTION_SIZE, CPU)


def make_test_batch(*, is_terminated: bool) -> sac.ReplayBatch:
    random_generator = torch.Generator().manual_seed(TEST_SEED)
    return sac.ReplayBatch(
        observations=torch.randn(TEST_BATCH_SIZE, OBSERVATION_SIZE, generator=random_generator),
        actions=torch.rand(TEST_BATCH_SIZE, ACTION_SIZE, generator=random_generator) * 2.0 - 1.0,
        rewards=torch.full((TEST_BATCH_SIZE,), TEST_REWARD),
        next_observations=torch.randn(TEST_BATCH_SIZE, OBSERVATION_SIZE, generator=random_generator),
        is_terminated=torch.full((TEST_BATCH_SIZE,), float(is_terminated)),
    )


def test_sampled_actions_stay_between_minus_one_and_one() -> None:
    networks = make_test_networks()
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE) * 10.0
    actions, log_probabilities = networks.policy.sample_actions(observations)
    assert actions.shape == (OBSERVATION_COUNT, ACTION_SIZE)
    assert log_probabilities.shape == (OBSERVATION_COUNT, 1)
    assert float(actions.detach().abs().max()) <= 1.0


def test_log_standard_deviation_stays_within_range() -> None:
    networks = make_test_networks()
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE) * 1000.0
    with torch.no_grad():
        _, log_standard_deviation = networks.policy.predict_mean_and_log_standard_deviation(observations)
    assert float(log_standard_deviation.min()) >= sac.MIN_LOG_STANDARD_DEVIATION
    assert float(log_standard_deviation.max()) <= sac.MAX_LOG_STANDARD_DEVIATION


def test_log_probability_matches_hand_calculation() -> None:
    networks = make_test_networks()
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE)
    with torch.no_grad():
        actions, log_probabilities = networks.policy.sample_actions(observations)
        mean, deviation_logarithm = networks.policy.predict_mean_and_log_standard_deviation(observations)
    deviation = numpy.exp(deviation_logarithm.numpy().astype(numpy.float64))
    unsquashed_actions = numpy.arctanh(actions.numpy().astype(numpy.float64))
    normalized_distance = (unsquashed_actions - mean.numpy()) / deviation
    normal_density_logarithm = -0.5 * normalized_distance**2 - numpy.log(deviation) - 0.5 * numpy.log(2.0 * numpy.pi)
    squash_residual = numpy.log(1.0 - actions.numpy().astype(numpy.float64) ** 2 + sac.LOG_EPSILON)
    expected_value = (normal_density_logarithm - squash_residual).sum(axis=1, keepdims=True)
    assert numpy.max(numpy.abs(log_probabilities.numpy() - expected_value)) < SMALL_DIFFERENCE * 100.0


def test_noise_free_actions_are_squashed_mean() -> None:
    networks = make_test_networks()
    observations = torch.randn(OBSERVATION_COUNT, OBSERVATION_SIZE)
    with torch.no_grad():
        mean, _ = networks.policy.predict_mean_and_log_standard_deviation(observations)
        actions = networks.policy.predict_actions_without_noise(observations)
    assert torch.allclose(actions, torch.tanh(mean))


def test_full_replay_buffer_overwrites_oldest_step() -> None:
    replay_buffer = sac.ReplayBuffer(SMALL_MEMORY_CAPACITY, OBSERVATION_SIZE, ACTION_SIZE)
    for step_number in range(STEPS_ADDED_TO_SMALL_BUFFER):
        observation = numpy.full(OBSERVATION_SIZE, float(step_number), dtype=numpy.float32)
        action = numpy.zeros(ACTION_SIZE, dtype=numpy.float32)
        replay_buffer.add(observation, action, float(step_number), observation, is_terminated=False)
    assert replay_buffer.stored_step_count == SMALL_MEMORY_CAPACITY
    # 다섯 스텝(0, 1, 2, 3, 4)을 세 칸에 넣으면 0과 1의 위치를 3과 4가 덮어쓴다.
    assert sorted(replay_buffer.rewards.tolist()) == [2.0, 3.0, 4.0]


def test_sampled_batch_has_requested_size_and_only_stored_steps() -> None:
    replay_buffer = sac.ReplayBuffer(OBSERVATION_COUNT, OBSERVATION_SIZE, ACTION_SIZE)
    observation = numpy.ones(OBSERVATION_SIZE, dtype=numpy.float32)
    action = numpy.ones(ACTION_SIZE, dtype=numpy.float32)
    next_observation = observation * NEXT_OBSERVATION_SCALE
    replay_buffer.add(observation, action, TEST_REWARD, next_observation, is_terminated=True)
    random_generator = numpy.random.default_rng(TEST_SEED)
    batch = replay_buffer.sample_batch(TEST_BATCH_SIZE, random_generator, CPU)
    assert batch.observations.shape == (TEST_BATCH_SIZE, OBSERVATION_SIZE)
    assert batch.actions.shape == (TEST_BATCH_SIZE, ACTION_SIZE)
    # 저장한 스텝이 하나뿐이므로, 고른 8개가 모두 그 스텝이어야 한다(빈 칸은 고르지 않는다).
    assert torch.all(batch.rewards == TEST_REWARD)
    assert torch.all(batch.next_observations == NEXT_OBSERVATION_SCALE)
    assert torch.all(batch.is_terminated == 1.0)


def test_target_of_terminated_step_is_its_reward() -> None:
    networks = make_test_networks()
    targets = sac.compute_action_value_targets(networks, make_test_batch(is_terminated=True), sac.SacSettings())
    assert targets.shape == (TEST_BATCH_SIZE,)
    assert torch.allclose(targets, torch.full((TEST_BATCH_SIZE,), TEST_REWARD))


def test_target_of_continuing_step_matches_hand_calculation() -> None:
    networks = make_test_networks()
    settings = sac.SacSettings()
    batch = make_test_batch(is_terminated=False)
    torch.manual_seed(TEST_SEED)
    targets = sac.compute_action_value_targets(networks, batch, settings)

    torch.manual_seed(TEST_SEED)
    with torch.no_grad():
        next_actions, next_log_probabilities = networks.policy.sample_actions(batch.next_observations)
        first_value = networks.first_target.predict_value(batch.next_observations, next_actions)
        second_value = networks.second_target.predict_value(batch.next_observations, next_actions)
    # 엔트로피 계수의 로그가 0에서 시작하므로 계수는 1이다.
    next_value = torch.min(first_value, second_value) - 1.0 * next_log_probabilities
    expected_value = TEST_REWARD + settings.discount * next_value.squeeze(1)
    assert torch.allclose(targets, expected_value, atol=SMALL_DIFFERENCE)


def test_target_networks_move_slightly_toward_online_networks() -> None:
    networks = make_test_networks()
    settings = sac.SacSettings()
    with torch.no_grad():
        for weights in networks.first_action_value.parameters():
            weights.fill_(ONLINE_WEIGHT_VALUE)
        for weights in networks.first_target.parameters():
            weights.fill_(TARGET_WEIGHT_VALUE)
    sac.update_target_networks(networks, settings)
    for weights in networks.first_target.parameters():
        assert torch.allclose(weights, torch.full_like(weights, settings.target_update_rate))


def test_entropy_coefficient_grows_when_entropy_is_below_target() -> None:
    networks = make_test_networks()
    networks.target_entropy = ENTROPY_NO_POLICY_REACHES
    settings = sac.SacSettings()
    optimizers = sac.make_optimizers(networks, settings)
    coefficient_before = float(networks.get_entropy_coefficient())
    sac.update_entropy_coefficient(networks, optimizers, make_test_batch(is_terminated=False), settings)
    assert float(networks.get_entropy_coefficient()) > coefficient_before


def test_entropy_coefficient_shrinks_when_entropy_is_above_target() -> None:
    networks = make_test_networks()
    networks.target_entropy = VERY_LOW_ENTROPY
    settings = sac.SacSettings()
    optimizers = sac.make_optimizers(networks, settings)
    coefficient_before = float(networks.get_entropy_coefficient())
    sac.update_entropy_coefficient(networks, optimizers, make_test_batch(is_terminated=False), settings)
    assert float(networks.get_entropy_coefficient()) < coefficient_before


def test_policy_is_updated_every_second_step() -> None:
    networks = make_test_networks()
    settings = sac.SacSettings()
    optimizers = sac.make_optimizers(networks, settings)
    batch = make_test_batch(is_terminated=False)
    nan_value = float("nan")
    result = sac.UpdateResult(nan_value, nan_value, nan_value, nan_value, nan_value)
    weights_before = networks.policy.mean_layer.weight.detach().clone()

    result = sac.update_networks(networks, optimizers, batch, settings, 1, result)
    assert torch.equal(networks.policy.mean_layer.weight.detach(), weights_before)
    assert numpy.isnan(result.policy_loss)

    result = sac.update_networks(networks, optimizers, batch, settings, 2, result)
    assert not torch.equal(networks.policy.mean_layer.weight.detach(), weights_before)
    assert not numpy.isnan(result.policy_loss)


def test_updates_move_policy_toward_better_action() -> None:
    """관측이 하나뿐이고 한 스텝에 끝나는 작은 문제. 보상은 명령이 0.5에 가까울수록 크다.

    업데이트를 600번 하므로 스레드를 1개로 정한다. 코어보다 스레드가 많으면 서로 기다리느라 몇십 배 느려진다.
    """
    torch.set_num_threads(1)
    torch.manual_seed(TEST_SEED)
    random_generator = numpy.random.default_rng(TEST_SEED)
    settings = sac.SacSettings(batch_size=SMALL_PROBLEM_BATCH_SIZE)
    networks = sac.SacNetworks(1, 1, CPU)
    optimizers = sac.make_optimizers(networks, settings)
    replay_buffer = sac.ReplayBuffer(SMALL_PROBLEM_BUFFER_STEPS, 1, 1)
    observation = numpy.zeros(1, dtype=numpy.float32)
    for _ in range(SMALL_PROBLEM_BUFFER_STEPS):
        action = random_generator.uniform(-1.0, 1.0, size=1).astype(numpy.float32)
        reward = -float((action[0] - SMALL_PROBLEM_TARGET) ** 2)
        replay_buffer.add(observation, action, reward, observation, is_terminated=True)

    nan_value = float("nan")
    result = sac.UpdateResult(nan_value, nan_value, nan_value, nan_value, nan_value)
    for step_number in range(1, SMALL_PROBLEM_UPDATES + 1):
        batch = replay_buffer.sample_batch(settings.batch_size, random_generator, CPU)
        result = sac.update_networks(networks, optimizers, batch, settings, step_number, result)

    with torch.no_grad():
        predicted_action = float(networks.policy.predict_actions_without_noise(torch.zeros(1, 1))[0, 0])
    assert abs(predicted_action - SMALL_PROBLEM_TARGET) < MAX_ERROR_AFTER_TRAINING


def test_fixed_entropy_coefficient_is_not_updated() -> None:
    networks = make_test_networks()
    networks.target_entropy = ENTROPY_NO_POLICY_REACHES
    settings = sac.SacSettings(fixed_entropy_coefficient=TEST_FIXED_ENTROPY_COEFFICIENT)
    optimizers = sac.make_optimizers(networks, settings)
    sac.fix_entropy_coefficient(networks, TEST_FIXED_ENTROPY_COEFFICIENT)
    sac.update_entropy_coefficient(networks, optimizers, make_test_batch(is_terminated=False), settings)
    assert float(networks.get_entropy_coefficient()) == pytest.approx(TEST_FIXED_ENTROPY_COEFFICIENT)


def test_all_three_learning_rates_are_scaled() -> None:
    settings = sac.SacSettings()
    optimizers = sac.make_optimizers(make_test_networks(), settings)
    sac.set_learning_rates(optimizers, settings, TEST_LEARNING_RATE_FRACTION)
    policy_rate = optimizers.policy_optimizer.param_groups[0]["lr"]
    action_value_rate = optimizers.action_value_optimizer.param_groups[0]["lr"]
    entropy_coefficient_rate = optimizers.entropy_coefficient_optimizer.param_groups[0]["lr"]
    fraction = TEST_LEARNING_RATE_FRACTION
    assert policy_rate == pytest.approx(settings.policy_learning_rate * fraction)
    assert action_value_rate == pytest.approx(settings.action_value_learning_rate * fraction)
    assert entropy_coefficient_rate == pytest.approx(settings.action_value_learning_rate * fraction)
