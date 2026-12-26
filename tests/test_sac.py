"""SAC의 계산 부분(reinforcement_learning/sac.py)의 테스트. PyTorch가 설치돼 있지 않은 곳에서는 건너뛴다."""

import pytest

numpy = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

import sac  # noqa: E402  torch가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

SEED_OF_THE_TEST = 3
NUMBER_OF_OBSERVED_VALUES = 4
NUMBER_OF_ACTION_VALUES = 2
NUMBER_OF_OBSERVATIONS = 16
SMALL_DIFFERENCE = 1e-4
CAPACITY_OF_THE_SMALL_MEMORY = 3
STEPS_PUT_INTO_THE_SMALL_MEMORY = 5
SIZE_OF_THE_TEST_BATCH = 8
REWARD_OF_THE_TEST = 0.5
SCALE_OF_THE_NEXT_OBSERVATION = 2.0
VALUE_OF_THE_LEARNING_WEIGHTS = 1.0
VALUE_OF_THE_TARGET_WEIGHTS = 0.0
ENTROPY_NO_POLICY_REACHES = 100.0
ENTROPY_EVERY_POLICY_EXCEEDS = -100.0
TARGET_OF_THE_SMALL_PROBLEM = 0.5
STEPS_IN_THE_MEMORY_OF_THE_SMALL_PROBLEM = 512
SIZE_OF_A_BATCH_OF_THE_SMALL_PROBLEM = 64
UPDATES_OF_THE_SMALL_PROBLEM = 600
LARGEST_DISTANCE_FROM_THE_TARGET_AFTER_LEARNING = 0.15
FIXED_ENTROPY_COEFFICIENT_OF_THE_TEST = 0.2
FRACTION_OF_THE_LEARNING_RATES_IN_THE_TEST = 0.25
CPU = torch.device("cpu")


def networks_of_the_test() -> sac.NetworksOfSac:
    torch.manual_seed(SEED_OF_THE_TEST)
    return sac.NetworksOfSac(NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES, CPU)


def batch_of_the_test(*, ended_by_itself: bool) -> sac.BatchOfExperience:
    random_numbers = torch.Generator().manual_seed(SEED_OF_THE_TEST)
    return sac.BatchOfExperience(
        observations=torch.randn(SIZE_OF_THE_TEST_BATCH, NUMBER_OF_OBSERVED_VALUES, generator=random_numbers),
        actions=torch.rand(SIZE_OF_THE_TEST_BATCH, NUMBER_OF_ACTION_VALUES, generator=random_numbers) * 2.0 - 1.0,
        rewards=torch.full((SIZE_OF_THE_TEST_BATCH,), REWARD_OF_THE_TEST),
        next_observations=torch.randn(SIZE_OF_THE_TEST_BATCH, NUMBER_OF_OBSERVED_VALUES, generator=random_numbers),
        ended_by_itself=torch.full((SIZE_OF_THE_TEST_BATCH,), float(ended_by_itself)),
    )


def test_sampled_actions_stay_between_minus_one_and_one() -> None:
    networks = networks_of_the_test()
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES) * 10.0
    actions, logarithms = networks.policy.sampled_actions(observations)
    assert actions.shape == (NUMBER_OF_OBSERVATIONS, NUMBER_OF_ACTION_VALUES)
    assert logarithms.shape == (NUMBER_OF_OBSERVATIONS, 1)
    assert float(actions.detach().abs().max()) <= 1.0


def test_the_logarithm_of_the_standard_deviation_stays_inside_its_range() -> None:
    networks = networks_of_the_test()
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES) * 1000.0
    with torch.no_grad():
        _, logarithm = networks.policy.mean_and_logarithm_of_the_standard_deviation(observations)
    assert float(logarithm.min()) >= sac.LOWEST_LOGARITHM_OF_THE_STANDARD_DEVIATION
    assert float(logarithm.max()) <= sac.HIGHEST_LOGARITHM_OF_THE_STANDARD_DEVIATION


def test_the_logarithm_of_the_probability_matches_the_value_worked_out_by_hand() -> None:
    networks = networks_of_the_test()
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES)
    with torch.no_grad():
        actions, logarithms = networks.policy.sampled_actions(observations)
        mean, logarithm_of_the_deviation = networks.policy.mean_and_logarithm_of_the_standard_deviation(observations)
    deviation = numpy.exp(logarithm_of_the_deviation.numpy().astype(numpy.float64))
    values_before_the_squash = numpy.arctanh(actions.numpy().astype(numpy.float64))
    distance_in_deviations = (values_before_the_squash - mean.numpy()) / deviation
    logarithm_of_the_normal_density = (
        -0.5 * distance_in_deviations**2 - numpy.log(deviation) - 0.5 * numpy.log(2.0 * numpy.pi)
    )
    correction_of_the_squash = numpy.log(
        1.0 - actions.numpy().astype(numpy.float64) ** 2 + sac.SMALL_NUMBER_INSIDE_THE_LOGARITHM
    )
    by_hand = (logarithm_of_the_normal_density - correction_of_the_squash).sum(axis=1, keepdims=True)
    assert numpy.max(numpy.abs(logarithms.numpy() - by_hand)) < SMALL_DIFFERENCE * 100.0


def test_actions_without_noise_are_the_squashed_mean() -> None:
    networks = networks_of_the_test()
    observations = torch.randn(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES)
    with torch.no_grad():
        mean, _ = networks.policy.mean_and_logarithm_of_the_standard_deviation(observations)
        actions = networks.policy.actions_without_noise(observations)
    assert torch.allclose(actions, torch.tanh(mean))


def test_the_memory_overwrites_the_oldest_step_when_it_is_full() -> None:
    memory = sac.MemoryOfExperience(CAPACITY_OF_THE_SMALL_MEMORY, NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES)
    for number_of_the_step in range(STEPS_PUT_INTO_THE_SMALL_MEMORY):
        observation = numpy.full(NUMBER_OF_OBSERVED_VALUES, float(number_of_the_step), dtype=numpy.float32)
        action = numpy.zeros(NUMBER_OF_ACTION_VALUES, dtype=numpy.float32)
        memory.add(observation, action, float(number_of_the_step), observation, ended_by_itself=False)
    assert memory.number_of_stored_steps == CAPACITY_OF_THE_SMALL_MEMORY
    # 다섯 스텝(0, 1, 2, 3, 4)을 세 칸에 넣으면 0과 1의 자리를 3과 4가 덮어쓴다.
    assert sorted(memory.rewards.tolist()) == [2.0, 3.0, 4.0]


def test_a_random_batch_has_the_asked_size_and_only_stored_steps() -> None:
    memory = sac.MemoryOfExperience(NUMBER_OF_OBSERVATIONS, NUMBER_OF_OBSERVED_VALUES, NUMBER_OF_ACTION_VALUES)
    observation = numpy.ones(NUMBER_OF_OBSERVED_VALUES, dtype=numpy.float32)
    action = numpy.ones(NUMBER_OF_ACTION_VALUES, dtype=numpy.float32)
    next_observation = observation * SCALE_OF_THE_NEXT_OBSERVATION
    memory.add(observation, action, REWARD_OF_THE_TEST, next_observation, ended_by_itself=True)
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    batch = memory.random_batch(SIZE_OF_THE_TEST_BATCH, random_numbers, CPU)
    assert batch.observations.shape == (SIZE_OF_THE_TEST_BATCH, NUMBER_OF_OBSERVED_VALUES)
    assert batch.actions.shape == (SIZE_OF_THE_TEST_BATCH, NUMBER_OF_ACTION_VALUES)
    # 넣은 스텝이 하나뿐이니, 뽑힌 여덟 개가 모두 그 스텝이어야 한다(빈 칸은 뽑히지 않는다).
    assert torch.all(batch.rewards == REWARD_OF_THE_TEST)
    assert torch.all(batch.next_observations == SCALE_OF_THE_NEXT_OBSERVATION)
    assert torch.all(batch.ended_by_itself == 1.0)


def test_the_target_of_a_step_that_ended_by_itself_is_its_reward() -> None:
    networks = networks_of_the_test()
    targets = sac.targets_of_the_action_values(networks, batch_of_the_test(ended_by_itself=True), sac.SettingsOfSac())
    assert targets.shape == (SIZE_OF_THE_TEST_BATCH,)
    assert torch.allclose(targets, torch.full((SIZE_OF_THE_TEST_BATCH,), REWARD_OF_THE_TEST))


def test_the_target_of_a_step_that_goes_on_matches_the_value_worked_out_by_hand() -> None:
    networks = networks_of_the_test()
    settings = sac.SettingsOfSac()
    batch = batch_of_the_test(ended_by_itself=False)
    torch.manual_seed(SEED_OF_THE_TEST)
    targets = sac.targets_of_the_action_values(networks, batch, settings)

    torch.manual_seed(SEED_OF_THE_TEST)
    with torch.no_grad():
        next_actions, next_logarithms = networks.policy.sampled_actions(batch.next_observations)
        first_value = networks.first_target.value_of(batch.next_observations, next_actions)
        second_value = networks.second_target.value_of(batch.next_observations, next_actions)
    # 엔트로피 계수의 로그가 0에서 시작하므로 계수는 1이다.
    value_of_the_next_step = torch.min(first_value, second_value) - 1.0 * next_logarithms
    by_hand = REWARD_OF_THE_TEST + settings.discount * value_of_the_next_step.squeeze(1)
    assert torch.allclose(targets, by_hand, atol=SMALL_DIFFERENCE)


def test_the_target_networks_move_a_small_step_toward_the_learning_networks() -> None:
    networks = networks_of_the_test()
    settings = sac.SettingsOfSac()
    with torch.no_grad():
        for weights in networks.first_action_value.parameters():
            weights.fill_(VALUE_OF_THE_LEARNING_WEIGHTS)
        for weights in networks.first_target.parameters():
            weights.fill_(VALUE_OF_THE_TARGET_WEIGHTS)
    sac.move_the_target_networks(networks, settings)
    for weights in networks.first_target.parameters():
        assert torch.allclose(weights, torch.full_like(weights, settings.step_of_the_target_networks))


def test_the_entropy_coefficient_grows_when_the_entropy_is_below_its_target() -> None:
    networks = networks_of_the_test()
    networks.target_entropy = ENTROPY_NO_POLICY_REACHES
    settings = sac.SettingsOfSac()
    optimizers = sac.optimizers_for(networks, settings)
    coefficient_before = float(networks.entropy_coefficient())
    sac.update_the_entropy_coefficient(networks, optimizers, batch_of_the_test(ended_by_itself=False), settings)
    assert float(networks.entropy_coefficient()) > coefficient_before


def test_the_entropy_coefficient_shrinks_when_the_entropy_is_above_its_target() -> None:
    networks = networks_of_the_test()
    networks.target_entropy = ENTROPY_EVERY_POLICY_EXCEEDS
    settings = sac.SettingsOfSac()
    optimizers = sac.optimizers_for(networks, settings)
    coefficient_before = float(networks.entropy_coefficient())
    sac.update_the_entropy_coefficient(networks, optimizers, batch_of_the_test(ended_by_itself=False), settings)
    assert float(networks.entropy_coefficient()) < coefficient_before


def test_the_policy_is_updated_only_on_every_second_step() -> None:
    networks = networks_of_the_test()
    settings = sac.SettingsOfSac()
    optimizers = sac.optimizers_for(networks, settings)
    batch = batch_of_the_test(ended_by_itself=False)
    not_a_number = float("nan")
    result = sac.ResultOfAnUpdate(not_a_number, not_a_number, not_a_number, not_a_number, not_a_number)
    weights_before = networks.policy.layer_of_the_mean.weight.detach().clone()

    result = sac.update_the_networks(networks, optimizers, batch, settings, 1, result)
    assert torch.equal(networks.policy.layer_of_the_mean.weight.detach(), weights_before)
    assert numpy.isnan(result.loss_of_the_policy)

    result = sac.update_the_networks(networks, optimizers, batch, settings, 2, result)
    assert not torch.equal(networks.policy.layer_of_the_mean.weight.detach(), weights_before)
    assert not numpy.isnan(result.loss_of_the_policy)


def test_the_updates_move_the_policy_toward_the_better_action() -> None:
    """관측이 하나뿐이고 한 스텝에 끝나는 작은 문제. 보상은 행동이 0.5에 가까울수록 크다.

    갱신을 600번 하므로 스레드를 1개로 정한다. 코어보다 많은 스레드가 서로 기다리면 몇십 배 느려진다.
    """
    torch.set_num_threads(1)
    torch.manual_seed(SEED_OF_THE_TEST)
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    settings = sac.SettingsOfSac(size_of_a_batch=SIZE_OF_A_BATCH_OF_THE_SMALL_PROBLEM)
    networks = sac.NetworksOfSac(1, 1, CPU)
    optimizers = sac.optimizers_for(networks, settings)
    memory = sac.MemoryOfExperience(STEPS_IN_THE_MEMORY_OF_THE_SMALL_PROBLEM, 1, 1)
    observation = numpy.zeros(1, dtype=numpy.float32)
    for _ in range(STEPS_IN_THE_MEMORY_OF_THE_SMALL_PROBLEM):
        action = random_numbers.uniform(-1.0, 1.0, size=1).astype(numpy.float32)
        reward = -float((action[0] - TARGET_OF_THE_SMALL_PROBLEM) ** 2)
        memory.add(observation, action, reward, observation, ended_by_itself=True)

    not_a_number = float("nan")
    result = sac.ResultOfAnUpdate(not_a_number, not_a_number, not_a_number, not_a_number, not_a_number)
    for number_of_the_step in range(1, UPDATES_OF_THE_SMALL_PROBLEM + 1):
        batch = memory.random_batch(settings.size_of_a_batch, random_numbers, CPU)
        result = sac.update_the_networks(networks, optimizers, batch, settings, number_of_the_step, result)

    with torch.no_grad():
        action_without_noise = float(networks.policy.actions_without_noise(torch.zeros(1, 1))[0, 0])
    assert abs(action_without_noise - TARGET_OF_THE_SMALL_PROBLEM) < LARGEST_DISTANCE_FROM_THE_TARGET_AFTER_LEARNING


def test_a_fixed_entropy_coefficient_is_not_changed_by_an_update() -> None:
    networks = networks_of_the_test()
    networks.target_entropy = ENTROPY_NO_POLICY_REACHES
    settings = sac.SettingsOfSac(fixed_entropy_coefficient=FIXED_ENTROPY_COEFFICIENT_OF_THE_TEST)
    optimizers = sac.optimizers_for(networks, settings)
    sac.hold_the_entropy_coefficient_at(networks, FIXED_ENTROPY_COEFFICIENT_OF_THE_TEST)
    sac.update_the_entropy_coefficient(networks, optimizers, batch_of_the_test(ended_by_itself=False), settings)
    assert float(networks.entropy_coefficient()) == pytest.approx(FIXED_ENTROPY_COEFFICIENT_OF_THE_TEST)


def test_all_three_learning_rates_are_set_to_the_given_fraction() -> None:
    settings = sac.SettingsOfSac()
    optimizers = sac.optimizers_for(networks_of_the_test(), settings)
    sac.set_the_learning_rates(optimizers, settings, FRACTION_OF_THE_LEARNING_RATES_IN_THE_TEST)
    rate_of_the_policy = optimizers.of_the_policy.param_groups[0]["lr"]
    rate_of_the_action_values = optimizers.of_the_action_values.param_groups[0]["lr"]
    rate_of_the_entropy_coefficient = optimizers.of_the_entropy_coefficient.param_groups[0]["lr"]
    fraction = FRACTION_OF_THE_LEARNING_RATES_IN_THE_TEST
    assert rate_of_the_policy == pytest.approx(settings.learning_rate_of_the_policy * fraction)
    assert rate_of_the_action_values == pytest.approx(settings.learning_rate_of_the_action_values * fraction)
    assert rate_of_the_entropy_coefficient == pytest.approx(settings.learning_rate_of_the_action_values * fraction)
