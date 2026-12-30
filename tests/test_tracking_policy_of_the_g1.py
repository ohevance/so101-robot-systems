"""기준 동작을 따라 하는 정책을 꺼내고 저장하고 읽는 부분의 테스트."""

from pathlib import Path

import numpy
import pytest
import torch
from tracking_policy_of_the_g1 import load_the_policy, policy_from_a_training, save_the_policy, smooth_step_of

NUMBER_OF_OBSERVATIONS = 160
NUMBER_OF_ACTIONS = 29


def small_training(path: Path) -> torch.nn.Sequential:
    """rsl_rl이 저장하는 것과 같은 꼴의 파일을 쓰고, 그 신경망을 돌려준다."""
    torch.manual_seed(3)
    network = torch.nn.Sequential(
        torch.nn.Linear(NUMBER_OF_OBSERVATIONS, 32),
        torch.nn.ELU(),
        torch.nn.Linear(32, 16),
        torch.nn.ELU(),
        torch.nn.Linear(16, NUMBER_OF_ACTIONS),
    )
    actor = {
        "obs_normalizer._mean": torch.full((1, NUMBER_OF_OBSERVATIONS), 0.5),
        "obs_normalizer._std": torch.full((1, NUMBER_OF_OBSERVATIONS), 2.0),
        "distribution.std_param": torch.ones(NUMBER_OF_ACTIONS),
    }
    for name, values in network.state_dict().items():
        actor[f"mlp.{name}"] = values
    torch.save({"actor_state_dict": actor, "iter": 1499}, path)
    return network


def test_the_policy_gives_the_actions_of_the_trained_network(tmp_path: Path) -> None:
    network = small_training(tmp_path / "model_1499.pt")
    policy = policy_from_a_training(tmp_path / "model_1499.pt")
    observation = numpy.random.default_rng(0).normal(size=NUMBER_OF_OBSERVATIONS)
    evened = torch.tensor((observation - 0.5) / 2.01, dtype=torch.float32)
    expected = network(evened).detach().numpy()
    assert policy.action_for(observation) == pytest.approx(expected, abs=1e-5)
    assert policy.iteration == 1499


def test_a_saved_policy_acts_the_same(tmp_path: Path) -> None:
    small_training(tmp_path / "model_1499.pt")
    policy = policy_from_a_training(tmp_path / "model_1499.pt")
    save_the_policy(policy, tmp_path / "policies" / "walk.npz")
    read_again = load_the_policy(tmp_path / "policies" / "walk.npz")
    observation = numpy.linspace(-1.0, 1.0, NUMBER_OF_OBSERVATIONS)
    assert read_again.action_for(observation) == pytest.approx(policy.action_for(observation), abs=1e-6)
    assert read_again.iteration == 1499
    assert len(read_again.weights) == 3


def test_the_function_between_the_layers_is_that_of_pytorch() -> None:
    values = numpy.linspace(-5.0, 5.0, 41)
    expected = torch.nn.functional.elu(torch.tensor(values)).numpy()
    assert smooth_step_of(values) == pytest.approx(expected)
