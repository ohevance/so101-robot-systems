"""기준 동작을 따라 하는 정책을 학습 파일에서 꺼내고, 저장하고, 다시 읽는 코드를 확인한다."""

from pathlib import Path

import numpy
import pytest
import torch
from g1_tracking_policy import compute_elu, load_policy, load_policy_from_checkpoint, save_policy

OBSERVATION_SIZE = 160
ACTION_SIZE = 29


def save_small_checkpoint(path: Path) -> torch.nn.Sequential:
    """rsl_rl이 저장하는 것과 형식이 같은 파일을 만들고, 그 신경망을 돌려준다."""
    torch.manual_seed(3)
    network = torch.nn.Sequential(
        torch.nn.Linear(OBSERVATION_SIZE, 32),
        torch.nn.ELU(),
        torch.nn.Linear(32, 16),
        torch.nn.ELU(),
        torch.nn.Linear(16, ACTION_SIZE),
    )
    actor = {
        "obs_normalizer._mean": torch.full((1, OBSERVATION_SIZE), 0.5),
        "obs_normalizer._std": torch.full((1, OBSERVATION_SIZE), 2.0),
        "distribution.std_param": torch.ones(ACTION_SIZE),
    }
    for name, values in network.state_dict().items():
        actor[f"mlp.{name}"] = values
    torch.save({"actor_state_dict": actor, "iter": 1499}, path)
    return network


def test_policy_reproduces_trained_network(tmp_path: Path) -> None:
    network = save_small_checkpoint(tmp_path / "model_1499.pt")
    policy = load_policy_from_checkpoint(tmp_path / "model_1499.pt")
    observation = numpy.random.default_rng(0).normal(size=OBSERVATION_SIZE)
    normalized_observation = torch.tensor((observation - 0.5) / 2.01, dtype=torch.float32)
    expected = network(normalized_observation).detach().numpy()
    assert policy.compute_action(observation) == pytest.approx(expected, abs=1e-5)
    assert policy.iteration == 1499


def test_saved_policy_gives_same_actions(tmp_path: Path) -> None:
    save_small_checkpoint(tmp_path / "model_1499.pt")
    policy = load_policy_from_checkpoint(tmp_path / "model_1499.pt")
    save_policy(policy, tmp_path / "policies" / "walk.npz")
    loaded_policy = load_policy(tmp_path / "policies" / "walk.npz")
    observation = numpy.linspace(-1.0, 1.0, OBSERVATION_SIZE)
    assert loaded_policy.compute_action(observation) == pytest.approx(policy.compute_action(observation), abs=1e-6)
    assert loaded_policy.iteration == 1499
    assert len(loaded_policy.weights) == 3


def test_elu_matches_pytorch() -> None:
    values = numpy.linspace(-5.0, 5.0, 41)
    expected = torch.nn.functional.elu(torch.tensor(values)).numpy()
    assert compute_elu(values) == pytest.approx(expected)
