"""시범을 모방하도록 학습하는 정책(ACT). LeRobot이 설치된 가상 환경에서만 실행된다. CI에는 LeRobot이 없어서 건너뛴다."""

from pathlib import Path

import numpy
import pytest

pytest.importorskip("lerobot")

import torch  # noqa: E402  LeRobot이 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
from act_imitation_policy import (  # noqa: E402
    BLOCK_STATE_KEY,
    JOINT_STATE_KEY,
    ActImitationPolicy,
    ActSettings,
    build_act_network,
    compute_normalization_statistics,
    load_imitation_policy,
    save_imitation_policy,
)

SMALL_ACT_SETTINGS = ActSettings(model_width=16, feedforward_width=32, head_count=2, chunk_steps=7)


def make_small_policy() -> tuple[ActImitationPolicy, numpy.ndarray]:
    torch.manual_seed(3)
    random_generator = numpy.random.default_rng(3)
    observations = random_generator.normal(1.0, 2.0, (40, 38)).astype(numpy.float32)
    targets = random_generator.normal(-1.0, 0.5, (40, 6))
    network = build_act_network(SMALL_ACT_SETTINGS, "cpu")
    network.eval()
    return ActImitationPolicy(
        network, compute_normalization_statistics(observations, targets), SMALL_ACT_SETTINGS, "cpu"
    ), observations


def test_chunk_has_target_for_every_step_and_joint() -> None:
    policy, observations = make_small_policy()
    chunks = policy.predict_chunks(observations[:5])
    assert policy.chunk_steps == 7
    assert chunks.shape == (5, 7, 6)
    assert numpy.isfinite(chunks).all()


def test_policy_inputs_are_normalized() -> None:
    policy, observations = make_small_policy()
    inputs = policy.build_network_inputs(observations)
    assert inputs[JOINT_STATE_KEY].shape == (40, 6)
    assert inputs[BLOCK_STATE_KEY].shape == (40, 9)
    assert inputs[BLOCK_STATE_KEY].mean(dim=0).numpy() == pytest.approx(numpy.zeros(9), abs=1e-5)
    assert inputs[BLOCK_STATE_KEY].std(dim=0, correction=0).numpy() == pytest.approx(numpy.ones(9), abs=1e-4)


def test_saved_policy_reproduces_chunks(tmp_path: Path) -> None:
    policy, observations = make_small_policy()
    save_imitation_policy(policy, tmp_path / "act.pt", {"seed": 3})
    loaded = load_imitation_policy(tmp_path / "act.pt")
    assert loaded.settings == SMALL_ACT_SETTINGS
    assert loaded.predict_chunks(observations) == pytest.approx(policy.predict_chunks(observations), abs=1e-6)


def test_unobserved_columns_do_not_change_output() -> None:
    policy, observations = make_small_policy()
    other = observations.copy()
    other[:, 6:21] += 5.0
    other[:, 30:] -= 5.0
    assert numpy.array_equal(policy.predict_chunks(observations), policy.predict_chunks(other))
