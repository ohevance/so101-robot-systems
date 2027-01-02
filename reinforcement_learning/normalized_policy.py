"""PPO로 학습하는 작은 정책: 신경망과, 관측을 정규화하는 데 쓰는 평균과 분산. 만들기, 저장하기, 불러오기."""

from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from ppo import PolicyAndValueNetworks, RunningAverage
from so101_pick_environments import NUMBER_OF_JOINTS

HIDDEN_UNIT_COUNT = 256


@dataclass
class NormalizedPolicy:
    networks: PolicyAndValueNetworks
    observation_normalizer: RunningAverage

    def select_deterministic_actions(self, observations: numpy.ndarray) -> numpy.ndarray:
        """관측마다 명령(action)의 평균 6개. 이 값의 뜻은 정책을 쓰는 쪽이 정한다(1이면 최대 폭)."""
        normalized_observation = self.observation_normalizer.normalized(observations)
        with torch.no_grad():
            action_means = self.networks.mean_of_the_actions(
                torch.as_tensor(normalized_observation, dtype=torch.float32)
            )
        return action_means.numpy()


def make_policy(observation_size: int, initial_log_standard_deviation: float) -> NormalizedPolicy:
    networks = PolicyAndValueNetworks(
        observation_size, NUMBER_OF_JOINTS, HIDDEN_UNIT_COUNT, initial_log_standard_deviation
    )
    return NormalizedPolicy(networks, RunningAverage((observation_size,)))


def save_policy(policy: NormalizedPolicy, path: Path, facts: dict[str, object]) -> None:
    normalizer = policy.observation_normalizer
    torch.save(
        {
            "networks": policy.networks.state_dict(),
            "average": torch.as_tensor(normalizer.mean),
            "variance": torch.as_tensor(normalizer.variance),
            "facts": facts,
        },
        path,
    )


def load_policy(path: Path) -> tuple[NormalizedPolicy, dict[str, object]]:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    policy = make_policy(len(contents["average"]), initial_log_standard_deviation=0.0)
    policy.networks.load_state_dict(contents["networks"])
    policy.observation_normalizer.mean = contents["average"].numpy()
    policy.observation_normalizer.variance = contents["variance"].numpy()
    return policy, contents["facts"]
