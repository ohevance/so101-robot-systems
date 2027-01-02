"""손의 정책: 학습할 때 쓰는 신경망 2개(액터와 크리틱)와, 학습이 끝난 뒤에 쓰는 정책 파일.

정책 파일(npz)에는 숫자 배열만 들어 있다: 관측의 평균과 표준편차, 그리고 층마다의 가중치와 편향.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from ppo import (
    LARGEST_NORMALIZED_VALUE,
    SCALE_OF_THE_WEIGHTS_OF_THE_ACTION_MEAN,
    SMALLEST_VARIANCE,
    PolicyAndValueNetworks,
    RunningAverage,
    network_of_two_hidden_layers,
)

POLICY_FILE_NAME = "policy.npz"
HIDDEN_LAYER_SIZE = 256


@dataclass(frozen=True)
class HandPolicy:
    """관측에서 명령(action)을 계산한다. 층마다 가중치를 곱하고 편향을 더한 다음 tanh를 적용한다. -1과 1 사이로 자르는
    일은 환경이 한다."""

    observation_mean: numpy.ndarray
    observation_standard_deviation: numpy.ndarray
    weights: tuple[numpy.ndarray, ...]
    biases: tuple[numpy.ndarray, ...]

    @property
    def observation_size(self) -> int:
        return len(self.observation_mean)

    def compute_actions(self, observations: numpy.ndarray) -> numpy.ndarray:
        """관측의 앞부분만 쓴다. 정육면체를 보지 않고 학습한 정책은 마지막의 '카메라로 본 정육면체'를 쓰지 않는다."""
        used_observations = observations[:, : self.observation_size]
        layer_values = (used_observations - self.observation_mean) / self.observation_standard_deviation
        layer_values = numpy.clip(layer_values, -LARGEST_NORMALIZED_VALUE, LARGEST_NORMALIZED_VALUE)
        for weights, biases in zip(self.weights[:-1], self.biases[:-1], strict=True):
            layer_values = numpy.tanh(layer_values @ weights.T + biases)
        return layer_values @ self.weights[-1].T + self.biases[-1]


class HandActorCritic(PolicyAndValueNetworks):
    """액터(actor)는 관측의 앞부분(실제 손에서도 알 수 있는 값)만 받고, 크리틱은 뒷부분(시뮬레이션만 아는 값)까지
    받는다."""

    def __init__(
        self,
        observation_size: int,
        privileged_observation_size: int,
        motor_count: int,
        initial_action_standard_deviation: float,
    ) -> None:
        super().__init__(
            observation_size + privileged_observation_size,
            motor_count,
            HIDDEN_LAYER_SIZE,
            float(numpy.log(initial_action_standard_deviation)),
        )
        self.observation_size = observation_size
        self.network_of_the_action_mean = network_of_two_hidden_layers(
            observation_size, motor_count, SCALE_OF_THE_WEIGHTS_OF_THE_ACTION_MEAN, HIDDEN_LAYER_SIZE
        )

    def mean_of_the_actions(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network_of_the_action_mean(observations[:, : self.observation_size])

    @torch.no_grad()
    def limit_action_standard_deviation(self, max_standard_deviation: float) -> None:
        self.logarithm_of_the_standard_deviation.clamp_(max=float(numpy.log(max_standard_deviation)))

    def export_policy(self, observation_statistics: RunningAverage) -> HandPolicy:
        """지금의 신경망에서 가중치와 편향을 꺼내 정책 파일에 저장할 수 있는 모양으로 만든다."""
        layers = [layer for layer in self.network_of_the_action_mean if isinstance(layer, torch.nn.Linear)]
        return HandPolicy(
            observation_mean=observation_statistics.mean.copy(),
            observation_standard_deviation=numpy.sqrt(observation_statistics.variance + SMALLEST_VARIANCE),
            weights=tuple(layer.weight.detach().cpu().numpy().copy() for layer in layers),
            biases=tuple(layer.bias.detach().cpu().numpy().copy() for layer in layers),
        )


def save_policy(policy: HandPolicy, path: Path) -> None:
    arrays = {
        "observation_mean": policy.observation_mean,
        "observation_standard_deviation": policy.observation_standard_deviation,
    }
    for index, (weights, biases) in enumerate(zip(policy.weights, policy.biases, strict=True)):
        arrays[f"weights_{index}"] = weights
        arrays[f"biases_{index}"] = biases
    numpy.savez(path, **arrays)


def load_policy(path: Path) -> HandPolicy:
    with numpy.load(path) as arrays:
        layer_count = sum(name.startswith("weights_") for name in arrays.files)
        return HandPolicy(
            observation_mean=arrays["observation_mean"],
            observation_standard_deviation=arrays["observation_standard_deviation"],
            weights=tuple(arrays[f"weights_{index}"] for index in range(layer_count)),
            biases=tuple(arrays[f"biases_{index}"] for index in range(layer_count)),
        )
