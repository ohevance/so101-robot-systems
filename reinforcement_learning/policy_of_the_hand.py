"""손의 정책: 학습할 때의 신경망 둘과, 학습이 끝난 뒤에 쓰는 정책의 파일.

정책의 파일은 숫자의 배열만 담는다(npz). 관측의 평균과 표준편차, 층마다의 가중치다.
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

NAME_OF_THE_POLICY_FILE = "policy.npz"
NUMBER_OF_HIDDEN_UNITS = 256


@dataclass(frozen=True)
class PolicyOfTheHand:
    """관측에서 행동을 낸다. 층마다 가중치를 곱해 더하고 tanh를 지난다. 끝에서 -1과 1 사이로 자르는 것은 환경이 한다."""

    mean_of_the_observations: numpy.ndarray
    deviation_of_the_observations: numpy.ndarray
    weights: tuple[numpy.ndarray, ...]
    offsets: tuple[numpy.ndarray, ...]

    @property
    def number_of_seen_values(self) -> int:
        return len(self.mean_of_the_observations)

    def actions_for(self, observations: numpy.ndarray) -> numpy.ndarray:
        """관측의 앞부분만 쓴다. 정육면체를 보지 않고 배운 정책은 끝의 '카메라로 본 정육면체'를 쓰지 않는다."""
        seen = observations[:, : self.number_of_seen_values]
        values = (seen - self.mean_of_the_observations) / self.deviation_of_the_observations
        values = numpy.clip(values, -LARGEST_NORMALIZED_VALUE, LARGEST_NORMALIZED_VALUE)
        for weights, offsets in zip(self.weights[:-1], self.offsets[:-1], strict=True):
            values = numpy.tanh(values @ weights.T + offsets)
        return values @ self.weights[-1].T + self.offsets[-1]


class NetworksOfTheHand(PolicyAndValueNetworks):
    """정책은 관측의 앞부분(실제 손에서도 아는 것)만 받고, 가치의 신경망은 뒷부분(시뮬레이션만 아는 것)까지 받는다."""

    def __init__(
        self,
        number_of_seen_values: int,
        number_of_hidden_values: int,
        number_of_motors: int,
        first_deviation_of_the_actions: float,
    ) -> None:
        super().__init__(
            number_of_seen_values + number_of_hidden_values,
            number_of_motors,
            NUMBER_OF_HIDDEN_UNITS,
            float(numpy.log(first_deviation_of_the_actions)),
        )
        self.number_of_seen_values = number_of_seen_values
        self.network_of_the_action_mean = network_of_two_hidden_layers(
            number_of_seen_values, number_of_motors, SCALE_OF_THE_WEIGHTS_OF_THE_ACTION_MEAN, NUMBER_OF_HIDDEN_UNITS
        )

    def mean_of_the_actions(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network_of_the_action_mean(observations[:, : self.number_of_seen_values])

    @torch.no_grad()
    def shake_the_actions_at_most(self, largest_deviation: float) -> None:
        self.logarithm_of_the_standard_deviation.clamp_(max=float(numpy.log(largest_deviation)))

    def policy_with(self, average_of_the_observations: RunningAverage) -> PolicyOfTheHand:
        """지금의 신경망에서 숫자만 꺼낸다."""
        layers = [layer for layer in self.network_of_the_action_mean if isinstance(layer, torch.nn.Linear)]
        return PolicyOfTheHand(
            mean_of_the_observations=average_of_the_observations.mean.copy(),
            deviation_of_the_observations=numpy.sqrt(average_of_the_observations.variance + SMALLEST_VARIANCE),
            weights=tuple(layer.weight.detach().cpu().numpy().copy() for layer in layers),
            offsets=tuple(layer.bias.detach().cpu().numpy().copy() for layer in layers),
        )


def save_the_policy(policy: PolicyOfTheHand, path: Path) -> None:
    arrays = {
        "mean_of_the_observations": policy.mean_of_the_observations,
        "deviation_of_the_observations": policy.deviation_of_the_observations,
    }
    for index, (weights, offsets) in enumerate(zip(policy.weights, policy.offsets, strict=True)):
        arrays[f"weights_{index}"] = weights
        arrays[f"offsets_{index}"] = offsets
    numpy.savez(path, **arrays)


def load_the_policy(path: Path) -> PolicyOfTheHand:
    with numpy.load(path) as arrays:
        number_of_layers = sum(name.startswith("weights_") for name in arrays.files)
        return PolicyOfTheHand(
            mean_of_the_observations=arrays["mean_of_the_observations"],
            deviation_of_the_observations=arrays["deviation_of_the_observations"],
            weights=tuple(arrays[f"weights_{index}"] for index in range(number_of_layers)),
            offsets=tuple(arrays[f"offsets_{index}"] for index in range(number_of_layers)),
        )
