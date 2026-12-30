"""기준 동작을 따라 하는 G1의 정책: rsl_rl이 저장한 학습의 파일에서 행동을 내는 신경망만 꺼내 쓴다.

신경망은 층이 넷이다(관측 160 → 512 → 256 → 128 → 행동 29). 관측은 학습하는 동안 모은 평균과 표준편차로 고르게 한다.
꺼낸 숫자는 npz(숫자의 배열)로 저장한다. 그래서 정책을 돌릴 때는 rsl_rl과 PyTorch가 없어도 된다.

실행: python tracking_policy_of_the_g1.py <학습이 저장한 model_<반복>.pt> <저장할 정책.npz>
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy

KEY_OF_THE_ACTOR = "actor_state_dict"
KEY_OF_THE_ITERATION = "iter"
# rsl_rl이 관측을 고르게 할 때 표준편차에 더하는 작은 값.
SMALL_VALUE_ADDED_TO_THE_SPREAD = 0.01


@dataclass(frozen=True)
class TrackingPolicy:
    """관측을 받아 행동(관절 29개의 목표를 옮길 양)을 낸다."""

    average: numpy.ndarray
    spread: numpy.ndarray
    weights: tuple[numpy.ndarray, ...]
    biases: tuple[numpy.ndarray, ...]
    iteration: int

    def action_for(self, observation: numpy.ndarray) -> numpy.ndarray:
        """평균 행동. 학습할 때 더하던 잡음은 더하지 않는다."""
        values = (observation - self.average) / (self.spread + SMALL_VALUE_ADDED_TO_THE_SPREAD)
        last = len(self.weights) - 1
        for number, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            values = weight @ values + bias
            if number < last:
                values = smooth_step_of(values)
        return values


def smooth_step_of(values: numpy.ndarray) -> numpy.ndarray:
    """층 사이의 함수(ELU): 0보다 크면 그대로, 작으면 -1로 부드럽게 눕는다."""
    return numpy.where(values > 0.0, values, numpy.expm1(numpy.minimum(values, 0.0)))


def policy_from_a_training(path: Path) -> TrackingPolicy:
    """rsl_rl의 model_<반복>.pt에서 정책을 꺼낸다. PyTorch가 있어야 한다."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    actor = saved[KEY_OF_THE_ACTOR]
    names_of_the_weights = [name for name in actor if name.startswith("mlp.") and name.endswith(".weight")]
    weights = []
    biases = []
    for name in names_of_the_weights:
        weights.append(actor[name].double().numpy())
        biases.append(actor[name.replace(".weight", ".bias")].double().numpy())
    return TrackingPolicy(
        average=actor["obs_normalizer._mean"].double().numpy()[0],
        spread=actor["obs_normalizer._std"].double().numpy()[0],
        weights=tuple(weights),
        biases=tuple(biases),
        iteration=int(saved[KEY_OF_THE_ITERATION]),
    )


def save_the_policy(policy: TrackingPolicy, path: Path) -> None:
    """정책의 숫자를 32비트로 저장한다."""
    arrays = {
        "average": policy.average.astype(numpy.float32),
        "spread": policy.spread.astype(numpy.float32),
        "iteration": numpy.array(policy.iteration),
    }
    for number, (weight, bias) in enumerate(zip(policy.weights, policy.biases, strict=True)):
        arrays[f"weight_{number}"] = weight.astype(numpy.float32)
        arrays[f"bias_{number}"] = bias.astype(numpy.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy.savez_compressed(path, **arrays)


def load_the_policy(path: Path) -> TrackingPolicy:
    """저장한 정책을 읽는다."""
    with numpy.load(path) as arrays:
        number_of_layers = sum(name.startswith("weight_") for name in arrays.files)
        return TrackingPolicy(
            average=arrays["average"].astype(float),
            spread=arrays["spread"].astype(float),
            weights=tuple(arrays[f"weight_{number}"].astype(float) for number in range(number_of_layers)),
            biases=tuple(arrays[f"bias_{number}"].astype(float) for number in range(number_of_layers)),
            iteration=int(arrays["iteration"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="학습이 저장한 파일에서 정책만 꺼냅니다.")
    parser.add_argument("training", type=Path)
    parser.add_argument("policy", type=Path)
    arguments = parser.parse_args()
    policy = policy_from_a_training(arguments.training)
    save_the_policy(policy, arguments.policy)
    print(f"[정책] 저장: {arguments.policy} (반복 {policy.iteration + 1:,}번)")


if __name__ == "__main__":
    main()
