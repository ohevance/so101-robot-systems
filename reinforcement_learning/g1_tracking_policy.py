"""기준 동작을 따라 하는 G1의 정책. rsl_rl이 저장한 학습 파일에서, 명령을 계산하는 신경망만 꺼내서 쓴다.

신경망은 4층이다(관측 160 → 512 → 256 → 128 → 명령 29). 관측은 학습하는 동안 모은 평균과 표준편차로 정규화한다. 꺼낸
숫자는 npz 파일(숫자 배열)로 저장한다. 그래서 정책을 실행할 때는 rsl_rl과 PyTorch가 없어도 된다.

실행: python g1_tracking_policy.py <학습이 저장한 model_<반복>.pt> <저장할 정책.npz>
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy

ACTOR_KEY = "actor_state_dict"
ITERATION_KEY = "iter"
# rsl_rl이 관측을 정규화할 때 표준편차에 더하는 작은 값.
NORMALIZER_EPSILON = 0.01


@dataclass(frozen=True)
class TrackingPolicy:
    """관측을 받아서 명령을 계산한다. 명령은 관절 29개의 목표 각도를 얼마나 바꿀지 나타내는 값이다."""

    observation_mean: numpy.ndarray
    observation_standard_deviation: numpy.ndarray
    weights: tuple[numpy.ndarray, ...]
    biases: tuple[numpy.ndarray, ...]
    iteration: int

    def compute_action(self, observation: numpy.ndarray) -> numpy.ndarray:
        """명령의 평균을 계산한다. 학습할 때 넣던 무작위 변화는 넣지 않는다."""
        values = (observation - self.observation_mean) / (self.observation_standard_deviation + NORMALIZER_EPSILON)
        last_layer_index = len(self.weights) - 1
        for layer_index, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            values = weight @ values + bias
            if layer_index < last_layer_index:
                values = compute_elu(values)
        return values


def compute_elu(values: numpy.ndarray) -> numpy.ndarray:
    """층 사이의 활성화 함수(ELU). 0보다 크면 그대로 두고, 작으면 -1에 가까워지게 만든다."""
    return numpy.where(values > 0.0, values, numpy.expm1(numpy.minimum(values, 0.0)))


def load_policy_from_checkpoint(path: Path) -> TrackingPolicy:
    """rsl_rl의 model_<반복>.pt에서 정책을 꺼낸다. PyTorch가 있어야 한다."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    actor_state = checkpoint[ACTOR_KEY]
    weight_names = [name for name in actor_state if name.startswith("mlp.") and name.endswith(".weight")]
    weights = []
    biases = []
    for name in weight_names:
        weights.append(actor_state[name].double().numpy())
        biases.append(actor_state[name.replace(".weight", ".bias")].double().numpy())
    return TrackingPolicy(
        observation_mean=actor_state["obs_normalizer._mean"].double().numpy()[0],
        observation_standard_deviation=actor_state["obs_normalizer._std"].double().numpy()[0],
        weights=tuple(weights),
        biases=tuple(biases),
        iteration=int(checkpoint[ITERATION_KEY]),
    )


def save_policy(policy: TrackingPolicy, path: Path) -> None:
    """정책의 숫자를 32비트로 저장한다."""
    arrays = {
        "observation_mean": policy.observation_mean.astype(numpy.float32),
        "observation_standard_deviation": policy.observation_standard_deviation.astype(numpy.float32),
        "iteration": numpy.array(policy.iteration),
    }
    for layer_index, (weight, bias) in enumerate(zip(policy.weights, policy.biases, strict=True)):
        arrays[f"weight_{layer_index}"] = weight.astype(numpy.float32)
        arrays[f"bias_{layer_index}"] = bias.astype(numpy.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy.savez_compressed(path, **arrays)


def load_policy(path: Path) -> TrackingPolicy:
    """저장한 정책을 읽는다."""
    with numpy.load(path) as arrays:
        layer_count = sum(name.startswith("weight_") for name in arrays.files)
        return TrackingPolicy(
            observation_mean=arrays["observation_mean"].astype(float),
            observation_standard_deviation=arrays["observation_standard_deviation"].astype(float),
            weights=tuple(arrays[f"weight_{layer_index}"].astype(float) for layer_index in range(layer_count)),
            biases=tuple(arrays[f"bias_{layer_index}"].astype(float) for layer_index in range(layer_count)),
            iteration=int(arrays["iteration"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="학습할 때 저장한 파일에서 정책만 꺼낸다.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("policy", type=Path)
    arguments = parser.parse_args()
    policy = load_policy_from_checkpoint(arguments.checkpoint)
    save_policy(policy, arguments.policy)
    print(f"[정책] 저장: {arguments.policy} (반복 {policy.iteration + 1:,}번)")


if __name__ == "__main__":
    main()
