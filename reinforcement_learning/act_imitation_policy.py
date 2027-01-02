"""시범을 모방하도록 학습하는 정책: LeRobot의 ACT(Action Chunking with Transformers)를 시뮬레이션에서 쓴다.

실제 팔에서 20번 가운데 17번 성공한 정책과 같은 구조의 신경망이다.
한 번에 100스텝(3.3초)의 관절 목표를 출력해서 그대로
따라가는 것도 같다. 다른 점은 정책의 입력이다. 실제 팔의 정책은 카메라 두 대의 영상을 입력으로 받았고,
여기서는 블록의 위치와 방향을 숫자로 받는다. 영상을 렌더링하지 않으므로 환경 256개를 동시에 시뮬레이션할 수 있다.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from action_chunk_queue import ActionChunkPolicy
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from so101_pick_environments import NUMBER_OF_JOINTS

JOINT_STATE_KEY = "observation.state"
BLOCK_STATE_KEY = "observation.environment_state"
ACTION_KEY = "action"
ACTION_PADDING_KEY = "action_is_pad"

# 관측(값 38개, so101_pick_environments.py) 가운데 정책의 입력으로 쓰는 열: 관절 각도 6개, 블록의 위치 3개와 방향 6개.
JOINT_COLUMNS = slice(0, 6)
BLOCK_STATE_COLUMNS = slice(21, 30)
BLOCK_STATE_SIZE = 9
MIN_STANDARD_DEVIATION = 0.01


@dataclass(frozen=True)
class ActSettings:
    """기본값은 LeRobot의 기본값이고, 실제 팔의 정책도 이 값으로 학습했다. 괄호 안은 LeRobot에서 쓰는 이름이다."""

    model_width: int = 512  # 신경망의 폭(dim_model)
    feedforward_width: int = 3200  # dim_feedforward
    head_count: int = 8  # n_heads
    chunk_steps: int = 100  # 한 번에 출력하는 스텝의 수(chunk_size, n_action_steps)
    uses_vae: bool = True  # 같은 상황에서 시범마다 다르게 움직인 것을 VAE로 구분해서 학습할지(use_vae)


@dataclass(frozen=True)
class NormalizationStatistics:
    """값마다의 평균과 표준편차. 신경망에 넣기 전에 평균을 빼고 표준편차로 나눈다."""

    joint_mean: numpy.ndarray
    joint_standard_deviation: numpy.ndarray
    block_mean: numpy.ndarray
    block_standard_deviation: numpy.ndarray
    target_mean: numpy.ndarray
    target_standard_deviation: numpy.ndarray


def compute_normalization_statistics(observations: numpy.ndarray, targets: numpy.ndarray) -> NormalizationStatistics:
    joint_values = observations[:, JOINT_COLUMNS]
    block_values = observations[:, BLOCK_STATE_COLUMNS]
    return NormalizationStatistics(
        joint_mean=joint_values.mean(axis=0),
        joint_standard_deviation=numpy.maximum(joint_values.std(axis=0), MIN_STANDARD_DEVIATION),
        block_mean=block_values.mean(axis=0),
        block_standard_deviation=numpy.maximum(block_values.std(axis=0), MIN_STANDARD_DEVIATION),
        target_mean=targets.mean(axis=0),
        target_standard_deviation=numpy.maximum(targets.std(axis=0), MIN_STANDARD_DEVIATION),
    )


def build_act_network(settings: ActSettings, device: str) -> ACTPolicy:
    configuration = ACTConfig(
        input_features={
            JOINT_STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(NUMBER_OF_JOINTS,)),
            BLOCK_STATE_KEY: PolicyFeature(type=FeatureType.ENV, shape=(BLOCK_STATE_SIZE,)),
        },
        output_features={ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(NUMBER_OF_JOINTS,))},
        chunk_size=settings.chunk_steps,
        n_action_steps=settings.chunk_steps,
        dim_model=settings.model_width,
        dim_feedforward=settings.feedforward_width,
        n_heads=settings.head_count,
        use_vae=settings.uses_vae,
        device=device,
    )
    return ACTPolicy(configuration).to(device)


class ActImitationPolicy(ActionChunkPolicy):
    """관측을 받아 앞으로 100스텝의 관절 목표(rad)를 출력한다."""

    def __init__(
        self, network: ACTPolicy, statistics: NormalizationStatistics, settings: ActSettings, device: str
    ) -> None:
        super().__init__(settings.chunk_steps)
        self.network = network
        self.statistics = statistics
        self.settings = settings
        self.device = device

    def build_network_inputs(self, observations: numpy.ndarray) -> dict[str, torch.Tensor]:
        statistics = self.statistics
        normalized_joints = (observations[..., JOINT_COLUMNS] - statistics.joint_mean) / (
            statistics.joint_standard_deviation
        )
        normalized_block = (
            observations[..., BLOCK_STATE_COLUMNS] - statistics.block_mean
        ) / statistics.block_standard_deviation
        return {
            JOINT_STATE_KEY: torch.as_tensor(normalized_joints, dtype=torch.float32, device=self.device),
            BLOCK_STATE_KEY: torch.as_tensor(normalized_block, dtype=torch.float32, device=self.device),
        }

    def predict_chunks(self, observations: numpy.ndarray) -> numpy.ndarray:
        """관측마다 출력한 명령 묶음(관절 목표). 모양은 (관측 수, 100, 6)이다."""
        with torch.no_grad():
            outputs = self.network.predict_action_chunk(self.build_network_inputs(observations)).cpu().numpy()
        return outputs * self.statistics.target_standard_deviation + self.statistics.target_mean


def save_imitation_policy(policy: ActImitationPolicy, path: Path, facts: dict[str, object]) -> None:
    contents = {
        "settings": asdict(policy.settings),
        "statistics": {name: torch.as_tensor(values) for name, values in asdict(policy.statistics).items()},
        "network": {name: values.cpu() for name, values in policy.network.state_dict().items()},
        "facts": facts,
    }
    torch.save(contents, path)


def load_imitation_policy(path: Path, device: str = "cpu") -> ActImitationPolicy:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    settings = ActSettings(**contents["settings"])
    statistics = NormalizationStatistics(**{name: values.numpy() for name, values in contents["statistics"].items()})
    network = build_act_network(settings, device)
    network.load_state_dict(contents["network"])
    network.eval()
    return ActImitationPolicy(network, statistics, settings, device)
