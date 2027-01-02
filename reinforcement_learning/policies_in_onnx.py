"""학습한 정책을 ONNX 파일로 내보내고, onnxruntime으로 실행한다.

ONNX는 신경망의 계산 순서와 가중치를 저장하는 파일 형식이다. PyTorch가 없는 컴퓨터(실제 팔을 움직이는 Jetson)에서도
onnxruntime만 있으면 같은 계산을 한다.
관측에서 평균을 빼고 표준편차로 나누는 계산도 파일 안에 넣는다. 그래서 사용하는 쪽은 관측을 그대로 넣으면 된다.
"""

import logging
from pathlib import Path

import numpy
import onnx
import torch
from check_onnx_policies import ACTION_NAME, open_session
from pictures_of_the_pick_task import NUMBER_OF_COLORS, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_WRIST_PICTURE
from ppo import MAX_NORMALIZED_VALUE, MIN_VARIANCE, ActorCriticNetworks, RunningStatistics
from so101_student_policy import NUMBER_OF_JOINT_VALUES, StudentNetwork

OBSERVATION_NAME = "observation"
STUDENT_INPUT_NAMES = ("top_picture", "wrist_picture", "joint_values")


class PolicyWithNormalization(torch.nn.Module):
    """PPO로 학습한 정책: 관측의 크기를 맞추는 계산(정규화)과, 명령의 평균을 내는 신경망."""

    def __init__(self, networks: ActorCriticNetworks, observation_statistics: RunningStatistics) -> None:
        super().__init__()
        self.networks = networks
        mean = torch.as_tensor(observation_statistics.mean, dtype=torch.float32)
        variance = torch.as_tensor(observation_statistics.variance + MIN_VARIANCE, dtype=torch.float32)
        self.register_buffer("mean", mean)
        self.register_buffer("standard_deviation", torch.sqrt(variance))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized_observations = (observations - self.mean) / self.standard_deviation
        clipped_observations = torch.clamp(normalized_observations, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)
        return self.networks.predict_action_mean(clipped_observations)


def remove_export_metadata(path: Path) -> None:
    """파일에서 내보내는 과정의 기록을 지운다. 계산은 바뀌지 않는다.

    torch.onnx는 계산마다 그 계산이 적힌 소스 파일의 경로와 줄을 함께 저장한다. 그대로 두면 내보낸 PC의 폴더 이름이
    파일에 남는다. 이 기록은 실행하는 데 쓰이지 않는다.
    """
    model = onnx.load(path)
    graph = model.graph
    parts = [model, graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer]
    for part in parts:
        part.ClearField("metadata_props")
        part.ClearField("doc_string")
    onnx.save(model, path)


def export_network(
    network: torch.nn.Module, examples: tuple[torch.Tensor, ...], input_names: tuple[str, ...], path: Path
) -> None:
    """신경망을 ONNX 파일 하나로 저장한다. 관측은 한 번에 하나씩 넣는다."""
    # torchvision이 없다는 알림이 내보낼 때마다 몇 줄씩 나온다. 이 신경망들은 torchvision을 쓰지 않으므로 알림을 끈다.
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    network.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        network,
        examples,
        str(path),
        input_names=list(input_names),
        output_names=[ACTION_NAME],
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    remove_export_metadata(path)


def export_ppo_policy(networks: ActorCriticNetworks, observation_statistics: RunningStatistics, path: Path) -> None:
    network = PolicyWithNormalization(networks, observation_statistics)
    example = torch.zeros(1, len(observation_statistics.mean))
    export_network(network, (example,), (OBSERVATION_NAME,), path)


def export_student(student: StudentNetwork, path: Path) -> None:
    examples = (
        torch.zeros(1, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS, dtype=torch.uint8),
        torch.zeros(1, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS, dtype=torch.uint8),
        torch.zeros(1, NUMBER_OF_JOINT_VALUES),
    )
    export_network(student, examples, STUDENT_INPUT_NAMES, path)


class OnnxPolicy:
    """ONNX 파일에서 읽은 정책. PyTorch 정책을 쓰던 코드에서 그대로 바꿔 쓸 수 있다."""

    def __init__(self, path: Path) -> None:
        self.session = open_session(path)

    def run_session(self, inputs: dict[str, numpy.ndarray]) -> numpy.ndarray:
        return self.session.run([ACTION_NAME], inputs)[0]

    def predict_actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        """집어 넣기의 평가가 호출하는 메서드다. 관측의 형태(shape)는 (1, 값의 수)다."""
        return self.run_session({OBSERVATION_NAME: observations.astype(numpy.float32)})

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """팔 뻗기의 평가가 호출하는 메서드다. 관측 하나를 받아 명령 하나를 돌려준다."""
        return self.predict_actions_without_noise(observation[None, :])[0]


class OnnxStudent(OnnxPolicy):
    """ONNX 파일에서 읽은 student. StudentNetwork와 같은 방법으로 호출한다."""

    def __call__(
        self, top_images: torch.Tensor, wrist_images: torch.Tensor, joint_values: torch.Tensor
    ) -> torch.Tensor:
        inputs = {}
        for name, values in zip(STUDENT_INPUT_NAMES, (top_images, wrist_images, joint_values), strict=True):
            inputs[name] = values.numpy()
        return torch.from_numpy(self.run_session(inputs))
