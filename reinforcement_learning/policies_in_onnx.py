"""학습한 정책을 ONNX 파일로 내보내고, onnxruntime으로 돌린다.

ONNX는 신경망의 계산을 차례대로 적어 두는 파일 형식이다. PyTorch가 없는 컴퓨터(실제 팔을 움직이는 Jetson)에서도
onnxruntime만 있으면 같은 계산을 한다.
관측에서 평균을 빼고 표준편차로 나누는 일도 파일 안에 넣는다. 그래서 쓰는 쪽은 관측을 그대로 넣으면 된다.
"""

import logging
from pathlib import Path

import numpy
import onnx
import torch
from check_the_onnx_policies import NAME_OF_THE_ACTION, session_of
from pictures_of_the_pick_task import NUMBER_OF_COLORS, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_WRIST_PICTURE
from ppo import LARGEST_NORMALIZED_VALUE, SMALLEST_VARIANCE, PolicyAndValueNetworks, RunningAverage
from so101_student_policy import NUMBER_OF_JOINT_VALUES, StudentNetwork

NAME_OF_THE_OBSERVATION = "observation"
NAMES_OF_THE_INPUTS_OF_A_STUDENT = ("top_picture", "wrist_picture", "joint_values")


class PolicyWithItsNormalization(torch.nn.Module):
    """PPO로 학습한 정책: 관측의 크기를 맞추는 일과, 행동의 평균을 내는 신경망."""

    def __init__(self, networks: PolicyAndValueNetworks, average_of_the_observations: RunningAverage) -> None:
        super().__init__()
        self.networks = networks
        mean = torch.as_tensor(average_of_the_observations.mean, dtype=torch.float32)
        variance = torch.as_tensor(average_of_the_observations.variance + SMALLEST_VARIANCE, dtype=torch.float32)
        self.register_buffer("mean", mean)
        self.register_buffer("standard_deviation", torch.sqrt(variance))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized = (observations - self.mean) / self.standard_deviation
        inside = torch.clamp(normalized, -LARGEST_NORMALIZED_VALUE, LARGEST_NORMALIZED_VALUE)
        return self.networks.mean_of_the_actions(inside)


def leave_only_the_computation(path: Path) -> None:
    """파일에서 만든 과정의 기록을 지운다. 계산은 바뀌지 않는다.

    torch.onnx는 노드마다 그 계산을 적은 소스 파일의 경로와 줄을 함께 적는다. 그대로 두면 내보낸 PC의 폴더 이름이 파일에
    남는다. 돌리는 데는 쓰이지 않는다.
    """
    model = onnx.load(path)
    graph = model.graph
    parts = [model, graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer]
    for part in parts:
        part.ClearField("metadata_props")
        part.ClearField("doc_string")
    onnx.save(model, path)


def export_the_network(
    network: torch.nn.Module, examples: tuple[torch.Tensor, ...], names_of_the_inputs: tuple[str, ...], path: Path
) -> None:
    """신경망을 ONNX 파일 하나로 적는다. 관측은 한 번에 하나씩 넣는다."""
    # torchvision이 없다는 알림이 내보낼 때마다 몇 줄씩 나온다. 이 신경망들은 그것을 쓰지 않으므로 끈다.
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    network.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        network,
        examples,
        str(path),
        input_names=list(names_of_the_inputs),
        output_names=[NAME_OF_THE_ACTION],
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    leave_only_the_computation(path)


def export_a_policy_of_ppo(
    networks: PolicyAndValueNetworks, average_of_the_observations: RunningAverage, path: Path
) -> None:
    network = PolicyWithItsNormalization(networks, average_of_the_observations)
    example = torch.zeros(1, len(average_of_the_observations.mean))
    export_the_network(network, (example,), (NAME_OF_THE_OBSERVATION,), path)


def export_a_student(student: StudentNetwork, path: Path) -> None:
    examples = (
        torch.zeros(1, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS, dtype=torch.uint8),
        torch.zeros(1, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS, dtype=torch.uint8),
        torch.zeros(1, NUMBER_OF_JOINT_VALUES),
    )
    export_the_network(student, examples, NAMES_OF_THE_INPUTS_OF_A_STUDENT, path)


class PolicyInOnnx:
    """ONNX 파일에서 읽은 정책. PyTorch의 정책을 쓰던 자리에 그대로 넣을 수 있다."""

    def __init__(self, path: Path) -> None:
        self.session = session_of(path)

    def actions_for(self, inputs: dict[str, numpy.ndarray]) -> numpy.ndarray:
        return self.session.run([NAME_OF_THE_ACTION], inputs)[0]

    def actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        """집어 넣기의 평가가 부르는 이름이다. 관측의 모양은 (1, 값의 수)다."""
        return self.actions_for({NAME_OF_THE_OBSERVATION: observations.astype(numpy.float32)})

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        """팔 뻗기의 평가가 부르는 이름이다. 관측 하나를 받아 행동 하나를 돌려준다."""
        return self.actions_without_noise(observation[None, :])[0]


class StudentInOnnx(PolicyInOnnx):
    """ONNX 파일에서 읽은 student. StudentNetwork와 같은 모양으로 부른다."""

    def __call__(
        self, top_pictures: torch.Tensor, wrist_pictures: torch.Tensor, joint_values: torch.Tensor
    ) -> torch.Tensor:
        inputs = {}
        for name, values in zip(
            NAMES_OF_THE_INPUTS_OF_A_STUDENT, (top_pictures, wrist_pictures, joint_values), strict=True
        ):
            inputs[name] = values.numpy()
        return torch.from_numpy(self.actions_for(inputs))
