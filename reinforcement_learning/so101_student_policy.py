"""카메라 이미지를 보고 움직이는 student 정책: 신경망, 저장하고 읽기, 과제 환경에서 실행하기.

student의 입력은 카메라 이미지와, 실제 로봇에서도 알 수 있는 관절의 값(각도, 속도, 목표와의 차이) 18개뿐이다.
블록의 위치와 접촉은 받지 않는다.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from motors_of_the_so101 import MotorValues
from pictures_of_the_pick_task import (
    NUMBER_OF_COLORS,
    SIDE_OF_THE_TOP_PICTURE,
    SIDE_OF_THE_WRIST_PICTURE,
    PicturesOfThePickTask,
)
from so101_pick_environments import NUMBER_OF_JOINTS
from so101_pick_policy import EpisodeResult, PickPolicy, PolicyInTheTableEnvironment, TrialToRun

STUDENT_FILE_NAME = "student.pt"
BOTH_CAMERAS = "both"
TOP_CAMERA_ONLY = "top"
WRIST_CAMERA_ONLY = "wrist"
CAMERA_CHOICES = (BOTH_CAMERAS, TOP_CAMERA_ONLY, WRIST_CAMERA_ONLY)

NUMBER_OF_JOINT_VALUES = 3 * NUMBER_OF_JOINTS
# 각도(rad), 속도(rad/s), 목표와의 차이(rad)를 비슷한 크기로 맞춘다.
SCALES_OF_THE_JOINT_VALUES = numpy.repeat([1.0, 0.2, 3.0], NUMBER_OF_JOINTS).astype(numpy.float32)
IMAGE_FEATURE_COUNT = 128
HIDDEN_UNIT_COUNT = 256
MAX_BRIGHTNESS = 255.0
MIDDLE_BRIGHTNESS = 0.5


def make_image_encoder(side: int) -> torch.nn.Sequential:
    """이미지 한 장을 값 128개로 줄인다."""
    convolution_layers = torch.nn.Sequential(
        torch.nn.Conv2d(NUMBER_OF_COLORS, 24, kernel_size=5, stride=2),
        torch.nn.ReLU(),
        torch.nn.Conv2d(24, 48, kernel_size=3, stride=2),
        torch.nn.ReLU(),
        torch.nn.Conv2d(48, 64, kernel_size=3, stride=2),
        torch.nn.ReLU(),
        torch.nn.Conv2d(64, 64, kernel_size=3, stride=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
    )
    with torch.no_grad():
        value_count = convolution_layers(torch.zeros(1, NUMBER_OF_COLORS, side, side)).shape[1]
    return torch.nn.Sequential(
        convolution_layers,
        torch.nn.Linear(value_count, IMAGE_FEATURE_COUNT),
        torch.nn.LayerNorm(IMAGE_FEATURE_COUNT),
        torch.nn.Tanh(),
    )


def normalize_pixels(images: torch.Tensor) -> torch.Tensor:
    """(장, 세로, 가로, 색)의 0~255를 (장, 색, 세로, 가로)의 -0.5~0.5로 바꾼다."""
    return images.permute(0, 3, 1, 2).float() / MAX_BRIGHTNESS - MIDDLE_BRIGHTNESS


class StudentNetwork(torch.nn.Module):
    """카메라 이미지와 관절의 값으로 명령 6개를 계산한다."""

    def __init__(self, cameras: str) -> None:
        super().__init__()
        if cameras not in CAMERA_CHOICES:
            raise ValueError(f"없는 카메라입니다: {cameras}")
        self.cameras = cameras
        feature_count = NUMBER_OF_JOINT_VALUES
        if cameras != WRIST_CAMERA_ONLY:
            self.top_image_encoder = make_image_encoder(SIDE_OF_THE_TOP_PICTURE)
            feature_count += IMAGE_FEATURE_COUNT
        if cameras != TOP_CAMERA_ONLY:
            self.wrist_image_encoder = make_image_encoder(SIDE_OF_THE_WRIST_PICTURE)
            feature_count += IMAGE_FEATURE_COUNT
        self.action_network = torch.nn.Sequential(
            torch.nn.Linear(feature_count, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_UNIT_COUNT, HIDDEN_UNIT_COUNT),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN_UNIT_COUNT, NUMBER_OF_JOINTS),
        )

    def forward(self, top_images: torch.Tensor, wrist_images: torch.Tensor, joint_values: torch.Tensor) -> torch.Tensor:
        features = [joint_values]
        if self.cameras != WRIST_CAMERA_ONLY:
            features.append(self.top_image_encoder(normalize_pixels(top_images)))
        if self.cameras != TOP_CAMERA_ONLY:
            features.append(self.wrist_image_encoder(normalize_pixels(wrist_images)))
        return self.action_network(torch.cat(features, dim=1))


def save_student(network: StudentNetwork, path: Path, training_facts: dict[str, object]) -> None:
    weights = {}
    for name, value in network.state_dict().items():
        weights[name] = value.cpu()
    contents = {"network": weights, "cameras": network.cameras, "training_facts": training_facts}
    torch.save(contents, path)


def load_the_student(path: Path) -> tuple[StudentNetwork, dict[str, object]]:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    network = StudentNetwork(contents["cameras"])
    network.load_state_dict(contents["network"])
    network.eval()
    return network, contents["training_facts"]


@dataclass(frozen=True)
class WhatTheStudentSees:
    """한 스텝에 student가 받는 입력."""

    top_picture: numpy.ndarray
    wrist_picture: numpy.ndarray
    joint_values: numpy.ndarray


class TableEnvironmentStudent:
    """student로 과제 환경의 에피소드를 실행한다. 환경과 판정은 teacher의 것과 같다."""

    def __init__(self, teacher: PickPolicy, motors: MotorValues | None = None) -> None:
        self.runner = PolicyInTheTableEnvironment(teacher, motors=motors)
        self.pictures = PicturesOfThePickTask(self.runner.environment.model)

    def make_student_observation(self, *, cameras_are_covered: bool = False) -> WhatTheStudentSees:
        """카메라를 가리면 두 이미지가 모두 검은색이 된다. 정말 카메라를 쓰는지 확인할 때 쓴다."""
        top_image, wrist_image = self.pictures.look(self.runner.environment.data)
        if cameras_are_covered:
            top_image = numpy.zeros_like(top_image)
            wrist_image = numpy.zeros_like(wrist_image)
        joint_values = self.runner.observation()[:NUMBER_OF_JOINT_VALUES] * SCALES_OF_THE_JOINT_VALUES
        return WhatTheStudentSees(top_image, wrist_image, joint_values)

    def run(self, student: StudentNetwork, episode: TrialToRun, *, cameras_are_covered: bool = False) -> EpisodeResult:
        self.runner.start(episode)
        is_episode_over = False
        information: dict[str, object] = {}
        while not is_episode_over:
            observed = self.make_student_observation(cameras_are_covered=cameras_are_covered)
            is_episode_over, information = self.runner.step_with(action_of_the_student(student, observed))
        is_success = bool(information["is_success"])
        return EpisodeResult(
            position_number=episode.number_of_the_place,
            forward_m=episode.forward,
            left_m=episode.left,
            yaw_deg=float(numpy.rad2deg(episode.turn)),
            is_success=is_success,
            duration_s=float(information["seconds_of_the_trial"]),
            outcome=self.runner.get_outcome(is_success=is_success),
        )

    def close(self) -> None:
        self.pictures.close()


def action_of_the_student(student: StudentNetwork, observed: WhatTheStudentSees) -> numpy.ndarray:
    with torch.no_grad():
        actions = student(
            torch.from_numpy(observed.top_picture[None]),
            torch.from_numpy(observed.wrist_picture[None]),
            torch.from_numpy(observed.joint_values[None]),
        )
    return actions.numpy()[0]
