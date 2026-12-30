"""카메라를 보는 student 정책: 신경망, 저장하고 읽기, 과제 환경에서 돌리기.

student가 받는 것은 카메라의 그림과, 실제 로봇도 아는 관절의 값(각도, 속도, 목표와의 차이) 18개뿐이다.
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
from so101_pick_policy import PickPolicy, PolicyInTheTableEnvironment, ResultOfATrial, TrialToRun

NAME_OF_THE_STUDENT_FILE = "student.pt"
BOTH_CAMERAS = "both"
ONLY_THE_TOP_CAMERA = "top"
ONLY_THE_WRIST_CAMERA = "wrist"
CHOICES_OF_THE_CAMERAS = (BOTH_CAMERAS, ONLY_THE_TOP_CAMERA, ONLY_THE_WRIST_CAMERA)

NUMBER_OF_JOINT_VALUES = 3 * NUMBER_OF_JOINTS
# 각도(rad), 속도(rad/s), 목표와의 차이(rad)를 비슷한 크기로 맞춘다.
SCALES_OF_THE_JOINT_VALUES = numpy.repeat([1.0, 0.2, 3.0], NUMBER_OF_JOINTS).astype(numpy.float32)
NUMBER_OF_FEATURES_OF_A_PICTURE = 128
NUMBER_OF_HIDDEN_UNITS = 256
LARGEST_BRIGHTNESS = 255.0
MIDDLE_OF_THE_BRIGHTNESS = 0.5


def network_that_reads_a_picture(side: int) -> torch.nn.Sequential:
    """그림 한 장을 값 128개로 줄인다."""
    layers_that_look = torch.nn.Sequential(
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
        number_of_values = layers_that_look(torch.zeros(1, NUMBER_OF_COLORS, side, side)).shape[1]
    return torch.nn.Sequential(
        layers_that_look,
        torch.nn.Linear(number_of_values, NUMBER_OF_FEATURES_OF_A_PICTURE),
        torch.nn.LayerNorm(NUMBER_OF_FEATURES_OF_A_PICTURE),
        torch.nn.Tanh(),
    )


def values_of_the_pixels(pictures: torch.Tensor) -> torch.Tensor:
    """(장, 세로, 가로, 색)의 0~255를 (장, 색, 세로, 가로)의 -0.5~0.5로 바꾼다."""
    return pictures.permute(0, 3, 1, 2).float() / LARGEST_BRIGHTNESS - MIDDLE_OF_THE_BRIGHTNESS


class StudentNetwork(torch.nn.Module):
    """카메라의 그림과 관절의 값에서 행동 여섯 개를 낸다."""

    def __init__(self, cameras: str) -> None:
        super().__init__()
        if cameras not in CHOICES_OF_THE_CAMERAS:
            raise ValueError(f"모르는 카메라입니다: {cameras}")
        self.cameras = cameras
        number_of_features = NUMBER_OF_JOINT_VALUES
        if cameras != ONLY_THE_WRIST_CAMERA:
            self.reader_of_the_top = network_that_reads_a_picture(SIDE_OF_THE_TOP_PICTURE)
            number_of_features += NUMBER_OF_FEATURES_OF_A_PICTURE
        if cameras != ONLY_THE_TOP_CAMERA:
            self.reader_of_the_wrist = network_that_reads_a_picture(SIDE_OF_THE_WRIST_PICTURE)
            number_of_features += NUMBER_OF_FEATURES_OF_A_PICTURE
        self.network_of_the_action = torch.nn.Sequential(
            torch.nn.Linear(number_of_features, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
            torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, NUMBER_OF_HIDDEN_UNITS),
            torch.nn.ReLU(),
            torch.nn.Linear(NUMBER_OF_HIDDEN_UNITS, NUMBER_OF_JOINTS),
        )

    def forward(
        self, top_pictures: torch.Tensor, wrist_pictures: torch.Tensor, joint_values: torch.Tensor
    ) -> torch.Tensor:
        features = [joint_values]
        if self.cameras != ONLY_THE_WRIST_CAMERA:
            features.append(self.reader_of_the_top(values_of_the_pixels(top_pictures)))
        if self.cameras != ONLY_THE_TOP_CAMERA:
            features.append(self.reader_of_the_wrist(values_of_the_pixels(wrist_pictures)))
        return self.network_of_the_action(torch.cat(features, dim=1))


def save_the_student(network: StudentNetwork, path: Path, facts_of_the_training: dict[str, object]) -> None:
    weights = {}
    for name, value in network.state_dict().items():
        weights[name] = value.cpu()
    contents = {"network": weights, "cameras": network.cameras, "facts_of_the_training": facts_of_the_training}
    torch.save(contents, path)


def load_the_student(path: Path) -> tuple[StudentNetwork, dict[str, object]]:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    network = StudentNetwork(contents["cameras"])
    network.load_state_dict(contents["network"])
    network.eval()
    return network, contents["facts_of_the_training"]


@dataclass(frozen=True)
class WhatTheStudentSees:
    """한 스텝에 student가 받는 것."""

    top_picture: numpy.ndarray
    wrist_picture: numpy.ndarray
    joint_values: numpy.ndarray


class StudentInTheTableEnvironment:
    """student가 과제 환경의 시도를 돌린다. 환경과 판정은 teacher의 것과 같다."""

    def __init__(self, teacher: PickPolicy, motors: MotorValues | None = None) -> None:
        self.runner = PolicyInTheTableEnvironment(teacher, motors=motors)
        self.pictures = PicturesOfThePickTask(self.runner.environment.model)

    def what_the_student_sees(self, *, cameras_are_covered: bool = False) -> WhatTheStudentSees:
        """카메라를 가리면 두 그림이 모두 검정이 된다. 정말 카메라를 쓰는지 볼 때 쓴다."""
        top_picture, wrist_picture = self.pictures.look(self.runner.environment.data)
        if cameras_are_covered:
            top_picture = numpy.zeros_like(top_picture)
            wrist_picture = numpy.zeros_like(wrist_picture)
        joint_values = self.runner.observation()[:NUMBER_OF_JOINT_VALUES] * SCALES_OF_THE_JOINT_VALUES
        return WhatTheStudentSees(top_picture, wrist_picture, joint_values)

    def run(self, student: StudentNetwork, trial: TrialToRun, *, cameras_are_covered: bool = False) -> ResultOfATrial:
        self.runner.start(trial)
        trial_is_over = False
        information: dict[str, object] = {}
        while not trial_is_over:
            seen = self.what_the_student_sees(cameras_are_covered=cameras_are_covered)
            trial_is_over, information = self.runner.step_with(action_of_the_student(student, seen))
        is_success = bool(information["is_success"])
        return ResultOfATrial(
            number_of_the_place=trial.number_of_the_place,
            forward=trial.forward,
            left=trial.left,
            turn_in_degrees=float(numpy.rad2deg(trial.turn)),
            is_success=is_success,
            seconds=float(information["seconds_of_the_trial"]),
            how_far=self.runner.how_far_it_went(is_success=is_success),
        )

    def close(self) -> None:
        self.pictures.close()


def action_of_the_student(student: StudentNetwork, seen: WhatTheStudentSees) -> numpy.ndarray:
    with torch.no_grad():
        actions = student(
            torch.from_numpy(seen.top_picture[None]),
            torch.from_numpy(seen.wrist_picture[None]),
            torch.from_numpy(seen.joint_values[None]),
        )
    return actions.numpy()[0]
