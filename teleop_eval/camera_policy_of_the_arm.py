"""카메라를 보는 정책(student)으로 관절의 새 목표를 낸다. ROS를 모른다.

과제 환경에서 돌리는 것(StudentInTheTableEnvironment)과 같은 계산을, 환경 없이 받은 값만으로 한다. 실제 로봇에서는
그 값이 카메라와 모터에서 온다.

  본 것(그림 둘, 관절의 각도와 속도, 지금의 목표) → 정책 → 목표를 옮길 양 → 새 목표(rad)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
from numpy.typing import NDArray
from pictures_of_the_pick_task import NUMBER_OF_COLORS, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_WRIST_PICTURE
from so101_pick_environments import HIGHEST_ACTION, LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP, LOWEST_ACTION
from so101_student_policy import (
    SCALES_OF_THE_JOINT_VALUES,
    StudentNetwork,
    WhatTheStudentSees,
    action_of_the_student,
    load_the_student,
)
from so101_table_environment import build_the_model_of_the_environment
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS


@dataclass(frozen=True)
class WhatTheArmSees:
    """정책이 한 번 판단하는 데 쓰는 값. 관절의 값은 그림이 찍힌 순간의 것이어야 한다. 단위는 rad, rad/s다."""

    top_picture: NDArray[numpy.uint8]
    wrist_picture: NDArray[numpy.uint8]
    angles: NDArray[numpy.float64]
    speeds: NDArray[numpy.float64]
    targets: NDArray[numpy.float64]


@dataclass(frozen=True)
class RangeOfTheTargets:
    """관절마다 목표를 둘 수 있는 가장 작은 각도와 가장 큰 각도(rad)."""

    lowest: NDArray[numpy.float64]
    highest: NDArray[numpy.float64]


class CameraPolicyOfTheArm:
    def __init__(self, student: StudentNetwork, limits: RangeOfTheTargets) -> None:
        self._student = student
        self._limits = limits
        self._compute_once_before_it_is_needed()

    def new_targets(self, seen: WhatTheArmSees) -> NDArray[numpy.float64]:
        joint_values = numpy.concatenate([seen.angles, seen.speeds, seen.targets - seen.angles]).astype(numpy.float32)
        action = action_of_the_student(
            self._student,
            WhatTheStudentSees(seen.top_picture, seen.wrist_picture, joint_values * SCALES_OF_THE_JOINT_VALUES),
        )
        action_inside = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION)
        wanted_targets = seen.targets + action_inside * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP
        return numpy.clip(wanted_targets, self._limits.lowest, self._limits.highest)

    def _compute_once_before_it_is_needed(self) -> None:
        """신경망의 첫 계산은 메모리를 잡느라 오래 걸린다. 팔을 움직이기 전에 해 둔다."""
        middle = (self._limits.lowest + self._limits.highest) / 2
        self.new_targets(
            WhatTheArmSees(
                top_picture=numpy.zeros(shape_of_a_picture(SIDE_OF_THE_TOP_PICTURE), dtype=numpy.uint8),
                wrist_picture=numpy.zeros(shape_of_a_picture(SIDE_OF_THE_WRIST_PICTURE), dtype=numpy.uint8),
                angles=middle,
                speeds=numpy.zeros_like(middle),
                targets=middle,
            )
        )


def shape_of_a_picture(side: int) -> tuple[int, int, int]:
    return side, side, NUMBER_OF_COLORS


def range_of_the_targets_in_the_training() -> RangeOfTheTargets:
    """정책이 배울 때의 범위. 과제 환경의 구동기가 받는 각도다."""
    model = build_the_model_of_the_environment()
    ranges = numpy.array([model.actuator(name).ctrlrange for name in NAMES_OF_THE_ARM_JOINTS])
    return RangeOfTheTargets(lowest=ranges[:, 0], highest=ranges[:, 1])


def load_the_camera_policy(file_of_the_policy: Path, limits: RangeOfTheTargets) -> CameraPolicyOfTheArm:
    student, _ = load_the_student(file_of_the_policy)
    return CameraPolicyOfTheArm(student, limits)
