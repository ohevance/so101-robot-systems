"""노드가 받은 메시지를 ROS를 모르는 쪽이 쓰는 값으로 옮긴다. 추론 노드와 기록을 다시 돌리는 쪽이 같은 것을 쓴다.

메시지의 형은 불러오지 않는다. 필드의 이름만 맞으면 되므로 ROS 없이 시험할 수 있다.
"""

import hashlib
from pathlib import Path

import numpy
from motion_of_the_arm_ahead import ArmAtAMoment
from numpy.typing import NDArray

NANOSECONDS_IN_A_SECOND = 1_000_000_000
NUMBER_OF_COLORS = 3
INDEX_OF_THE_GRIPPER = 5


def nanoseconds_of(stamp: object) -> int:
    """builtin_interfaces/Time을 ns로."""
    return stamp.sec * NANOSECONDS_IN_A_SECOND + stamp.nanosec


def sha256_of(path: Path) -> str:
    """어느 파일인지 가리는 값. PolicyInUse에 적는다."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def picture_from(message: object) -> NDArray[numpy.uint8]:
    """sensor_msgs/Image(rgb8)를 높이, 폭, 색의 배열로. 복사하지 않는다."""
    return numpy.frombuffer(message.data, dtype=numpy.uint8).reshape(message.height, message.width, NUMBER_OF_COLORS)


def arm_in(report: object, session: int) -> ArmAtAMoment:
    """ArmReport에 적힌 팔. session은 지금 팔을 쥔 정책의 것이다. 다른 쪽의 목표를 따르는 중이면 받은 번호는 0이다."""
    number_of_the_last_targets = 0
    if report.session == session:
        number_of_the_last_targets = report.sequence
    return ArmAtAMoment(
        time_ns=nanoseconds_of(report.header.stamp),
        angles=numpy.asarray(report.positions),
        speeds=numpy.asarray(report.velocities),
        commanded=numpy.asarray(report.targets),
        destination=numpy.asarray(report.destination),
        number_of_the_last_targets=number_of_the_last_targets,
    )


def place_to_stand_in(report: object) -> NDArray[numpy.float64]:
    """서라고 하면 제어기가 지킬 자리. 팔은 잰 자리에 서고 집게는 주던 목표를 지킨다(joint_target_gate.hpp)."""
    place = numpy.array(report.positions, dtype=numpy.float64)
    place[INDEX_OF_THE_GRIPPER] = report.targets[INDEX_OF_THE_GRIPPER]
    return place
