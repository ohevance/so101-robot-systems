"""모터의 눈금과 관절의 각도(rad)를 서로 바꾼다. 값은 팔마다 다르고, LeRobot으로 보정할 때 정해진다.

드라이버(C++의 CalibrationOfAMotor)와 시뮬레이션이 같은 파일(so101_description의 follower_calibration.json)을 읽는다.
식은 LeRobot의 것과 같다:
팔의 관절은 두 끝의 가운데가 0도이고 한 눈금이 360/4095도다. 집게는 두 끝이 닫힘과 열림이고 그 사이를 고르게 나눈다.

LeRobot의 0도는 사람이 팔을 가운데 자세로 놓고 정한 것이라 로봇 파일의 0도와 다르다. 실제 팔에서는 그 차이(영점)를
더한 파일(real_arm_calibration.json)을 쓴다.
"""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy
from numpy.typing import NDArray

HIGHEST_TICK = 4095
RADIANS_OF_ONE_TICK = 2.0 * math.pi / HIGHEST_TICK
NAME_OF_THE_JAW = "gripper"


@dataclass(frozen=True)
class CalibrationOfAJoint:
    """관절 하나. ticks_at_zero는 각도가 0일 때의 눈금이다."""

    name: str
    id: int
    lowest_ticks: int
    highest_ticks: int
    ticks_at_zero: float
    radians_per_tick: float

    def __post_init__(self) -> None:
        if not 0 <= self.lowest_ticks < self.highest_ticks <= HIGHEST_TICK:
            raise ValueError(f"{self.name}: 눈금의 끝이 맞지 않습니다: {self.lowest_ticks}, {self.highest_ticks}")
        if not math.isfinite(self.radians_per_tick) or self.radians_per_tick == 0.0:
            raise ValueError(f"{self.name}: 한 눈금의 각도가 맞지 않습니다: {self.radians_per_tick}")


def calibration_of_an_arm_joint(name: str, id_of_the_motor: int, range_min: int, range_max: int) -> CalibrationOfAJoint:
    """LeRobot의 보정 값(range_min, range_max)에서. 두 끝의 가운데가 0도다."""
    middle = (range_min + range_max) / 2
    return CalibrationOfAJoint(name, id_of_the_motor, range_min, range_max, middle, RADIANS_OF_ONE_TICK)


def calibration_of_the_jaw(
    id_of_the_motor: int, range_min: int, range_max: int, closed_and_open: tuple[float, float]
) -> CalibrationOfAJoint:
    """집게는 range_min이 닫힘, range_max가 열림이다. closed_and_open은 그 두 자리의 각도(rad)다."""
    closed, opened = closed_and_open
    radians_per_tick = (opened - closed) / (range_max - range_min)
    ticks_at_zero = range_min - closed / radians_per_tick
    return CalibrationOfAJoint(NAME_OF_THE_JAW, id_of_the_motor, range_min, range_max, ticks_at_zero, radians_per_tick)


def with_the_zero(joint: CalibrationOfAJoint, radians_to_add: float) -> CalibrationOfAJoint:
    """읽은 각도에 radians_to_add를 더한 것이 로봇 파일의 각도가 되도록, 0도의 눈금을 옮긴다."""
    return replace(joint, ticks_at_zero=joint.ticks_at_zero - radians_to_add / joint.radians_per_tick)


class CalibrationOfTheArm:
    """관절 여섯 개의 값을 배열로 갖고, 한꺼번에 바꾼다."""

    def __init__(self, joints: tuple[CalibrationOfAJoint, ...]) -> None:
        self.joints = joints
        self.ids = tuple(joint.id for joint in joints)
        self.names = tuple(joint.name for joint in joints)
        self._ticks_at_zero = numpy.array([joint.ticks_at_zero for joint in joints])
        self._radians_per_tick = numpy.array([joint.radians_per_tick for joint in joints])

    def angles_of(self, ticks: NDArray[numpy.int64]) -> NDArray[numpy.float64]:
        return (ticks - self._ticks_at_zero) * self._radians_per_tick

    def nearest_ticks_of(self, angles: NDArray[numpy.float64]) -> NDArray[numpy.int64]:
        """그 각도에 있는 모터가 알려 줄 눈금. 모터는 눈금 사이의 자리를 모른다."""
        exact_ticks = self._ticks_at_zero + angles / self._radians_per_tick
        return numpy.rint(exact_ticks).astype(numpy.int64)

    def ticks_per_second_of(self, speeds: NDArray[numpy.float64]) -> NDArray[numpy.int64]:
        return numpy.rint(speeds / self._radians_per_tick).astype(numpy.int64)


def load_the_calibration(path: Path) -> CalibrationOfTheArm:
    contents = json.loads(path.read_text(encoding="utf-8"))
    joints = []
    for name, values in contents.items():
        joints.append(CalibrationOfAJoint(name=name, **values))
    return CalibrationOfTheArm(tuple(joints))


def text_of_the_calibration(calibration: CalibrationOfTheArm) -> str:
    contents = {}
    for joint in calibration.joints:
        values = asdict(joint)
        name = values.pop("name")
        contents[name] = values
    return json.dumps(contents, ensure_ascii=False, indent=2) + "\n"
