"""ROS 2로 돌린 시도 하나의 움직임(take_the_motion_out.py가 쓴 파일)을 읽고, 그림과 영상에 쓸 값을 셈한다."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from numpy.typing import NDArray
from so101_table_environment import SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from so101_table_scene import NAME_OF_THE_BLOCK, SIDE_OF_THE_BLOCK

# 블록의 가운데가 책상에 놓인 높이보다 이만큼(m) 넘게 높아지면 들렸다고 본다.
HEIGHT_THAT_COUNTS_AS_LIFTED = 0.01
CENTIMETERS_IN_A_METER = 100.0


@dataclass(frozen=True)
class MotionOfATrial:
    """시각은 정책이 첫 목표를 낸 때를 0으로 센 초다. 배열의 첫 축은 장면이다."""

    seconds: NDArray[numpy.float64]
    positions: NDArray[numpy.float64]
    seconds_in_the_box: NDArray[numpy.float64]
    seconds_of_the_targets: NDArray[numpy.float64]
    picture_to_motor_ms: NDArray[numpy.float64]

    def second_of_the_success(self) -> float | None:
        """블록이 상자 안에 1초 있은 때. 성공하지 못했으면 없다."""
        has_stayed = self.seconds_in_the_box >= SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX
        if not numpy.any(has_stayed):
            return None
        return float(self.seconds[numpy.argmax(has_stayed)])

    def scene_at(self, second: float) -> int:
        """그 시각에 보이던 장면의 번호. 첫 장면보다 앞이면 첫 장면이다."""
        return max(0, int(numpy.searchsorted(self.seconds, second, side="right")) - 1)


def load_the_motion(path: Path) -> MotionOfATrial:
    """블록을 놓고 정책이 깨어나기까지의 장면은 버린다."""
    with numpy.load(path) as contents:
        start = float(contents["seconds_of_the_targets"][0])
        first_scene = max(0, int(numpy.searchsorted(contents["seconds"], start, side="right")) - 1)
        return MotionOfATrial(
            seconds=contents["seconds"][first_scene:] - start,
            positions=contents["positions"][first_scene:],
            seconds_in_the_box=contents["seconds_in_the_box"][first_scene:],
            seconds_of_the_targets=contents["seconds_of_the_targets"] - start,
            picture_to_motor_ms=contents["picture_to_motor_ms"],
        )


def places_of_the_block(model: mujoco.MjModel, motion: MotionOfATrial) -> NDArray[numpy.float64]:
    """장면마다의 블록의 가운데(m)."""
    first = int(model.joint(NAME_OF_THE_BLOCK).qposadr[0])
    return motion.positions[:, first : first + 3]


def pushed_distances_cm(places: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
    """블록이 책상 위에서 처음 자리로부터 밀려난 거리. 들린 뒤로는 셈하지 않는다(NaN)."""
    distances = numpy.linalg.norm(places[:, :2] - places[0, :2], axis=1) * CENTIMETERS_IN_A_METER
    is_lifted = places[:, 2] > SIDE_OF_THE_BLOCK / 2 + HEIGHT_THAT_COUNTS_AS_LIFTED
    has_been_lifted = numpy.maximum.accumulate(is_lifted)
    return numpy.where(has_been_lifted, numpy.nan, distances)
