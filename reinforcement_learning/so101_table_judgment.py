"""블록이 상자 안에 있는지를 판정한다.

실제 평가에서는 사람이 "팔이 멈췄을 때 블록이 상자 안에 있음"을 보고 성공을 적었다
(docs/decisions/0006-evaluation-protocol.md). 시뮬레이션에서는 같은 기준을 조건 세 가지로 나눠 숫자로 확인한다.

1. 블록의 가운데가 상자의 네 벽 사이에 있다.
2. 블록의 가운데가 상자의 벽 윗면보다 낮다.
3. 팔이 블록에 닿아 있지 않다(블록을 놓았다).

이 파일의 함수는 위치와 접촉 여부만 받아 판단한다. MuJoCo에서 그 값을 읽는 일은 so101_table_environment.py가 한다.
좌표와 단위는 so101_table_scene.py와 같다(x는 팔의 앞, y는 팔의 왼쪽, z는 위. 단위는 m).
"""

import math
from dataclasses import dataclass

from so101_table_scene import (
    BOX_FLOOR_THICKNESS_M,
    BOX_INNER_HEIGHT_M,
    BOX_INNER_LENGTH_X_M,
    BOX_INNER_LENGTH_Y_M,
    CENTER_OF_THE_BOX,
)

# 상자의 벽 윗면의 높이다(책상에서 측정한 높이).
BOX_RIM_HEIGHT_M = BOX_FLOOR_THICKNESS_M + BOX_INNER_HEIGHT_M


@dataclass(frozen=True)
class BoxInnerLimits:
    """상자의 안쪽 벽면 네 곳의 위치다. 블록의 가운데가 이 사이에 있어야 상자의 벽 사이에 있는 것이다."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float


@dataclass(frozen=True)
class JudgmentOfTheBlock:
    """블록이 상자 안에 있는지를 조건 세 가지로 나눠 저장한다."""

    is_between_the_walls: bool
    is_below_the_rim: bool
    is_released_by_the_arm: bool

    def block_is_in_the_box(self) -> bool:
        """세 조건이 모두 참이어야 "상자 안"이다."""
        return self.is_between_the_walls and self.is_below_the_rim and self.is_released_by_the_arm


def compute_box_inner_limits(box_center_m: tuple[float, float] = CENTER_OF_THE_BOX) -> BoxInnerLimits:
    """상자의 가운데와 안쪽 치수로 안쪽 벽면 네 곳의 위치를 계산한다."""
    center_x, center_y = box_center_m
    half_inner_length_x = BOX_INNER_LENGTH_X_M / 2
    half_inner_length_y = BOX_INNER_LENGTH_Y_M / 2
    return BoxInnerLimits(
        min_x=center_x - half_inner_length_x,
        max_x=center_x + half_inner_length_x,
        min_y=center_y - half_inner_length_y,
        max_y=center_y + half_inner_length_y,
    )


def judge_block(block_position: tuple[float, float, float], *, is_arm_touching_block: bool) -> JudgmentOfTheBlock:
    """블록의 가운데 위치와, 팔이 블록에 닿아 있는지를 받아 판정한다.

    벽의 안쪽 면이나 벽의 윗면에 정확히 걸친 값은 "안"으로 보지 않는다(경계는 포함하지 않는다).
    위치에 NaN이나 무한대가 있으면 판정하지 않고 ValueError를 낸다.
    """
    for value in block_position:
        if not math.isfinite(value):
            message = f"블록의 위치에 유한하지 않은 값이 있습니다: {block_position}"
            raise ValueError(message)

    forward, left, height = block_position
    limits = compute_box_inner_limits()
    is_between_walls_along_x = limits.min_x < forward < limits.max_x
    is_between_walls_along_y = limits.min_y < left < limits.max_y
    return JudgmentOfTheBlock(
        is_between_the_walls=is_between_walls_along_x and is_between_walls_along_y,
        is_below_the_rim=height < BOX_RIM_HEIGHT_M,
        is_released_by_the_arm=not is_arm_touching_block,
    )
