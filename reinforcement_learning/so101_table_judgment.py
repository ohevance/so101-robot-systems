"""블록이 상자 안에 있는지를 판정한다.

실제 평가에서는 사람이 "팔이 멈췄을 때 블록이 상자 안에 있음"을 보고 성공을 적었다
(docs/decisions/0006-evaluation-protocol.md). 시뮬레이션에서는 같은 기준을 조건 세 가지로 나눠 숫자로 본다.

1. 블록의 가운데가 상자의 네 벽 사이에 있다.
2. 블록의 가운데가 상자의 벽 윗면보다 낮다.
3. 팔이 블록에 닿아 있지 않다(블록을 놓았다).

이 파일의 함수는 자리와 접촉 여부만 받아 판단한다. MuJoCo에서 그 값을 읽는 일은 so101_table_environment.py가 한다.
좌표와 단위는 so101_table_scene.py와 같다(x는 팔의 앞, y는 팔의 왼쪽, z는 위. 단위는 m).
"""

import math
from dataclasses import dataclass

from so101_table_scene import (
    CENTER_OF_THE_BOX,
    INNER_HEIGHT_OF_THE_BOX,
    INNER_LENGTH_OF_THE_BOX_ALONG_X,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y,
    THICKNESS_OF_THE_BOX_FLOOR,
)

# 상자의 벽 윗면의 높이다(책상에서 잰 높이).
HEIGHT_OF_THE_RIM_OF_THE_BOX = THICKNESS_OF_THE_BOX_FLOOR + INNER_HEIGHT_OF_THE_BOX


@dataclass(frozen=True)
class InnerLimitsOfTheBox:
    """상자의 안쪽 벽면 네 곳의 자리다. 블록의 가운데가 이 사이에 있어야 벽 사이에 있는 것이다."""

    lowest_x: float
    highest_x: float
    lowest_y: float
    highest_y: float


@dataclass(frozen=True)
class JudgmentOfTheBlock:
    """블록이 상자 안에 있는지를 조건 세 가지로 나눠 담는다."""

    is_between_the_walls: bool
    is_below_the_rim: bool
    is_released_by_the_arm: bool

    def block_is_in_the_box(self) -> bool:
        """세 조건이 모두 참이어야 "상자 안"이다."""
        return self.is_between_the_walls and self.is_below_the_rim and self.is_released_by_the_arm


def inner_limits_of_the_box(box_center_m: tuple[float, float] = CENTER_OF_THE_BOX) -> InnerLimitsOfTheBox:
    """상자의 가운데와 안쪽 치수로 안쪽 벽면 네 곳의 자리를 계산한다."""
    x_of_the_center, y_of_the_center = box_center_m
    half_inner_length_along_x = INNER_LENGTH_OF_THE_BOX_ALONG_X / 2
    half_inner_length_along_y = INNER_LENGTH_OF_THE_BOX_ALONG_Y / 2
    return InnerLimitsOfTheBox(
        lowest_x=x_of_the_center - half_inner_length_along_x,
        highest_x=x_of_the_center + half_inner_length_along_x,
        lowest_y=y_of_the_center - half_inner_length_along_y,
        highest_y=y_of_the_center + half_inner_length_along_y,
    )


def judge_the_block(
    position_of_the_block: tuple[float, float, float], *, arm_touches_the_block: bool
) -> JudgmentOfTheBlock:
    """블록의 가운데 자리와 팔이 블록에 닿아 있는지를 받아 판정한다.

    벽의 안쪽 면이나 벽의 윗면에 정확히 걸친 값은 "안"으로 보지 않는다(경계는 포함하지 않는다).
    자리에 NaN이나 무한대가 있으면 판정하지 않고 ValueError를 낸다.
    """
    for value in position_of_the_block:
        if not math.isfinite(value):
            message = f"블록의 자리에 유한하지 않은 값이 있습니다: {position_of_the_block}"
            raise ValueError(message)

    forward, left, height = position_of_the_block
    limits = inner_limits_of_the_box()
    is_between_the_walls_along_x = limits.lowest_x < forward < limits.highest_x
    is_between_the_walls_along_y = limits.lowest_y < left < limits.highest_y
    return JudgmentOfTheBlock(
        is_between_the_walls=is_between_the_walls_along_x and is_between_the_walls_along_y,
        is_below_the_rim=height < HEIGHT_OF_THE_RIM_OF_THE_BOX,
        is_released_by_the_arm=not arm_touches_the_block,
    )
