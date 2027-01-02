"""블록이 상자 안에 있는지의 판정(reinforcement_learning/so101_table_judgment.py)을 경계값으로 확인한다.

판정 함수는 숫자만 받으므로 MuJoCo의 계산 없이 시험한다.
치수를 가져오는 so101_table_scene.py가 mujoco를 불러오기 때문에, MuJoCo가 설치돼 있지 않은 곳에서는 건너뛴다.
"""

import math

import pytest

pytest.importorskip("mujoco")

import so101_table_judgment as judgment  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

BLOCK_HEIGHT_IN_BOX = 0.02
BLOCK_HEIGHT_ON_DESK = 0.015
REAL_BOX_OUTER_HEIGHT = 0.07


def get_box_middle() -> tuple[float, float]:
    limits = judgment.compute_box_inner_limits()
    return (limits.min_x + limits.max_x) / 2, (limits.min_y + limits.max_y) / 2


def judge_released_block_at(forward: float, left: float, height: float) -> judgment.JudgmentOfTheBlock:
    return judgment.judge_block((forward, left, height), is_arm_touching_block=False)


def test_released_block_inside_box_is_in_box() -> None:
    middle_x, middle_y = get_box_middle()

    result = judge_released_block_at(middle_x, middle_y, BLOCK_HEIGHT_IN_BOX)

    assert result.is_between_the_walls
    assert result.is_below_the_rim
    assert result.is_released_by_the_arm
    assert result.block_is_in_the_box()


def test_block_next_to_box_is_not_in_box() -> None:
    limits = judgment.compute_box_inner_limits()
    _, middle_y = get_box_middle()
    x_outside_wall = limits.min_x - 0.05

    result = judge_released_block_at(x_outside_wall, middle_y, BLOCK_HEIGHT_ON_DESK)

    assert not result.is_between_the_walls
    assert result.is_below_the_rim
    assert not result.block_is_in_the_box()


def test_inner_wall_face_is_outside_the_box() -> None:
    limits = judgment.compute_box_inner_limits()
    middle_x, middle_y = get_box_middle()
    height = BLOCK_HEIGHT_IN_BOX

    assert not judge_released_block_at(limits.max_x, middle_y, height).is_between_the_walls
    assert not judge_released_block_at(limits.min_x, middle_y, height).is_between_the_walls
    assert not judge_released_block_at(middle_x, limits.max_y, height).is_between_the_walls
    assert not judge_released_block_at(middle_x, limits.min_y, height).is_between_the_walls

    just_inside_max_x = math.nextafter(limits.max_x, -math.inf)
    just_inside_min_x = math.nextafter(limits.min_x, math.inf)
    just_inside_max_y = math.nextafter(limits.max_y, -math.inf)
    just_inside_min_y = math.nextafter(limits.min_y, math.inf)
    assert judge_released_block_at(just_inside_max_x, middle_y, height).is_between_the_walls
    assert judge_released_block_at(just_inside_min_x, middle_y, height).is_between_the_walls
    assert judge_released_block_at(middle_x, just_inside_max_y, height).is_between_the_walls
    assert judge_released_block_at(middle_x, just_inside_min_y, height).is_between_the_walls


def test_wall_top_is_outside_the_box() -> None:
    middle_x, middle_y = get_box_middle()
    rim_height = judgment.BOX_RIM_HEIGHT_M
    just_below_rim = math.nextafter(rim_height, -math.inf)

    assert not judge_released_block_at(middle_x, middle_y, rim_height).is_below_the_rim
    assert judge_released_block_at(middle_x, middle_y, just_below_rim).is_below_the_rim


def test_rim_height_matches_real_box() -> None:
    assert judgment.BOX_RIM_HEIGHT_M == pytest.approx(REAL_BOX_OUTER_HEIGHT)


def test_block_touched_by_arm_is_not_in_box() -> None:
    middle_x, middle_y = get_box_middle()
    position_inside_box = (middle_x, middle_y, BLOCK_HEIGHT_IN_BOX)

    result = judgment.judge_block(position_inside_box, is_arm_touching_block=True)

    assert result.is_between_the_walls
    assert result.is_below_the_rim
    assert not result.is_released_by_the_arm
    assert not result.block_is_in_the_box()


@pytest.mark.parametrize("non_finite_value", [math.nan, math.inf, -math.inf])
def test_non_finite_position_is_rejected(non_finite_value: float) -> None:
    middle_x, middle_y = get_box_middle()

    with pytest.raises(ValueError, match="유한하지 않은"):
        judgment.judge_block((middle_x, middle_y, non_finite_value), is_arm_touching_block=False)
