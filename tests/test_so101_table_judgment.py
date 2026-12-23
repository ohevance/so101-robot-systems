"""블록이 상자 안에 있는지의 판정(reinforcement_learning/so101_table_judgment.py)을 경계값으로 확인한다.

판정 함수는 숫자만 받으므로 MuJoCo의 계산 없이 시험한다.
치수를 가져오는 so101_table_scene.py가 mujoco를 불러오기 때문에, MuJoCo가 설치돼 있지 않은 곳에서는 건너뛴다.
"""

import math

import pytest

pytest.importorskip("mujoco")

import so101_table_judgment as judgment  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

HEIGHT_OF_A_BLOCK_LYING_IN_THE_BOX = 0.02
HEIGHT_OF_A_BLOCK_LYING_ON_THE_DESK = 0.015
OUTER_HEIGHT_OF_THE_REAL_BOX = 0.07


def middle_of_the_box() -> tuple[float, float]:
    limits = judgment.inner_limits_of_the_box()
    return (limits.lowest_x + limits.highest_x) / 2, (limits.lowest_y + limits.highest_y) / 2


def judgment_of_a_released_block_at(forward: float, left: float, height: float) -> judgment.JudgmentOfTheBlock:
    return judgment.judge_the_block((forward, left, height), arm_touches_the_block=False)


def test_a_released_block_lying_in_the_box_is_in_the_box() -> None:
    x_of_the_middle, y_of_the_middle = middle_of_the_box()

    result = judgment_of_a_released_block_at(x_of_the_middle, y_of_the_middle, HEIGHT_OF_A_BLOCK_LYING_IN_THE_BOX)

    assert result.is_between_the_walls
    assert result.is_below_the_rim
    assert result.is_released_by_the_arm
    assert result.block_is_in_the_box()


def test_a_block_on_the_desk_next_to_the_box_is_not_in_the_box() -> None:
    limits = judgment.inner_limits_of_the_box()
    _, y_of_the_middle = middle_of_the_box()
    five_centimeters_outside_the_wall = limits.lowest_x - 0.05

    result = judgment_of_a_released_block_at(
        five_centimeters_outside_the_wall, y_of_the_middle, HEIGHT_OF_A_BLOCK_LYING_ON_THE_DESK
    )

    assert not result.is_between_the_walls
    assert result.is_below_the_rim
    assert not result.block_is_in_the_box()


def test_the_inner_face_of_a_wall_is_outside_and_the_nearest_value_inside_it_is_inside() -> None:
    limits = judgment.inner_limits_of_the_box()
    x_of_the_middle, y_of_the_middle = middle_of_the_box()
    height = HEIGHT_OF_A_BLOCK_LYING_IN_THE_BOX

    assert not judgment_of_a_released_block_at(limits.highest_x, y_of_the_middle, height).is_between_the_walls
    assert not judgment_of_a_released_block_at(limits.lowest_x, y_of_the_middle, height).is_between_the_walls
    assert not judgment_of_a_released_block_at(x_of_the_middle, limits.highest_y, height).is_between_the_walls
    assert not judgment_of_a_released_block_at(x_of_the_middle, limits.lowest_y, height).is_between_the_walls

    just_inside_the_highest_x = math.nextafter(limits.highest_x, -math.inf)
    just_inside_the_lowest_x = math.nextafter(limits.lowest_x, math.inf)
    just_inside_the_highest_y = math.nextafter(limits.highest_y, -math.inf)
    just_inside_the_lowest_y = math.nextafter(limits.lowest_y, math.inf)
    assert judgment_of_a_released_block_at(just_inside_the_highest_x, y_of_the_middle, height).is_between_the_walls
    assert judgment_of_a_released_block_at(just_inside_the_lowest_x, y_of_the_middle, height).is_between_the_walls
    assert judgment_of_a_released_block_at(x_of_the_middle, just_inside_the_highest_y, height).is_between_the_walls
    assert judgment_of_a_released_block_at(x_of_the_middle, just_inside_the_lowest_y, height).is_between_the_walls


def test_the_top_of_the_wall_is_outside_and_the_nearest_value_below_it_is_inside() -> None:
    x_of_the_middle, y_of_the_middle = middle_of_the_box()
    height_of_the_rim = judgment.HEIGHT_OF_THE_RIM_OF_THE_BOX
    just_below_the_rim = math.nextafter(height_of_the_rim, -math.inf)

    assert not judgment_of_a_released_block_at(x_of_the_middle, y_of_the_middle, height_of_the_rim).is_below_the_rim
    assert judgment_of_a_released_block_at(x_of_the_middle, y_of_the_middle, just_below_the_rim).is_below_the_rim


def test_the_rim_is_as_high_as_the_real_box() -> None:
    assert judgment.HEIGHT_OF_THE_RIM_OF_THE_BOX == pytest.approx(OUTER_HEIGHT_OF_THE_REAL_BOX)


def test_a_block_the_arm_still_touches_is_not_in_the_box() -> None:
    x_of_the_middle, y_of_the_middle = middle_of_the_box()
    position_inside_the_box = (x_of_the_middle, y_of_the_middle, HEIGHT_OF_A_BLOCK_LYING_IN_THE_BOX)

    result = judgment.judge_the_block(position_inside_the_box, arm_touches_the_block=True)

    assert result.is_between_the_walls
    assert result.is_below_the_rim
    assert not result.is_released_by_the_arm
    assert not result.block_is_in_the_box()


@pytest.mark.parametrize("value_that_is_not_finite", [math.nan, math.inf, -math.inf])
def test_a_position_that_is_not_finite_is_refused(value_that_is_not_finite: float) -> None:
    x_of_the_middle, y_of_the_middle = middle_of_the_box()

    with pytest.raises(ValueError, match="유한하지 않은"):
        judgment.judge_the_block(
            (x_of_the_middle, y_of_the_middle, value_that_is_not_finite), arm_touches_the_block=False
        )
