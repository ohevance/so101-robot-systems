import os

import mujoco
import numpy
import pytest
from numpy.typing import NDArray
from scene_in_a_video import SceneInAVideo
from so101_table_environment import build_the_model_of_the_environment

# 화면이 없는 PC에서 그리는 방식을 정하지 않으면 MuJoCo가 프로그램을 통째로 끝낸다.
pytestmark = pytest.mark.skipif("MUJOCO_GL" not in os.environ, reason="그림을 그리는 방식(MUJOCO_GL)을 정하지 않은 PC")

WIDTH, HEIGHT = 410, 330
# 상자 뒤의 빈 책상. 책상이 제 몸에 그림자를 드리우면 여기에 줄무늬가 생긴다.
ROWS_OF_THE_EMPTY_DESK = slice(100, 140)
COLUMNS_OF_THE_EMPTY_DESK = slice(300, 400)


def positions_at_the_start() -> NDArray[numpy.float64]:
    model = build_the_model_of_the_environment()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data.qpos.copy()


def test_the_empty_desk_has_one_color() -> None:
    picture = SceneInAVideo(WIDTH, HEIGHT).picture_of(positions_at_the_start())
    empty_desk = picture[ROWS_OF_THE_EMPTY_DESK, COLUMNS_OF_THE_EMPTY_DESK].reshape(-1, 3)
    assert len(numpy.unique(empty_desk, axis=0)) == 1


def test_a_pose_that_did_not_change_is_not_drawn_again() -> None:
    scene = SceneInAVideo(WIDTH, HEIGHT)
    positions = positions_at_the_start()
    first = scene.picture_of(positions)
    assert scene.picture_of(positions.copy()) is first
    moved = positions.copy()
    moved[0] += 0.2
    assert scene.picture_of(moved) is not first
