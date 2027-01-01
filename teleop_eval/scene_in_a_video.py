"""영상의 왼쪽에 넣는 책상의 장면. 기록에 남은 자세(qpos)를 그대로 그린다."""

from dataclasses import dataclass

import mujoco
import numpy
from numpy.typing import NDArray
from so101_table_environment import build_the_model_of_the_environment

SAMPLES_FOR_SMOOTH_EDGES = 4
NAME_OF_THE_DESK = "desk"
# 자세가 이보다 적게 바뀌었으면 앞의 그림을 다시 쓴다. 팔이 서 있는 동안 같은 그림을 여러 번 그리지 않게 한다.
SMALLEST_CHANGE_TO_DRAW = 1e-4


@dataclass(frozen=True)
class ViewOfTheDesk:
    """보는 점(m)과, 그 점에서 떨어진 거리(m), 돌아간 각도와 내려다보는 각도(도)."""

    point: tuple[float, float, float]
    distance: float
    turn: float
    elevation: float


USUAL_VIEW = ViewOfTheDesk(point=(0.19, 0.06, 0.09), distance=0.62, turn=150.0, elevation=-28.0)


class SceneInAVideo:
    def __init__(self, width: int, height: int, view: ViewOfTheDesk = USUAL_VIEW) -> None:
        self._model = build_the_model_of_the_environment()
        self._model.vis.quality.offsamples = SAMPLES_FOR_SMOOTH_EDGES
        self._model.vis.global_.offwidth = width
        self._model.vis.global_.offheight = height
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model, height=height, width=width)
        self._camera = mujoco.MjvCamera()
        self._camera.lookat[:] = view.point
        self._camera.distance = view.distance
        self._camera.azimuth = view.turn
        self._camera.elevation = view.elevation
        self._positions_drawn: NDArray[numpy.float64] | None = None
        self._picture_drawn: NDArray[numpy.uint8] | None = None

    def picture_of(self, positions: NDArray[numpy.float64]) -> NDArray[numpy.uint8]:
        if self._positions_drawn is None or not self._looks_the_same(positions):
            self._data.qpos[:] = positions
            mujoco.mj_forward(self._model, self._data)
            self._renderer.update_scene(self._data, camera=self._camera)
            self._let_the_desk_cast_no_shadow()
            self._picture_drawn = self._renderer.render()
            self._positions_drawn = positions.copy()
        return self._picture_drawn

    def _let_the_desk_cast_no_shadow(self) -> None:
        """책상이 제 몸에 드리운 그림자가 줄무늬로 남지 않게 한다. 장식으로 적힌 것은 그림자를 만들지 않는다."""
        desk = self._model.geom(NAME_OF_THE_DESK).id
        scene = self._renderer.scene
        for geom in scene.geoms[: scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == desk:
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR

    def _looks_the_same(self, positions: NDArray[numpy.float64]) -> bool:
        return bool(numpy.max(numpy.abs(positions - self._positions_drawn)) < SMALLEST_CHANGE_TO_DRAW)
