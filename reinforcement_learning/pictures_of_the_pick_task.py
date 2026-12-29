"""블록 집어 넣기를 카메라로 본 그림. 위쪽 카메라와 손목 카메라의 그림을 작게 그린다.

팔은 로봇 파일의 충돌용 도형으로 그린다. 보이는 모양의 메시는 삼각형이 35만 개라, CPU로 그리면 11배쯤 느리다.
충돌용 도형의 색은 노란색으로 바꾼다. 로봇 파일은 집게의 충돌용 도형을 빨갛게 두어 빨간 블록과 헷갈린다.
그림자와 가장자리 다듬기는 끈다.
"""

import mujoco
import numpy
from so101_table_scene import NAME_OF_THE_TOP_CAMERA

NAME_OF_THE_WRIST_CAMERA = "wrist_cam"
SIDE_OF_THE_TOP_PICTURE = 96
SIDE_OF_THE_WRIST_PICTURE = 64
NUMBER_OF_COLORS = 3
GROUP_OF_THE_TABLE = 0
GROUP_OF_THE_COLLISION_SHAPES = 3
COLOR_OF_THE_ARM = (0.95, 0.78, 0.10, 1.0)
NO_MATERIAL = -1


def options_that_show_simple_shapes() -> mujoco.MjvOption:
    """책상 위의 물건과 팔의 충돌용 도형만 보이게 한다."""
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[GROUP_OF_THE_TABLE] = 1
    options.geomgroup[GROUP_OF_THE_COLLISION_SHAPES] = 1
    return options


class PicturesOfThePickTask:
    """지금 상태를 두 카메라로 그린다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        shapes_of_the_arm = model.geom_group == GROUP_OF_THE_COLLISION_SHAPES
        model.geom_rgba[shapes_of_the_arm] = COLOR_OF_THE_ARM
        model.geom_matid[shapes_of_the_arm] = NO_MATERIAL
        model.vis.quality.offsamples = 0
        self.options = options_that_show_simple_shapes()
        self.renderer_of_the_top = self.new_renderer(model, SIDE_OF_THE_TOP_PICTURE)
        self.renderer_of_the_wrist = self.new_renderer(model, SIDE_OF_THE_WRIST_PICTURE)

    def new_renderer(self, model: mujoco.MjModel, side: int) -> mujoco.Renderer:
        renderer = mujoco.Renderer(model, side, side)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return renderer

    def look(self, data: mujoco.MjData) -> tuple[numpy.ndarray, numpy.ndarray]:
        """(위쪽 카메라의 그림, 손목 카메라의 그림). 값은 0에서 255까지다."""
        self.renderer_of_the_top.update_scene(data, NAME_OF_THE_TOP_CAMERA, self.options)
        top_picture = self.renderer_of_the_top.render().copy()
        self.renderer_of_the_wrist.update_scene(data, NAME_OF_THE_WRIST_CAMERA, self.options)
        wrist_picture = self.renderer_of_the_wrist.render().copy()
        return top_picture, wrist_picture

    def close(self) -> None:
        self.renderer_of_the_top.close()
        self.renderer_of_the_wrist.close()
