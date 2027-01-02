"""블록 집어 넣기를 카메라로 본 이미지. 위쪽 카메라와 손목 카메라의 이미지를 작게 렌더링한다.

팔은 로봇 모델의 충돌용 도형으로 그린다. 눈에 보이는 모양의 메시는 삼각형이 35만 개라서, CPU로 그리면 11배쯤 느리다.
충돌용 도형은 노란색으로 바꾼다. 로봇 모델에서는 집게의 충돌용 도형이 빨간색이라서 빨간 블록과 구분하기 어렵다.
그림자와 가장자리 다듬기(안티에일리어싱)는 끈다.
"""

import mujoco
import numpy
from so101_table_scene import NAME_OF_THE_TOP_CAMERA

NAME_OF_THE_WRIST_CAMERA = "wrist_cam"
SIDE_OF_THE_TOP_PICTURE = 96
SIDE_OF_THE_WRIST_PICTURE = 64
NUMBER_OF_COLORS = 3
TABLE_GEOM_GROUP = 0
COLLISION_GEOM_GROUP = 3
ARM_COLOR = (0.95, 0.78, 0.10, 1.0)
NO_MATERIAL = -1


def make_simple_shape_options() -> mujoco.MjvOption:
    """책상 위의 물건과 팔의 충돌용 도형만 보이게 한다."""
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[TABLE_GEOM_GROUP] = 1
    options.geomgroup[COLLISION_GEOM_GROUP] = 1
    return options


class PicturesOfThePickTask:
    """지금 상태를 두 카메라로 렌더링한다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        arm_geoms = model.geom_group == COLLISION_GEOM_GROUP
        model.geom_rgba[arm_geoms] = ARM_COLOR
        model.geom_matid[arm_geoms] = NO_MATERIAL
        model.vis.quality.offsamples = 0
        self.options = make_simple_shape_options()
        self.renderer_of_the_top = self.make_renderer(model, SIDE_OF_THE_TOP_PICTURE)
        self.renderer_of_the_wrist = self.make_renderer(model, SIDE_OF_THE_WRIST_PICTURE)

    def make_renderer(self, model: mujoco.MjModel, side: int) -> mujoco.Renderer:
        renderer = mujoco.Renderer(model, side, side)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return renderer

    def look(self, data: mujoco.MjData) -> tuple[numpy.ndarray, numpy.ndarray]:
        """(위쪽 카메라의 이미지, 손목 카메라의 이미지). 값은 0에서 255까지다."""
        self.renderer_of_the_top.update_scene(data, NAME_OF_THE_TOP_CAMERA, self.options)
        top_image = self.renderer_of_the_top.render().copy()
        self.renderer_of_the_wrist.update_scene(data, NAME_OF_THE_WRIST_CAMERA, self.options)
        wrist_image = self.renderer_of_the_wrist.render().copy()
        return top_image, wrist_image

    def close(self) -> None:
        self.renderer_of_the_top.close()
        self.renderer_of_the_wrist.close()
