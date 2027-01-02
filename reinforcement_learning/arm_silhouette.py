"""시뮬레이션의 팔을 책상 위의 카메라로 본 윤곽을 계산한다.

실제 팔은 플라스틱이 보라색이고 모터와 전선은 검은색이다. 그래서 로봇 모델의 부품을 플라스틱과 모터로 나누고,
플라스틱과 책상이 맞닿은 윤곽만 쓴다. 이미지에서는 보라색이 끝나는 곳이 그 윤곽이다. 플라스틱과 모터의 경계는 그늘과
전선 때문에 이미지에서 흐릿하고, 나사 구멍은 몇 픽셀밖에 안 되어서 쓰지 않는다.

손목 카메라를 고정하는 부품은 로봇 모델에 있는 것과 실제로 단 것의 모양이 조금 다르다. 그래서 뒤에 있는 것을 가리도록
그리기는 하지만, 이 부품의 윤곽은 쓰지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy
from overhead_camera import IMAGE_HEIGHT_PX, IMAGE_WIDTH_PX, OverheadCamera
from so101_table_scene import FILE_OF_THE_SO101_MODEL, NAMES_OF_THE_ARM_JOINTS

CAMERA_NAME = "over the desk"
CAMERA_MOUNT_BODY_NAME = "camera_mount"
# 손목의 회전(wrist_roll)과 함께 도는 부품들. 손목이 어느 쪽으로 돌아가 있는지 알기 전에는 이 부품들의 윤곽을 쓰지
# 않는다.
BODIES_ROTATED_BY_WRIST_ROLL = ("gripper", "moving_jaw_so101_v1")
# 로봇 모델에서 모터 재질의 이름에 들어 있는 글자. 나머지 재질은 모두 플라스틱이다.
MOTOR_MATERIAL_KEYWORD = "sts3215"
VISUAL_GEOM_GROUP = 2
NO_GEOM = -1

# 점이 이보다 많으면 일정한 간격으로 골라서 줄인다.
MAX_OUTLINE_POINT_COUNT = 250
# 이미지의 가장자리에서 이만큼(픽셀) 안쪽에 있는 윤곽만 쓴다. 이미지 밖으로 잘린 곳은 윤곽이 아니다.
IMAGE_MARGIN_PX = 4
# 윤곽의 바깥쪽 방향을 정할 때, 주변의 이만큼(픽셀)을 평균해서 본다.
SMOOTHING_RADIUS_PX = 3
MIN_NORMAL_LENGTH = 1e-3
# 윤곽의 점 주변에서 책상이 차지하는 비율. 곧은 윤곽에서는 절반에 가깝고, 나사 구멍에서는 20%가 안 된다.
MIN_SURROUNDING_DESK_RATIO = 0.3


@dataclass(frozen=True)
class ArmOutline:
    """윤곽의 점들. 부품에서의 위치(부품 좌표계, m)도 기록해서, 팔이나 카메라가 움직이면 픽셀을 다시 계산할 수
    있다."""

    positions_on_bodies: numpy.ndarray
    body_ids: numpy.ndarray
    pixels: numpy.ndarray
    normals: numpy.ndarray


class ArmSilhouette:
    """시뮬레이션의 팔. 관절 각도와 카메라를 주면 윤곽을 반환한다."""

    def __init__(self) -> None:
        specification = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
        specification.worldbody.add_camera(name=CAMERA_NAME)
        self.model = specification.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT_PX, width=IMAGE_WIDTH_PX)
        self.exclude_body_outlines(())
        self.is_plastic = numpy.zeros(self.model.ngeom, dtype=bool)
        for geom_id in range(self.model.ngeom):
            geom = self.model.geom(geom_id)
            if geom.group[0] == VISUAL_GEOM_GROUP:
                material_name = self.model.material(geom.matid[0]).name
                self.is_plastic[geom_id] = MOTOR_MATERIAL_KEYWORD not in material_name
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[VISUAL_GEOM_GROUP] = 1

    def exclude_body_outlines(self, body_names: Sequence[str]) -> None:
        """주어진 부품들과 손목 카메라를 고정하는 부품의 윤곽은 쓰지 않는다. 뒤에 있는 것을 가리도록 그리기는 한다."""
        all_body_names = (CAMERA_MOUNT_BODY_NAME, *body_names)
        self.excluded_body_ids = [self.model.body(name).id for name in all_body_names]

    def close(self) -> None:
        self.renderer.close()

    def set_joint_positions(self, joint_positions: numpy.ndarray) -> None:
        self.data.qpos[: len(NAMES_OF_THE_ARM_JOINTS)] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def render_geom_ids(self, camera: OverheadCamera, joint_positions: numpy.ndarray) -> numpy.ndarray:
        """픽셀마다 보이는 부품(geom)의 번호. 아무것도 없으면 NO_GEOM이다."""
        camera.apply_to_model(self.model, CAMERA_NAME)
        self.set_joint_positions(joint_positions)
        self.renderer.update_scene(self.data, CAMERA_NAME, self.option)
        self.renderer.enable_segmentation_rendering()
        segmentation = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        is_geom = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        return numpy.where(is_geom, segmentation[..., 0], NO_GEOM)

    def find_plastic(self, parts: numpy.ndarray) -> numpy.ndarray:
        """픽셀마다 플라스틱이 보이는지."""
        return (parts != NO_GEOM) & self.is_plastic[parts]

    def render_depth(self) -> numpy.ndarray:
        """마지막으로 그린 장면의 픽셀마다의 깊이(m). 카메라가 보는 방향으로 측정한 거리다."""
        self.renderer.enable_depth_rendering()
        depths = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depths

    def compute_outline(self, camera: OverheadCamera, joint_positions: numpy.ndarray) -> ArmOutline:
        parts = self.render_geom_ids(camera, joint_positions)
        depths = self.render_depth()
        rows, columns, normals = find_edges(self.find_plastic(parts), parts == NO_GEOM)
        is_used = ~numpy.isin(self.model.geom_bodyid[parts[rows, columns]], self.excluded_body_ids)
        rows, columns, normals = rows[is_used], columns[is_used], normals[is_used]
        step = max(1, len(rows) // MAX_OUTLINE_POINT_COUNT)
        rows, columns, normals = rows[::step], columns[::step], normals[::step]
        pixels = numpy.column_stack([columns, rows]).astype(numpy.float64)
        bodies = self.model.geom_bodyid[parts[rows, columns]]
        offsets_from_bodies = camera.compute_points_at_depth(pixels, depths[rows, columns]) - self.data.xpos[bodies]
        body_axes = self.data.xmat[bodies].reshape(-1, 3, 3)
        positions_on_bodies = numpy.einsum("nji,nj->ni", body_axes, offsets_from_bodies)
        return ArmOutline(positions_on_bodies, bodies, pixels, normals)

    def project_outline(
        self, outline: ArmOutline, camera: OverheadCamera, joint_positions: numpy.ndarray
    ) -> numpy.ndarray:
        """주어진 각도의 팔을 주어진 카메라로 봤을 때, 같은 윤곽의 점들이 찍히는 픽셀. 화면을 그리지 않아서 빠르다."""
        self.data.qpos[: len(NAMES_OF_THE_ARM_JOINTS)] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        body_axes = self.data.xmat[outline.body_ids].reshape(-1, 3, 3)
        points = numpy.einsum("nij,nj->ni", body_axes, outline.positions_on_bodies) + self.data.xpos[outline.body_ids]
        return camera.project_points(points)


def find_edges(is_object: numpy.ndarray, is_desk: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """책상과 맞닿은 물체 픽셀의 행과 열, 그리고 책상 쪽을 향하는 길이 1의 방향(가로, 세로)."""
    touches_desk = (
        numpy.roll(is_desk, 1, axis=0)
        | numpy.roll(is_desk, -1, axis=0)
        | numpy.roll(is_desk, 1, axis=1)
        | numpy.roll(is_desk, -1, axis=1)
    )
    desk_ratio = smooth_image(is_desk.astype(numpy.float64))
    is_edge = is_object & touches_desk & (desk_ratio > MIN_SURROUNDING_DESK_RATIO)
    is_edge[:IMAGE_MARGIN_PX] = False
    is_edge[-IMAGE_MARGIN_PX:] = False
    is_edge[:, :IMAGE_MARGIN_PX] = False
    is_edge[:, -IMAGE_MARGIN_PX:] = False
    gradient_y, gradient_x = numpy.gradient(smooth_image(desk_ratio))
    rows, columns = numpy.nonzero(is_edge)
    normals = numpy.column_stack([gradient_x[rows, columns], gradient_y[rows, columns]])
    lengths = numpy.linalg.norm(normals, axis=1)
    has_clear_normal = lengths > MIN_NORMAL_LENGTH
    return (
        rows[has_clear_normal],
        columns[has_clear_normal],
        normals[has_clear_normal] / lengths[has_clear_normal, None],
    )


def smooth_image(values: numpy.ndarray) -> numpy.ndarray:
    """픽셀마다, 주변 정사각형 안의 평균."""
    window_width = 2 * SMOOTHING_RADIUS_PX + 1
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (SMOOTHING_RADIUS_PX + 1, SMOOTHING_RADIUS_PX)
        sums = numpy.cumsum(numpy.pad(values, padding, mode="edge"), axis=axis)
        last_sums = numpy.take(sums, range(window_width, sums.shape[axis]), axis=axis)
        first_sums = numpy.take(sums, range(sums.shape[axis] - window_width), axis=axis)
        values = (last_sums - first_sums) / window_width
    return values
