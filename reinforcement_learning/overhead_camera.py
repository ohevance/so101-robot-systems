"""책상을 내려다보는 카메라. 팔 좌표계의 점(m)이 이미지의 어느 픽셀에 찍히는지 계산한다.

렌즈의 왜곡은 없다고 가정한다(핀홀 카메라). 초점 거리와 카메라의 위치와 방향, 모두 7개의 값으로 카메라가 정해진다.

카메라 좌표계는 이미지와 같다: x는 이미지의 오른쪽, y는 이미지의 아래쪽, z는 카메라가 보는 방향이다.
팔 좌표계는 로봇 모델의 것이다: 원점은 팔의 밑동, x는 팔의 앞쪽, y는 팔의 왼쪽, z는 위쪽이다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy

IMAGE_WIDTH_PX = 640
IMAGE_HEIGHT_PX = 480
CAMERA_PARAMETER_COUNT = 7
ROTATION_AXIS_COUNT = 3
# 픽셀 (0, 0)의 중심은 이미지의 왼쪽 위 모서리에서 반 픽셀 안쪽에 있다.
HALF_PIXEL = 0.5


def convert_rotation_vector_to_matrix(rotation_vector: Sequence[float]) -> numpy.ndarray:
    """회전 벡터(회전축의 방향 x 회전한 각도 rad)를 3x3 행렬로 바꾼다."""
    vector = numpy.asarray(rotation_vector, dtype=numpy.float64)
    angle = float(numpy.linalg.norm(vector))
    if angle == 0.0:
        return numpy.eye(ROTATION_AXIS_COUNT)
    quaternion = numpy.zeros(4)
    mujoco.mju_axisAngle2Quat(quaternion, vector / angle, angle)
    matrix = numpy.zeros(ROTATION_AXIS_COUNT * ROTATION_AXIS_COUNT)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(ROTATION_AXIS_COUNT, ROTATION_AXIS_COUNT)


def convert_matrix_to_rotation_vector(matrix: numpy.ndarray) -> numpy.ndarray:
    """3x3 회전 행렬을 회전 벡터로 바꾼다."""
    quaternion = numpy.zeros(4)
    mujoco.mju_mat2Quat(quaternion, matrix.flatten())
    rotation_vector = numpy.zeros(ROTATION_AXIS_COUNT)
    mujoco.mju_quat2Vel(rotation_vector, quaternion, 1.0)
    return rotation_vector


@dataclass(frozen=True)
class OverheadCamera:
    """초점 거리(픽셀)와, 팔 좌표계를 카메라 좌표계로 바꾸는 회전 벡터(rad)와 이동(m)."""

    focal_length_px: float
    rotation_vector: tuple[float, float, float]
    translation: tuple[float, float, float]
    width: int = IMAGE_WIDTH_PX
    height: int = IMAGE_HEIGHT_PX

    def to_vector(self) -> numpy.ndarray:
        return numpy.array([self.focal_length_px, *self.rotation_vector, *self.translation])

    def from_vector(self, parameters: numpy.ndarray) -> "OverheadCamera":
        """값 7개를 바꾼 카메라. 이미지의 크기는 그대로다."""
        rotation_vector = tuple(float(number) for number in parameters[1:4])
        translation = tuple(float(number) for number in parameters[4:7])
        return OverheadCamera(float(parameters[0]), rotation_vector, translation, self.width, self.height)

    def compute_image_center(self) -> numpy.ndarray:
        return numpy.array([self.width / 2, self.height / 2]) - HALF_PIXEL

    def compute_position(self) -> numpy.ndarray:
        """팔 좌표계에서 본 카메라의 위치(m)."""
        return -convert_rotation_vector_to_matrix(self.rotation_vector).T @ numpy.asarray(self.translation)

    def compute_viewing_direction(self) -> numpy.ndarray:
        """팔 좌표계에서 본 카메라의 방향(길이 1)."""
        return convert_rotation_vector_to_matrix(self.rotation_vector)[2]

    def project_points(self, points: numpy.ndarray) -> numpy.ndarray:
        """점들(점 개수, 3)이 찍히는 픽셀(점 개수, 2). 첫째 값이 가로, 둘째 값이 세로다."""
        points_in_camera_frame = points @ convert_rotation_vector_to_matrix(self.rotation_vector).T + numpy.asarray(
            self.translation
        )
        return (
            self.compute_image_center()
            + self.focal_length_px * points_in_camera_frame[:, :2] / points_in_camera_frame[:, 2:]
        )

    def compute_points_at_depth(self, pixels: numpy.ndarray, depths: numpy.ndarray) -> numpy.ndarray:
        """픽셀에 찍힌 점들의 위치(팔 좌표계). 점들은 카메라 앞쪽으로 주어진 깊이(m)에 있다."""
        rays_in_camera_frame = (pixels - self.compute_image_center()) / self.focal_length_px
        points_in_camera_frame = numpy.column_stack([rays_in_camera_frame, numpy.ones(len(pixels))]) * depths[:, None]
        return (points_in_camera_frame - numpy.asarray(self.translation)) @ convert_rotation_vector_to_matrix(
            self.rotation_vector
        )

    def compute_points_on_desk(self, pixels: numpy.ndarray, height: float) -> numpy.ndarray:
        """픽셀을 지나는 광선이, 책상에서 주어진 높이(m)에 있는 평면과 만나는 위치."""
        points_at_one_meter = self.compute_points_at_depth(pixels, numpy.ones(len(pixels)))
        position = self.compute_position()
        rays = points_at_one_meter - position
        distances_along_rays = (height - position[2]) / rays[:, 2]
        return position + rays * distances_along_rays[:, None]

    def apply_to_model(self, model: mujoco.MjModel, camera_name: str) -> None:
        """MuJoCo 모델의 카메라를 이 카메라와 같은 위치, 방향, 초점 거리로 바꾼다."""
        camera_id = model.camera(camera_name).id
        right_axis, down_axis, forward_axis = convert_rotation_vector_to_matrix(self.rotation_vector)
        # MuJoCo의 카메라는 y가 위쪽이고, 보는 방향이 -z다.
        axes = numpy.column_stack([right_axis, -down_axis, -forward_axis])
        quaternion = numpy.zeros(4)
        mujoco.mju_mat2Quat(quaternion, axes.flatten())
        model.cam_pos[camera_id] = self.compute_position()
        model.cam_quat[camera_id] = quaternion
        model.cam_fovy[camera_id] = numpy.rad2deg(self.compute_vertical_field_of_view())

    def compute_vertical_field_of_view(self) -> float:
        """세로 시야각(rad)."""
        return 2.0 * float(numpy.arctan(self.height / 2 / self.focal_length_px))


def make_camera_looking_at(
    position: Sequence[float], look_at_position: Sequence[float], focal_length_px: float
) -> OverheadCamera:
    """주어진 위치에서 주어진 곳을 바라보는 카메라. 이미지의 위쪽이 팔의 앞쪽이다."""
    forward_axis = numpy.asarray(look_at_position, dtype=numpy.float64) - numpy.asarray(position, dtype=numpy.float64)
    forward_axis = forward_axis / numpy.linalg.norm(forward_axis)
    right_axis = numpy.cross(forward_axis, (1.0, 0.0, 0.0))
    right_axis = right_axis / numpy.linalg.norm(right_axis)
    matrix = numpy.stack([right_axis, numpy.cross(forward_axis, right_axis), forward_axis])
    translation = -matrix @ numpy.asarray(position, dtype=numpy.float64)
    return OverheadCamera(
        focal_length_px, tuple(convert_matrix_to_rotation_vector(matrix).tolist()), tuple(translation.tolist())
    )
