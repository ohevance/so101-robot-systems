"""책상을 내려다보는 카메라 하나. 팔의 좌표(m)에서 본 점이 사진의 어느 픽셀에 찍히는지 셈한다.

렌즈의 휘어짐은 두지 않는다(핀홀 카메라). 초점 거리와 카메라의 자리와 방향, 일곱 숫자로 카메라가 정해진다.

카메라의 좌표는 사진과 같다: x는 사진의 오른쪽, y는 사진의 아래쪽, z는 카메라가 보는 쪽이다.
팔의 좌표는 로봇 파일의 것이다: 원점은 팔의 받침, x는 팔의 앞, y는 팔의 왼쪽, z는 위다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy

WIDTH_OF_A_PICTURE = 640
HEIGHT_OF_A_PICTURE = 480
NUMBERS_OF_A_CAMERA = 7
NUMBERS_OF_A_TURN = 3
# 픽셀 (0, 0)의 가운데는 사진의 왼쪽 위 모서리에서 반 픽셀 안쪽이다.
HALF_A_PIXEL = 0.5


def matrix_of_the_turn(turn: Sequence[float]) -> numpy.ndarray:
    """회전 벡터(축의 방향 x 돈 각도 rad)를 3x3 행렬로 바꾼다."""
    vector = numpy.asarray(turn, dtype=numpy.float64)
    angle = float(numpy.linalg.norm(vector))
    if angle == 0.0:
        return numpy.eye(NUMBERS_OF_A_TURN)
    quaternion = numpy.zeros(4)
    mujoco.mju_axisAngle2Quat(quaternion, vector / angle, angle)
    matrix = numpy.zeros(NUMBERS_OF_A_TURN * NUMBERS_OF_A_TURN)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(NUMBERS_OF_A_TURN, NUMBERS_OF_A_TURN)


def turn_of_the_matrix(matrix: numpy.ndarray) -> numpy.ndarray:
    """3x3 회전 행렬을 회전 벡터로 바꾼다."""
    quaternion = numpy.zeros(4)
    mujoco.mju_mat2Quat(quaternion, matrix.flatten())
    turn = numpy.zeros(NUMBERS_OF_A_TURN)
    mujoco.mju_quat2Vel(turn, quaternion, 1.0)
    return turn


@dataclass(frozen=True)
class CameraOverTheDesk:
    """초점 거리(픽셀)와, 팔의 좌표를 카메라의 좌표로 옮기는 회전 벡터(rad)와 옮김(m)."""

    focal_length: float
    turn: tuple[float, float, float]
    shift: tuple[float, float, float]
    width: int = WIDTH_OF_A_PICTURE
    height: int = HEIGHT_OF_A_PICTURE

    def as_numbers(self) -> numpy.ndarray:
        return numpy.array([self.focal_length, *self.turn, *self.shift])

    def with_numbers(self, numbers: numpy.ndarray) -> "CameraOverTheDesk":
        """일곱 숫자를 바꾼 카메라. 사진의 크기는 그대로다."""
        turn = tuple(float(number) for number in numbers[1:4])
        shift = tuple(float(number) for number in numbers[4:7])
        return CameraOverTheDesk(float(numbers[0]), turn, shift, self.width, self.height)

    def center_of_the_picture(self) -> numpy.ndarray:
        return numpy.array([self.width / 2, self.height / 2]) - HALF_A_PIXEL

    def position(self) -> numpy.ndarray:
        """팔의 좌표에서 본 카메라의 자리(m)."""
        return -matrix_of_the_turn(self.turn).T @ numpy.asarray(self.shift)

    def direction(self) -> numpy.ndarray:
        """팔의 좌표에서, 카메라가 보는 쪽(길이 1)."""
        return matrix_of_the_turn(self.turn)[2]

    def pixels_of(self, points: numpy.ndarray) -> numpy.ndarray:
        """점들(점, 3)이 찍히는 픽셀(점, 2). 앞의 것이 가로, 뒤의 것이 세로다."""
        seen = points @ matrix_of_the_turn(self.turn).T + numpy.asarray(self.shift)
        return self.center_of_the_picture() + self.focal_length * seen[:, :2] / seen[:, 2:]

    def points_at(self, pixels: numpy.ndarray, depths: numpy.ndarray) -> numpy.ndarray:
        """그 픽셀에 찍힌, 카메라의 앞으로 그 깊이(m)에 있는 점들의 자리(팔의 좌표)."""
        across = (pixels - self.center_of_the_picture()) / self.focal_length
        seen = numpy.column_stack([across, numpy.ones(len(pixels))]) * depths[:, None]
        return (seen - numpy.asarray(self.shift)) @ matrix_of_the_turn(self.turn)

    def points_on_the_desk(self, pixels: numpy.ndarray, height: float) -> numpy.ndarray:
        """그 픽셀을 지나는 빛이 책상에서 그 높이(m)의 면과 만나는 자리."""
        one_meter_away = self.points_at(pixels, numpy.ones(len(pixels)))
        position = self.position()
        rays = one_meter_away - position
        lengths = (height - position[2]) / rays[:, 2]
        return position + rays * lengths[:, None]

    def put_into(self, model: mujoco.MjModel, name_of_the_camera: str) -> None:
        """MuJoCo의 그 이름의 카메라를 이 카메라와 같은 자리, 방향, 초점 거리로 바꾼다."""
        camera = model.camera(name_of_the_camera).id
        right, down, ahead = matrix_of_the_turn(self.turn)
        # MuJoCo의 카메라는 y가 위쪽이고, 보는 쪽이 -z다.
        axes = numpy.column_stack([right, -down, -ahead])
        quaternion = numpy.zeros(4)
        mujoco.mju_mat2Quat(quaternion, axes.flatten())
        model.cam_pos[camera] = self.position()
        model.cam_quat[camera] = quaternion
        model.cam_fovy[camera] = numpy.rad2deg(self.vertical_field_of_view())

    def vertical_field_of_view(self) -> float:
        """사진의 위에서 아래까지의 각도(rad)."""
        return 2.0 * float(numpy.arctan(self.height / 2 / self.focal_length))


def camera_that_looks_at(
    position: Sequence[float], place_looked_at: Sequence[float], focal_length: float
) -> CameraOverTheDesk:
    """그 자리에서 그곳을 보는 카메라. 사진의 위쪽이 팔의 앞이다."""
    ahead = numpy.asarray(place_looked_at, dtype=numpy.float64) - numpy.asarray(position, dtype=numpy.float64)
    ahead = ahead / numpy.linalg.norm(ahead)
    right = numpy.cross(ahead, (1.0, 0.0, 0.0))
    right = right / numpy.linalg.norm(right)
    matrix = numpy.stack([right, numpy.cross(ahead, right), ahead])
    shift = -matrix @ numpy.asarray(position, dtype=numpy.float64)
    return CameraOverTheDesk(focal_length, tuple(turn_of_the_matrix(matrix).tolist()), tuple(shift.tolist()))
