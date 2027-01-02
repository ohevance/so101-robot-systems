"""책상에 놓인 직육면체 물체(블록, 상자)를 카메라로 본 윤곽. 크기를 알고 있어서, 윤곽으로 위치와 방향을 계산할 수
있다."""

from dataclasses import dataclass

import numpy
from overhead_camera import OverheadCamera
from so101_table_scene import (
    INNER_HEIGHT_OF_THE_BOX,
    INNER_LENGTH_OF_THE_BOX_ALONG_X,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y,
    SIDE_OF_THE_BLOCK,
    THICKNESS_OF_THE_BOX_FLOOR,
    THICKNESS_OF_THE_BOX_WALL,
)

POINTS_PER_EDGE = 24


@dataclass(frozen=True)
class CuboidSize:
    """바깥쪽 크기(m)."""

    length_x_m: float
    length_y_m: float
    height_m: float


BLOCK = CuboidSize(SIDE_OF_THE_BLOCK, SIDE_OF_THE_BLOCK, SIDE_OF_THE_BLOCK)
BOX = CuboidSize(
    INNER_LENGTH_OF_THE_BOX_ALONG_X + 2 * THICKNESS_OF_THE_BOX_WALL,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y + 2 * THICKNESS_OF_THE_BOX_WALL,
    INNER_HEIGHT_OF_THE_BOX + THICKNESS_OF_THE_BOX_FLOOR,
)


@dataclass(frozen=True)
class ObjectPose:
    """책상에 놓인 물체의 중심(팔의 앞쪽과 왼쪽으로, m)과 방향(위에서 볼 때 반시계 방향으로 돈 각도, rad)."""

    forward_m: float
    left_m: float
    yaw_rad: float

    def to_vector(self) -> numpy.ndarray:
        return numpy.array([self.forward_m, self.left_m, self.yaw_rad])


@dataclass(frozen=True)
class CuboidOutline:
    """윤곽의 점들. 어느 꼭짓점에서 어느 꼭짓점으로 얼마나 간 곳인지를 점마다 기록해서, 나중에 다시 계산할 수 있다."""

    first_corners: numpy.ndarray
    second_corners: numpy.ndarray
    edge_ratios: numpy.ndarray
    pixels: numpy.ndarray
    normals: numpy.ndarray


def compute_corners(cuboid_size: CuboidSize, pose: ObjectPose) -> numpy.ndarray:
    """꼭짓점 8개의 위치(팔 좌표계, m). 책상의 높이는 팔이 놓인 바닥과 같다."""
    corners = []
    for height in (0.0, cuboid_size.height_m):
        for ahead, side_ratio in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            corners.append((ahead * cuboid_size.length_x_m, side_ratio * cuboid_size.length_y_m, height))
    corners = numpy.array(corners)
    cosine, sine = numpy.cos(pose.yaw_rad), numpy.sin(pose.yaw_rad)
    placed_corners = corners.copy()
    placed_corners[:, 0] = pose.forward_m + cosine * corners[:, 0] - sine * corners[:, 1]
    placed_corners[:, 1] = pose.left_m + sine * corners[:, 0] + cosine * corners[:, 1]
    return placed_corners


def find_hull_corners(pixels: numpy.ndarray) -> list[int]:
    """점들을 둘러싸는 볼록 다각형(convex hull)의 꼭짓점 번호를 둘레를 따라 구한다(Andrew의 알고리즘)."""
    order_by_x = numpy.lexsort((pixels[:, 1], pixels[:, 0])).tolist()
    hull = []
    for point_order in (order_by_x, order_by_x[::-1]):
        half_hull: list[int] = []
        for point_index in point_order:
            while len(half_hull) > 1 and is_not_hull_corner(
                pixels[half_hull[-2]], pixels[half_hull[-1]], pixels[point_index]
            ):
                half_hull.pop()
            half_hull.append(point_index)
        hull.extend(half_hull[:-1])
    return hull


def is_not_hull_corner(first_point: numpy.ndarray, second_point: numpy.ndarray, third_point: numpy.ndarray) -> bool:
    """첫째, 둘째, 셋째 점을 차례로 지날 때 다각형의 안쪽으로 꺾이지 않는지. 꺾이지 않으면 둘째 점은 꼭짓점이
    아니다."""
    first_edge, next_edge = second_point - first_point, third_point - second_point
    return bool(first_edge[0] * next_edge[1] - first_edge[1] * next_edge[0] <= 0.0)


def compute_cuboid_outline(cuboid_size: CuboidSize, pose: ObjectPose, camera: OverheadCamera) -> CuboidOutline:
    corners = camera.project_points(compute_corners(cuboid_size, pose))
    hull = find_hull_corners(corners)
    edge_ratios = (numpy.arange(POINTS_PER_EDGE) + 0.5) / POINTS_PER_EDGE
    first_corners = numpy.repeat(hull, POINTS_PER_EDGE)
    second_corners = numpy.repeat(hull[1:] + hull[:1], POINTS_PER_EDGE)
    edge_ratios = numpy.tile(edge_ratios, len(hull))
    edge_vectors = corners[second_corners] - corners[first_corners]
    edge_vectors = edge_vectors / numpy.linalg.norm(edge_vectors, axis=1, keepdims=True)
    normals = numpy.column_stack([edge_vectors[:, 1], -edge_vectors[:, 0]])
    pixels = interpolate_pixels(corners, first_corners, second_corners, edge_ratios)
    is_inward = ((pixels - corners[hull].mean(axis=0)) * normals).sum(axis=1) < 0.0
    normals = numpy.where(is_inward[:, None], -normals, normals)
    return CuboidOutline(first_corners, second_corners, edge_ratios, pixels, normals)


def interpolate_pixels(
    corners: numpy.ndarray, first_corners: numpy.ndarray, second_corners: numpy.ndarray, edge_ratios: numpy.ndarray
) -> numpy.ndarray:
    return corners[first_corners] * (1.0 - edge_ratios[:, None]) + corners[second_corners] * edge_ratios[:, None]


def project_cuboid_outline(
    outline: CuboidOutline, cuboid_size: CuboidSize, pose: ObjectPose, camera: OverheadCamera
) -> numpy.ndarray:
    """물체나 카메라가 움직인 뒤에, 같은 윤곽의 점들이 찍히는 픽셀."""
    corners = camera.project_points(compute_corners(cuboid_size, pose))
    return interpolate_pixels(corners, outline.first_corners, outline.second_corners, outline.edge_ratios)
