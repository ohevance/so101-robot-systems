"""책상에 놓인 네모난 물건(블록, 상자)을 카메라로 본 윤곽. 크기를 아는 물건이라, 윤곽에서 자리와 방향을 셈할 수 있다."""

from dataclasses import dataclass

import numpy
from camera_over_the_desk import CameraOverTheDesk
from so101_table_scene import (
    INNER_HEIGHT_OF_THE_BOX,
    INNER_LENGTH_OF_THE_BOX_ALONG_X,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y,
    SIDE_OF_THE_BLOCK,
    THICKNESS_OF_THE_BOX_FLOOR,
    THICKNESS_OF_THE_BOX_WALL,
)

POINTS_ALONG_AN_EDGE = 24


@dataclass(frozen=True)
class SizeOfABrick:
    """바깥쪽의 크기(m)."""

    length_ahead: float
    length_to_the_side: float
    height: float


BLOCK = SizeOfABrick(SIDE_OF_THE_BLOCK, SIDE_OF_THE_BLOCK, SIDE_OF_THE_BLOCK)
BOX = SizeOfABrick(
    INNER_LENGTH_OF_THE_BOX_ALONG_X + 2 * THICKNESS_OF_THE_BOX_WALL,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y + 2 * THICKNESS_OF_THE_BOX_WALL,
    INNER_HEIGHT_OF_THE_BOX + THICKNESS_OF_THE_BOX_FLOOR,
)


@dataclass(frozen=True)
class PlaceOnTheDesk:
    """책상에 놓인 물건의 가운데(팔의 앞과 왼쪽으로, m)와 방향(위에서 볼 때 왼쪽으로 돈 각도, rad)."""

    forward: float
    left: float
    turn: float

    def as_numbers(self) -> numpy.ndarray:
        return numpy.array([self.forward, self.left, self.turn])


@dataclass(frozen=True)
class OutlineOfABrick:
    """윤곽의 점들. 점마다, 어느 꼭짓점에서 어느 꼭짓점으로 얼마나 간 곳인지를 적어 두어 다시 셈할 수 있다."""

    first_corners: numpy.ndarray
    second_corners: numpy.ndarray
    shares: numpy.ndarray
    pixels: numpy.ndarray
    normals: numpy.ndarray


def corners_of(size: SizeOfABrick, place: PlaceOnTheDesk) -> numpy.ndarray:
    """꼭짓점 여덟의 자리(팔의 좌표, m). 책상의 높이는 팔의 받침의 바닥과 같다."""
    corners = []
    for height in (0.0, size.height):
        for ahead, to_the_side in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            corners.append((ahead * size.length_ahead, to_the_side * size.length_to_the_side, height))
    corners = numpy.array(corners)
    cosine, sine = numpy.cos(place.turn), numpy.sin(place.turn)
    turned = corners.copy()
    turned[:, 0] = place.forward + cosine * corners[:, 0] - sine * corners[:, 1]
    turned[:, 1] = place.left + sine * corners[:, 0] + cosine * corners[:, 1]
    return turned


def numbers_of_the_hull(pixels: numpy.ndarray) -> list[int]:
    """점들을 둘러싸는 볼록한 도형의 꼭짓점의 번호를 둘레를 따라 돌며 적는다(Andrew의 방법)."""
    from_left_to_right = numpy.lexsort((pixels[:, 1], pixels[:, 0])).tolist()
    hull = []
    for numbers in (from_left_to_right, from_left_to_right[::-1]):
        half: list[int] = []
        for number in numbers:
            while len(half) > 1 and is_not_a_turn(pixels[half[-2]], pixels[half[-1]], pixels[number]):
                half.pop()
            half.append(number)
        hull.extend(half[:-1])
    return hull


def is_not_a_turn(first: numpy.ndarray, second: numpy.ndarray, third: numpy.ndarray) -> bool:
    """첫 점에서 둘째 점을 지나 셋째 점으로 갈 때, 도형의 안쪽으로 꺾이지 않는가. 그러면 둘째 점은 둘레가 아니다."""
    along, further = second - first, third - second
    return bool(along[0] * further[1] - along[1] * further[0] <= 0.0)


def outline_of(size: SizeOfABrick, place: PlaceOnTheDesk, camera: CameraOverTheDesk) -> OutlineOfABrick:
    corners = camera.pixels_of(corners_of(size, place))
    hull = numbers_of_the_hull(corners)
    shares_of_an_edge = (numpy.arange(POINTS_ALONG_AN_EDGE) + 0.5) / POINTS_ALONG_AN_EDGE
    first_corners = numpy.repeat(hull, POINTS_ALONG_AN_EDGE)
    second_corners = numpy.repeat(hull[1:] + hull[:1], POINTS_ALONG_AN_EDGE)
    shares = numpy.tile(shares_of_an_edge, len(hull))
    along = corners[second_corners] - corners[first_corners]
    along = along / numpy.linalg.norm(along, axis=1, keepdims=True)
    normals = numpy.column_stack([along[:, 1], -along[:, 0]])
    pixels = pixels_between(corners, first_corners, second_corners, shares)
    is_inward = ((pixels - corners[hull].mean(axis=0)) * normals).sum(axis=1) < 0.0
    normals = numpy.where(is_inward[:, None], -normals, normals)
    return OutlineOfABrick(first_corners, second_corners, shares, pixels, normals)


def pixels_between(
    corners: numpy.ndarray, first_corners: numpy.ndarray, second_corners: numpy.ndarray, shares: numpy.ndarray
) -> numpy.ndarray:
    return corners[first_corners] * (1.0 - shares[:, None]) + corners[second_corners] * shares[:, None]


def pixels_of_the_outline(
    outline: OutlineOfABrick, size: SizeOfABrick, place: PlaceOnTheDesk, camera: CameraOverTheDesk
) -> numpy.ndarray:
    """같은 윤곽의 점들이, 물건이나 카메라가 움직인 뒤에 찍히는 픽셀."""
    corners = camera.pixels_of(corners_of(size, place))
    return pixels_between(corners, outline.first_corners, outline.second_corners, outline.shares)
