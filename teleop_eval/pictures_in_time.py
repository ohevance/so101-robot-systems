"""저마다의 때에 찍히는 두 카메라의 그림을 짝짓는다. ROS를 모른다.

USB 카메라 두 대는 함께 찍지 않는다. 저마다 1초에 30번 찍으므로 두 그림은 반 장면(17ms)까지 어긋나고, 도착하는 데 걸리는
시간도 다르다. 짝이 올 때까지 기다리면 그만큼 늦으므로, 기다리지 않고 이미 와 있는 것 가운데 가장 가까운 것을 쓴다.
"""

from collections import deque
from typing import Generic, TypeVar

PictureOfAKind = TypeVar("PictureOfAKind")


class RecentPictures(Generic[PictureOfAKind]):
    """한 카메라의 최근 그림들과 찍힌 시각(ns)."""

    def __init__(self, most_kept: int, largest_difference_ns: int) -> None:
        self._largest_difference_ns = largest_difference_ns
        self._pictures: deque[tuple[int, PictureOfAKind]] = deque(maxlen=most_kept)

    def keep(self, time_ns: int, picture: PictureOfAKind) -> None:
        self._pictures.append((time_ns, picture))

    def nearest_to(self, time_ns: int) -> PictureOfAKind | None:
        """그 시각에 가장 가까운 것. 너무 먼 것밖에 없으면 None이다."""
        nearest = None
        smallest_difference_ns = self._largest_difference_ns
        for time_of_the_picture_ns, picture in self._pictures:
            difference_ns = abs(time_of_the_picture_ns - time_ns)
            if difference_ns <= smallest_difference_ns:
                nearest = picture
                smallest_difference_ns = difference_ns
        return nearest
