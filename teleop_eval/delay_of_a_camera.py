"""카메라의 시각이 팔의 시각보다 얼마나 늦은지를 기록에서 찾는다. ROS를 모른다.

USB 카메라의 드라이버는 그림이 찍힌 때가 아니라 PC에 도착한 때를 시각으로 적는다. 찍힌 때부터 도착할 때까지의 시간은
어디에도 적혀 있지 않다. 그 시간을 모르면, 그림과 짝지은 관절의 각도는 그림이 찍힌 뒤의 것이 된다.

팔이 움직이면 그림도 바뀐다. 이웃한 두 그림이 얼마나 다른지와, 그동안 관절이 얼마나 움직였는지를 견주면서 관절 쪽의
시각을 조금씩 밀어 본다. 가장 잘 맞는 만큼이 카메라의 지연이다.

  그림이 바뀐 양   __/\\___/\\/\\____      ┐
  관절이 움직인 양 ____/\\___/\\/\\__      ┘ 이만큼 밀면 겹친다 = 지연
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from numpy.typing import NDArray

NANOSECONDS_IN_A_MILLISECOND = 1_000_000
# 찾아보는 범위와 간격(ms). 음수는 카메라의 시각이 도리어 이른 것이다.
EARLIEST_DELAY_MS = -50
LATEST_DELAY_MS = 200
MILLISECONDS_BETWEEN_TWO_TRIES = 1
# 두 그림의 간격이 이보다 길면(그림이 빠졌으면) 쓰지 않는다.
LONGEST_INTERVAL_MS = 50.0
# 움직임이 이보다 적은 기록에서는 답을 믿을 수 없다: 그림 두 장짜리 간격의 수.
LEAST_INTERVALS = 100
# 꼭대기를 포물선으로 맞출 때 보는 넓이. 두 장면의 간격(33ms)의 반쯤을 양쪽으로 본다. 좁으면 잡음에 흔들린다.
POINTS_ON_EACH_SIDE_OF_THE_BEST = 16


@dataclass(frozen=True)
class DelayOfACamera:
    """찾은 지연과, 그때 관절의 움직임으로 설명되는 그림의 변화의 몫(결정 계수, 1이면 모두 설명된다)."""

    delay_ms: float
    share_explained: float
    intervals: int


class PicturesThatChange:
    """그림을 하나씩 받아, 앞의 그림과 얼마나 다른지만 남긴다. 그림은 갖고 있지 않는다."""

    def __init__(self) -> None:
        self._last_picture: NDArray[numpy.float32] | None = None
        self.times_ns: list[int] = []
        # i번째 값은 i번째 그림과 그다음 그림의 차이다. 화소 하나의 밝기(0~255)가 평균 얼마나 바뀌었는가.
        self.changes: list[float] = []

    def add(self, time_ns: int, picture: NDArray[numpy.uint8]) -> None:
        brightness = picture.astype(numpy.float32).mean(axis=2)
        if self._last_picture is not None:
            self.changes.append(float(numpy.mean(numpy.abs(brightness - self._last_picture))))
        self.times_ns.append(time_ns)
        self._last_picture = brightness


def delay_between(
    pictures: PicturesThatChange, times_of_the_joints_ns: Sequence[int], angles: NDArray[numpy.float64]
) -> DelayOfACamera:
    """angles는 줄마다 한 때의 관절 각도(rad)다. 줄의 시각은 times_of_the_joints_ns에 있다."""
    times_ms = numpy.asarray(pictures.times_ns, dtype=numpy.float64) / NANOSECONDS_IN_A_MILLISECOND
    is_whole = numpy.diff(times_ms) <= LONGEST_INTERVAL_MS
    if int(numpy.sum(is_whole)) < LEAST_INTERVALS:
        raise ValueError(f"이어진 그림이 모자랍니다: {int(numpy.sum(is_whole))}쌍, 적어도 {LEAST_INTERVALS}쌍")
    starts_ms = times_ms[:-1][is_whole]
    ends_ms = times_ms[1:][is_whole]
    changes = numpy.asarray(pictures.changes)[is_whole]
    travel = TravelOfTheJoints(times_of_the_joints_ns, angles)
    delays_ms = numpy.arange(EARLIEST_DELAY_MS, LATEST_DELAY_MS + 1, MILLISECONDS_BETWEEN_TWO_TRIES)
    shares = numpy.array(
        [share_explained_by(travel.between(starts_ms - delay, ends_ms - delay), changes) for delay in delays_ms]
    )
    best = int(numpy.argmax(shares))
    return DelayOfACamera(top_of_the_hill(delays_ms, shares, best), float(shares[best]), len(changes))


class TravelOfTheJoints:
    """관절마다 처음부터 지나온 길이. 두 때의 차이가 그사이에 움직인 양이다(갔다 돌아온 것도 센다)."""

    def __init__(self, times_ns: Sequence[int], angles: NDArray[numpy.float64]) -> None:
        self._times_ms = numpy.asarray(times_ns, dtype=numpy.float64) / NANOSECONDS_IN_A_MILLISECOND
        steps = numpy.abs(numpy.diff(angles, axis=0))
        self._length = numpy.vstack([numpy.zeros(angles.shape[1]), numpy.cumsum(steps, axis=0)])

    def between(self, starts_ms: NDArray[numpy.float64], ends_ms: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        columns = []
        for length_of_a_joint in self._length.T:
            at_the_end = numpy.interp(ends_ms, self._times_ms, length_of_a_joint)
            at_the_start = numpy.interp(starts_ms, self._times_ms, length_of_a_joint)
            columns.append(at_the_end - at_the_start)
        return numpy.stack(columns, axis=1)


def share_explained_by(travel: NDArray[numpy.float64], changes: NDArray[numpy.float64]) -> float:
    """그림의 변화를 관절마다의 움직임의 합으로 맞췄을 때 설명되는 몫. 관절마다의 무게는 가장 잘 맞게 고른다.

    팔이 빨라지면 그림의 변화는 덜 늘어난다(앞뒤 그림의 팔이 더는 겹치지 않는다). 그 휨을 제곱한 항으로 맞춘다.
    """
    columns = numpy.column_stack([travel, travel**2, numpy.ones(len(travel))])
    weights, *_ = numpy.linalg.lstsq(columns, changes, rcond=None)
    left_over = numpy.sum((changes - columns @ weights) ** 2)
    whole = numpy.sum((changes - numpy.mean(changes)) ** 2)
    if whole == 0.0:
        raise ValueError("그림이 하나도 바뀌지 않았습니다")
    return float(1.0 - left_over / whole)


def top_of_the_hill(delays_ms: NDArray[numpy.int64], shares: NDArray[numpy.float64], best: int) -> float:
    """1ms 간격으로 찾은 꼭대기를, 둘레의 점들에 맞춘 포물선의 꼭대기로 고친다. 찾는 범위의 끝에 있으면 그대로 둔다."""
    if best in (0, len(shares) - 1):
        return float(delays_ms[best])
    first = max(0, best - POINTS_ON_EACH_SIDE_OF_THE_BEST)
    offsets = delays_ms[first : best + POINTS_ON_EACH_SIDE_OF_THE_BEST + 1] - delays_ms[best]
    bend, slope, _ = numpy.polyfit(offsets, shares[first : first + len(offsets)], 2)
    return float(delays_ms[best] - slope / (2.0 * bend))
