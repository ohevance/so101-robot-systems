"""카메라의 지연을 찾는 부분의 테스트. 관절이 돌면 무늬가 옆으로 흐르는 가짜 카메라를 쓴다.

그림의 왼쪽 반은 첫째 관절을, 오른쪽 반은 둘째 관절을 따라 흐른다. 실제 그림에서도 관절마다 움직이는 곳이 다르다.
"""

import numpy
import pytest
from delay_of_a_camera import (
    LATEST_DELAY_MS,
    PicturesThatChange,
    TravelOfTheJoints,
    delay_between,
    share_explained_by,
)

MILLISECOND = 1_000_000
SECONDS_OF_THE_RECORDING = 12
WIDTH = 64


def angles_at(times_ms: numpy.ndarray) -> numpy.ndarray:
    """두 관절이 저마다 다른 빠르기로 왔다 갔다 한다. 두 움직임이 겹쳐 되풀이되지 않는다."""
    seconds = times_ms / 1000.0
    first = 0.4 * numpy.sin(2.1 * seconds) + 0.2 * numpy.sin(5.3 * seconds)
    second = 0.3 * numpy.sin(3.7 * seconds + 1.0)
    return numpy.stack([first, second], axis=1)


def picture_of(angles: numpy.ndarray) -> numpy.ndarray:
    across = numpy.linspace(0.0, 4.0 * numpy.pi, WIDTH)
    shift = numpy.where(numpy.arange(WIDTH) < WIDTH // 2, angles[0], angles[1])
    brightness = 127.0 + 100.0 * numpy.sin(across + 4.0 * shift)
    return numpy.repeat(brightness[numpy.newaxis, :, numpy.newaxis], 3, axis=2).astype(numpy.uint8)


def recording_with(delay_ms: float) -> tuple[PicturesThatChange, list[int], numpy.ndarray]:
    """그림은 1초에 30장이고, 시각은 찍힌 때보다 delay_ms만큼 늦게 적혔다. 관절은 1초에 100번 잰다."""
    pictures = PicturesThatChange()
    for taken_ms in numpy.arange(0.0, SECONDS_OF_THE_RECORDING * 1000.0, 1000.0 / 30.0):
        angles = angles_at(numpy.array([taken_ms]))[0]
        pictures.add(round((taken_ms + delay_ms) * MILLISECOND), picture_of(angles))
    times_ms = numpy.arange(-300.0, SECONDS_OF_THE_RECORDING * 1000.0 + 300.0, 10.0)
    return pictures, [round(time_ms * MILLISECOND) for time_ms in times_ms], angles_at(times_ms)


@pytest.mark.parametrize("delay_ms", [-20.0, 0.0, 7.0, 45.0, 120.0])
def test_the_delay_that_was_put_in_is_found(delay_ms: float) -> None:
    found = delay_between(*recording_with(delay_ms))
    assert found.delay_ms == pytest.approx(delay_ms, abs=1.0)
    assert found.share_explained > 0.9


def test_a_delay_beyond_the_range_is_told_at_its_end() -> None:
    assert delay_between(*recording_with(LATEST_DELAY_MS + 30.0)).delay_ms <= LATEST_DELAY_MS


def test_an_interval_with_a_lost_picture_is_not_used() -> None:
    pictures, times_ns, angles = recording_with(30.0)
    whole = delay_between(pictures, times_ns, angles).intervals
    # 100번째 뒤의 그림들이 0.1초 늦게 왔다. 그 간격 하나만 길다.
    pictures.times_ns[100:] = [time_ns + 100 * MILLISECOND for time_ns in pictures.times_ns[100:]]
    assert delay_between(pictures, times_ns, angles).intervals == whole - 1


def test_a_short_recording_is_refused() -> None:
    pictures = PicturesThatChange()
    for number in range(50):
        pictures.add(number * 33 * MILLISECOND, picture_of(numpy.array([0.01 * number, 0.0])))
    with pytest.raises(ValueError, match="모자랍니다"):
        delay_between(pictures, [0, 2_000 * MILLISECOND], numpy.zeros((2, 2)))


def test_pictures_that_do_not_change_are_refused() -> None:
    with pytest.raises(ValueError, match="바뀌지"):
        share_explained_by(numpy.ones((200, 2)), numpy.zeros(200))


def test_a_motion_that_goes_and_comes_back_is_counted() -> None:
    """두 그림 사이에 갔다가 돌아온 것도 움직인 것이다. 끝과 끝의 차이만 보면 0이 된다."""
    travel = TravelOfTheJoints([0, 10 * MILLISECOND, 20 * MILLISECOND], numpy.array([[0.0], [0.3], [0.0]]))
    assert travel.between(numpy.array([0.0]), numpy.array([20.0]))[0, 0] == pytest.approx(0.6)
