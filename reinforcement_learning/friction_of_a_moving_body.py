"""무게중심이 움직인 길에서, 바닥의 마찰이 얼마나 있어야 그렇게 움직일 수 있는지 셈한다.

몸의 무게중심을 옆으로 빠르게 하려면 바닥이 발을 그만큼 옆으로 밀어야 한다. 바닥이 옆으로 미는 힘은 '마찰 x 위로 받치는
힘'을 넘지 못한다. 그래서 드는 마찰은
    무게중심의 옆 가속도 / (중력 + 무게중심의 위 가속도)
이상이다. 사람이든 로봇이든 같다.
"""

import numpy

GRAVITY = 9.81
# 무게중심의 자리를 두 번 미분하면 프레임 사이의 작은 떨림이 커진다. 이만큼의 시간(초)으로 고르게 한 뒤에 미분한다.
SECONDS_TO_SMOOTH_OVER = 0.26
# 뛰어올라 바닥이 받치지 않는 때에는 마찰이 뜻이 없다. 받치는 힘이 몸무게의 이 비율보다 작은 프레임은 뺀다.
SMALLEST_SUPPORT = 0.2


def smoothed_over_time(values: numpy.ndarray, frames: int) -> numpy.ndarray:
    """앞뒤의 프레임을 종 모양의 무게로 섞는다."""
    weights = numpy.hanning(frames + 2)[1:-1]
    weights /= weights.sum()
    padded = numpy.pad(values, ((frames // 2, frames // 2), (0, 0)), mode="edge")
    return numpy.stack([numpy.convolve(column, weights, mode="valid") for column in padded.T], axis=1)


def friction_needed(centers: numpy.ndarray, seconds_of_a_frame: float) -> numpy.ndarray:
    """프레임마다, 무게중심이 그렇게 움직이는 데 드는 가장 작은 마찰.

    바닥이 거의 받치지 않는 프레임과, 앞뒤의 프레임이 모자라 고르게 할 수 없는 처음과 끝은 0으로 둔다.
    """
    frames = 2 * round(SECONDS_TO_SMOOTH_OVER / seconds_of_a_frame / 2) + 1
    smooth = smoothed_over_time(centers, frames)
    speeds = numpy.gradient(smooth, seconds_of_a_frame, axis=0)
    accelerations = numpy.gradient(speeds, seconds_of_a_frame, axis=0)
    support = GRAVITY + accelerations[:, 2]
    sideways = numpy.linalg.norm(accelerations[:, :2], axis=1)
    is_supported = support > SMALLEST_SUPPORT * GRAVITY
    needed = numpy.where(is_supported, sideways / numpy.maximum(support, SMALLEST_SUPPORT * GRAVITY), 0.0)
    needed[: frames // 2 + 2] = 0.0
    needed[-frames // 2 - 2 :] = 0.0
    return needed
