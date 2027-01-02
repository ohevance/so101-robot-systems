"""무게중심이 움직인 기록을 보고, 그렇게 움직이는 데 필요한 바닥의 마찰 계수를 계산한다.

몸의 무게중심을 수평으로 가속하려면 바닥이 발을 그만큼 수평으로 밀어야 한다. 바닥이 수평으로 미는 힘은 '마찰 계수 x
위로 받치는 힘'을 넘지 못한다. 그래서 필요한 마찰 계수는 다음 값 이상이다.
    무게중심의 수평 가속도 / (중력 가속도 + 무게중심의 수직 가속도)
사람에게도 로봇에게도 똑같이 적용된다.
"""

import numpy

GRAVITY_MPS2 = 9.81
# 무게중심의 위치를 두 번 미분하면 프레임 사이의 작은 떨림이 커진다. 이 시간만큼 평균을 내서 매끄럽게 만든 뒤에
# 미분한다.
SMOOTHING_WINDOW_S = 0.26
# 뛰어올라서 바닥이 몸을 받치지 않을 때는 이 계산이 의미가 없다. 받치는 힘이 몸무게의 이 비율보다 작은 프레임은 뺀다.
MIN_SUPPORT_RATIO = 0.2


def smooth_with_hann_window(values: numpy.ndarray, window_frames: int) -> numpy.ndarray:
    """앞뒤 프레임과 가중 평균을 내서 매끄럽게 만든다. 가중치는 종 모양의 한 창(Hann window)이다."""
    weights = numpy.hanning(window_frames + 2)[1:-1]
    weights /= weights.sum()
    padded = numpy.pad(values, ((window_frames // 2, window_frames // 2), (0, 0)), mode="edge")
    return numpy.stack([numpy.convolve(column, weights, mode="valid") for column in padded.T], axis=1)


def compute_required_friction(center_positions_m: numpy.ndarray, frame_period_s: float) -> numpy.ndarray:
    """무게중심이 그렇게 움직이는 데 필요한 최소 마찰 계수를 프레임마다 계산한다.

    두 가지 프레임은 0으로 둔다. 바닥이 몸을 거의 받치지 않는 프레임과, 평균을 낼 앞뒤 프레임이 모자라는 처음과 끝의
    프레임이다.
    """
    window_frames = 2 * round(SMOOTHING_WINDOW_S / frame_period_s / 2) + 1
    smoothed_positions_m = smooth_with_hann_window(center_positions_m, window_frames)
    velocities_mps = numpy.gradient(smoothed_positions_m, frame_period_s, axis=0)
    accelerations_mps2 = numpy.gradient(velocities_mps, frame_period_s, axis=0)
    support_acceleration_mps2 = GRAVITY_MPS2 + accelerations_mps2[:, 2]
    horizontal_acceleration_mps2 = numpy.linalg.norm(accelerations_mps2[:, :2], axis=1)
    is_supported = support_acceleration_mps2 > MIN_SUPPORT_RATIO * GRAVITY_MPS2
    required_friction = numpy.where(
        is_supported,
        horizontal_acceleration_mps2 / numpy.maximum(support_acceleration_mps2, MIN_SUPPORT_RATIO * GRAVITY_MPS2),
        0.0,
    )
    required_friction[: window_frames // 2 + 2] = 0.0
    required_friction[-window_frames // 2 - 2 :] = 0.0
    return required_friction
