"""사진의 픽셀마다 찾는 물건의 색이 얼마나 되는지 셈하고, 그 색이 끝나는 곳(경계)을 찾는다.

실제 책상에서 색으로 가를 수 있는 것은 셋이다: 팔의 플라스틱(보라색), 블록(빨간색), 상자(아주 어두움).
밝은 곳과 그늘에서 같은 값이 나오게, 색의 차이를 그 색의 밝기로 나눈다.
"""

import numpy

# 색의 몫이 이보다 크면 그 물건이다. 사진에서 팔은 0.45~0.7이고 모터와 전선은 0.2 아래다.
# 블록은 0.5~0.65이고 나무 책상은 0.1쯤이다.
LEAST_SHARE_OF_PURPLE = 0.3
LEAST_SHARE_OF_RED = 0.35
# 상자의 밝기는 10~70, 상자 옆의 그늘은 95~110, 책상은 190쯤이다(가장 밝은 것이 255).
BRIGHTEST_OF_THE_BOX = 80.0
# 아주 어두운 픽셀은 잡음 때문에 색이 큰 것처럼 보인다. 나누는 밝기를 이보다 작게 두지 않는다.
LEAST_BRIGHTNESS_TO_DIVIDE_BY = 40.0

STEP_OF_THE_SEARCH = 0.5


def share_of_purple(picture: numpy.ndarray) -> numpy.ndarray:
    """팔의 플라스틱의 색. 파란색이 빨간색과 초록색의 평균보다 큰 만큼."""
    red, green, blue = channels_of(picture)
    return (blue - (red + green) / 2) / numpy.maximum(blue, LEAST_BRIGHTNESS_TO_DIVIDE_BY)


def share_of_red(picture: numpy.ndarray) -> numpy.ndarray:
    """블록의 색. 빨간색이 초록색과 파란색의 평균보다 큰 만큼."""
    red, green, blue = channels_of(picture)
    return (red - (green + blue) / 2) / numpy.maximum(red, LEAST_BRIGHTNESS_TO_DIVIDE_BY)


def darkness(picture: numpy.ndarray) -> numpy.ndarray:
    """밝기의 음수. 상자를 찾을 때, 다른 색과 같이 '이보다 크면 그 물건'으로 셈하려는 것이다."""
    return -picture.max(axis=2).astype(numpy.float64)


def channels_of(picture: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    values = picture.astype(numpy.float64)
    return values[..., 0], values[..., 1], values[..., 2]


def values_at(shares: numpy.ndarray, pixels: numpy.ndarray) -> numpy.ndarray:
    """픽셀과 픽셀 사이의 값도 이웃 넷에서 셈한다. pixels의 마지막 축은 (가로, 세로)다."""
    height, width = shares.shape
    across = numpy.clip(pixels[..., 0], 0.0, width - 1.001)
    down = numpy.clip(pixels[..., 1], 0.0, height - 1.001)
    left = across.astype(numpy.int64)
    top = down.astype(numpy.int64)
    to_the_right = across - left
    to_the_bottom = down - top
    upper = shares[top, left] * (1 - to_the_right) + shares[top, left + 1] * to_the_right
    lower = shares[top + 1, left] * (1 - to_the_right) + shares[top + 1, left + 1] * to_the_right
    return upper * (1 - to_the_bottom) + lower * to_the_bottom


def distances_to_the_edges(
    shares: numpy.ndarray, least_share: float, pixels: numpy.ndarray, normals: numpy.ndarray, reach: float
) -> numpy.ndarray:
    """점마다, 바깥쪽(normals)으로 얼마를 가야 그 색이 끝나는가(픽셀). 안쪽으로 가야 하면 음수다. 못 찾으면 NaN이다.

    안쪽 두 칸이 그 색이고 바깥쪽 두 칸이 그 색이 아닌 곳만 경계로 본다. 여러 곳이면 가장 가까운 곳이다.
    """
    steps = numpy.arange(-reach, reach + STEP_OF_THE_SEARCH, STEP_OF_THE_SEARCH)
    values = values_at(shares, pixels[:, None, :] + normals[:, None, :] * steps[None, :, None])
    is_the_color = values >= least_share
    is_an_edge = is_the_color[:, :-3] & is_the_color[:, 1:-2] & ~is_the_color[:, 2:-1] & ~is_the_color[:, 3:]
    last_inside = values[:, 1:-2]
    first_outside = values[:, 2:-1]
    # 두 칸 사이에서 색의 몫이 기준과 같아지는 곳.
    share_of_the_step = (last_inside - least_share) / numpy.maximum(last_inside - first_outside, 1e-9)
    places = steps[1:-2] + share_of_the_step * STEP_OF_THE_SEARCH
    distances = numpy.where(is_an_edge, numpy.abs(places), numpy.inf)
    nearest = distances.argmin(axis=1)
    everyone = numpy.arange(len(pixels))
    return numpy.where(is_an_edge.any(axis=1), places[everyone, nearest], numpy.nan)


def is_inside_the_picture(pixels: numpy.ndarray, shape: tuple[int, int], margin: float) -> numpy.ndarray:
    """사진의 가장자리에서 그만큼(픽셀) 안쪽에 있는가. 사진 밖으로 잘린 곳을 물건의 끝으로 보지 않으려는 것이다."""
    height, width = shape
    across, down = pixels[:, 0], pixels[:, 1]
    return (across > margin) & (across < width - 1 - margin) & (down > margin) & (down < height - 1 - margin)
