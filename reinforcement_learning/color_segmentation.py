"""찾으려는 물체의 색이 픽셀마다 얼마나 강한지 계산하고, 그 색이 끝나는 곳(경계)을 찾는다.

실제 책상에서 색으로 구분할 수 있는 것은 3가지다: 팔의 플라스틱(보라색), 블록(빨간색), 상자(아주 어두움).
밝은 곳과 그늘에서 같은 값이 나오도록, 색의 차이를 그 색의 밝기로 나눈다.
"""

import numpy

# 색의 비율이 이보다 크면 그 물체로 본다. 이미지에서 팔은 0.45~0.7이고, 모터와 전선은 0.2보다 작다.
# 블록은 0.5~0.65이고, 나무 책상은 약 0.1이다.
MIN_PURPLE_RATIO = 0.3
MIN_RED_RATIO = 0.35
# 상자의 밝기는 10~70, 상자 옆의 그늘은 95~110, 책상은 약 190이다(가장 밝은 값이 255).
MAX_BOX_BRIGHTNESS = 80.0
# 아주 어두운 픽셀은 노이즈 때문에 색이 강한 것처럼 계산된다. 그래서 나누는 밝기가 이보다 작아지지 않게 한다.
MIN_DIVISOR_BRIGHTNESS = 40.0

SEARCH_STEP_PX = 0.5


def compute_purple_ratio(image: numpy.ndarray) -> numpy.ndarray:
    """팔의 플라스틱 색. 파란색이 빨간색과 초록색의 평균보다 큰 정도."""
    red, green, blue = split_channels(image)
    return (blue - (red + green) / 2) / numpy.maximum(blue, MIN_DIVISOR_BRIGHTNESS)


def compute_red_ratio(image: numpy.ndarray) -> numpy.ndarray:
    """블록의 색. 빨간색이 초록색과 파란색의 평균보다 큰 정도."""
    red, green, blue = split_channels(image)
    return (red - (green + blue) / 2) / numpy.maximum(red, MIN_DIVISOR_BRIGHTNESS)


def compute_darkness(image: numpy.ndarray) -> numpy.ndarray:
    """밝기에 음의 부호를 붙인 값. 상자도 다른 색과 같이 '이보다 크면 그 물체'라고 판단하려고 쓴다."""
    return -image.max(axis=2).astype(numpy.float64)


def split_channels(image: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    pixel_values = image.astype(numpy.float64)
    return pixel_values[..., 0], pixel_values[..., 1], pixel_values[..., 2]


def interpolate_values(ratios: numpy.ndarray, pixels: numpy.ndarray) -> numpy.ndarray:
    """픽셀 사이의 값은 이웃한 픽셀 4개로 보간한다. pixels의 마지막 축은 (가로, 세로)다."""
    height, width = ratios.shape
    x_px = numpy.clip(pixels[..., 0], 0.0, width - 1.001)
    y_px = numpy.clip(pixels[..., 1], 0.0, height - 1.001)
    left_column = x_px.astype(numpy.int64)
    top_row = y_px.astype(numpy.int64)
    right_ratio = x_px - left_column
    bottom_ratio = y_px - top_row
    upper_values = ratios[top_row, left_column] * (1 - right_ratio) + ratios[top_row, left_column + 1] * right_ratio
    lower_values = (
        ratios[top_row + 1, left_column] * (1 - right_ratio) + ratios[top_row + 1, left_column + 1] * right_ratio
    )
    return upper_values * (1 - bottom_ratio) + lower_values * bottom_ratio


def find_edge_distances(
    ratios: numpy.ndarray, min_ratio: float, pixels: numpy.ndarray, normals: numpy.ndarray, search_range_px: float
) -> numpy.ndarray:
    """점마다, 바깥쪽(normals)으로 얼마를 가야 색이 끝나는가(픽셀). 안쪽으로 가야 하면 음수이고, 찾지 못하면 NaN이다.

    안쪽 두 칸이 그 색이고 바깥쪽 두 칸이 그 색이 아닌 곳만 경계로 본다. 경계가 여러 개이면 가장 가까운 것을 고른다.
    """
    search_steps = numpy.arange(-search_range_px, search_range_px + SEARCH_STEP_PX, SEARCH_STEP_PX)
    interpolated_values = interpolate_values(
        ratios, pixels[:, None, :] + normals[:, None, :] * search_steps[None, :, None]
    )
    has_color = interpolated_values >= min_ratio
    is_edge = has_color[:, :-3] & has_color[:, 1:-2] & ~has_color[:, 2:-1] & ~has_color[:, 3:]
    last_inside_ratios = interpolated_values[:, 1:-2]
    first_outside_ratios = interpolated_values[:, 2:-1]
    # 두 칸 사이에서 색의 비율이 기준과 같아지는 곳.
    step_fraction = (last_inside_ratios - min_ratio) / numpy.maximum(last_inside_ratios - first_outside_ratios, 1e-9)
    edge_positions = search_steps[1:-2] + step_fraction * SEARCH_STEP_PX
    distances = numpy.where(is_edge, numpy.abs(edge_positions), numpy.inf)
    nearest_index = distances.argmin(axis=1)
    row_indices = numpy.arange(len(pixels))
    return numpy.where(is_edge.any(axis=1), edge_positions[row_indices, nearest_index], numpy.nan)


def is_inside_image(pixels: numpy.ndarray, shape: tuple[int, int], margin: float) -> numpy.ndarray:
    """이미지의 가장자리에서 주어진 픽셀보다 안쪽에 있는지. 이미지 밖으로 잘린 곳을 물체의 경계로 보지 않으려고
    확인한다."""
    height, width = shape
    x_px, y_px = pixels[:, 0], pixels[:, 1]
    return (x_px > margin) & (x_px < width - 1 - margin) & (y_px > margin) & (y_px < height - 1 - margin)
