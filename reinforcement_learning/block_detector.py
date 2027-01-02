"""위쪽 카메라의 이미지에서 블록을 검출해서, 블록의 위치와 방향을 팔의 밑동을 기준으로 한 좌표(m)로 구한다.

같은 색의 픽셀이 서로 붙어 있는 영역 가운데 넓이가 블록의 윗면과 비슷한 것을 블록으로 본다. 영역마다 값 3개를 구한다.

- 위치: 카메라에서 윗면의 중심 픽셀을 지나는 직선이 높이 3cm(블록의 윗면)의 평면과 만나는 점.
- 방향: 윗면은 정사각형이어서 90도 회전시키면 같은 모양이다. 중심에서 각 픽셀을 향하는 각도에 4를 곱해서 계산하면
  방향 하나만 남는다.
- 보이는 비율: 검출한 윗면의 넓이를, 가려지지 않았을 때의 넓이로 나눈 값. 팔에 가려지면 작아진다.

상위 모델은 어느 블록인지를 이미지 안의 경계 상자로 알려 준다. 경계 상자는 실제 블록에서 8.9cm까지 벗어난 적이 있어서,
경계 상자의 위치로 바로 집을 수는 없다. 처음에는 경계 상자마다 그 주변에서만 블록을 찾았다. 그랬더니 경계 상자가 많이
벗어난 지시에서는 블록을 하나도 찾지 못했다. 지금은 이미지에서 블록을 먼저 모두 검출하고, 경계 상자와 블록을 하나씩
짝짓는다(match_blocks_to_bounding_boxes).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

import mujoco
import numpy
from so101_table_scene import NAME_OF_THE_TOP_CAMERA, SIDE_OF_THE_BLOCK

TOP_FACE_HEIGHT_M = SIDE_OF_THE_BLOCK
# 블록 윗면의 픽셀로 볼 색의 조건: 채도가 높고 어둡지 않다. 책상은 채도가 낮고, 블록의 옆면은 어둡다.
MIN_SATURATION = 0.40
MIN_BRIGHTNESS = 0.35
# 팔은 노란색이고 상자의 테두리는 초록색이다. 이 범위의 색상(도)은 블록으로 보지 않는다.
ARM_HUE_RANGE_DEG = (35.0, 75.0)
BOX_HUE_RANGE_DEG = (120.0, 180.0)
MAX_HUE_DIFFERENCE_DEG = 18.0
FULL_CIRCLE_DEG = 360.0
MAX_CHANNEL_VALUE = 255.0
SEARCH_RADIUS_PX = 90
MIN_BLOCK_AREA_PX = 60
# 영역을 블록으로 볼 넓이의 범위(가려지지 않은 윗면의 넓이에 대한 비율).
# 팔에 일부가 가려진 블록과 상자 안에서 기울어진 블록까지 포함한다.
MIN_BLOCK_AREA_FRACTION = 0.25
MAX_BLOCK_AREA_FRACTION = 1.8


# 이미지 안의 경계 상자: 왼쪽, 위, 오른쪽, 아래(픽셀)
BoundingBox = tuple[float, float, float, float]


class BlockNotDetectedError(Exception):
    """찾으려는 블록을 이미지에서 검출하지 못했다."""


@dataclass(frozen=True)
class ImageRegion:
    """이미지의 직사각형 영역. right_px 열과 bottom_px 행은 영역에 포함되지 않는다."""

    left_px: int
    top_px: int
    right_px: int
    bottom_px: int


@dataclass(frozen=True)
class DetectedBlock:
    """검출한 블록 하나.

    forward_m과 left_m은 팔의 밑동을 기준으로 한 위치(m)이고, yaw_rad는 방향(rad, ±45도 안)이다.
    column_px와 row_px는 이미지 안에서의 위치(픽셀)다.
    """

    forward_m: float
    left_m: float
    yaw_rad: float
    hue_deg: float
    visible_fraction: float
    column_px: float
    row_px: float


@dataclass(frozen=True)
class OverheadCamera:
    """카메라의 위치와 방향, 세로 화각, 이미지의 크기. rotation의 열 3개는 각각 카메라의 오른쪽, 위쪽, 뒤쪽 방향이다."""

    position_m: numpy.ndarray
    rotation: numpy.ndarray
    vertical_field_of_view_rad: float
    width_px: int
    height_px: int

    def compute_focal_length_px(self) -> float:
        """초점 거리를 픽셀 단위로 계산한다. 카메라에서 1m 떨어진 곳의 1m가 이미지에서 몇 픽셀인지와 같다."""
        return self.height_px / 2.0 / float(numpy.tan(self.vertical_field_of_view_rad / 2.0))

    def project_pixels_onto_plane(
        self, columns_px: numpy.ndarray, rows_px: numpy.ndarray, plane_height_m: float
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """픽셀마다, 카메라에서 그 픽셀을 지나는 직선이 높이 plane_height_m인 평면과 만나는 점(앞쪽, 왼쪽)을 구한다."""
        focal_length_px = self.compute_focal_length_px()
        rays_in_camera_frame = numpy.stack(
            [
                (columns_px - self.width_px / 2.0) / focal_length_px,
                (self.height_px / 2.0 - rows_px) / focal_length_px,
                -numpy.ones(len(columns_px)),
            ]
        )
        rays_in_world_frame = self.rotation @ rays_in_camera_frame
        ray_lengths = (plane_height_m - self.position_m[2]) / rays_in_world_frame[2]
        points_m = self.position_m[:, None] + ray_lengths * rays_in_world_frame
        return points_m[0], points_m[1]

    def project_point_to_pixel(self, point_m: numpy.ndarray) -> tuple[float, float]:
        """공간의 한 점이 이미지에서 보이는 위치(열, 행)를 계산한다."""
        right_m, up_m, back_m = self.rotation.T @ (numpy.asarray(point_m) - self.position_m)
        pixels_per_meter = self.compute_focal_length_px() / -back_m
        column_px = self.width_px / 2.0 + pixels_per_meter * right_m
        row_px = self.height_px / 2.0 - pixels_per_meter * up_m
        return float(column_px), float(row_px)

    def compute_top_face_side_px(self) -> float:
        """블록 윗면의 한 변이 이미지에서 몇 픽셀인지 계산한다."""
        return self.compute_focal_length_px() * SIDE_OF_THE_BLOCK / (self.position_m[2] - TOP_FACE_HEIGHT_M)


def build_overhead_camera(model: mujoco.MjModel, width_px: int, height_px: int) -> OverheadCamera:
    top_camera = model.camera(NAME_OF_THE_TOP_CAMERA)
    return OverheadCamera(
        position_m=model.cam_pos[top_camera.id].copy(),
        rotation=model.cam_mat0[top_camera.id].reshape(3, 3).copy(),
        vertical_field_of_view_rad=float(numpy.deg2rad(model.cam_fovy[top_camera.id])),
        width_px=width_px,
        height_px=height_px,
    )


def convert_rgb_to_hsv(image: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """RGB 이미지를 픽셀마다의 색상(도), 채도(0~1), 밝기(0~1)로 바꾼다."""
    red, green, blue = numpy.moveaxis(image.astype(numpy.float64) / MAX_CHANNEL_VALUE, -1, 0)
    max_channel = numpy.maximum(numpy.maximum(red, green), blue)
    min_channel = numpy.minimum(numpy.minimum(red, green), blue)
    chroma = numpy.maximum(max_channel - min_channel, 1e-9)
    hue_sextants = numpy.where(
        max_channel == red,
        (green - blue) / chroma % 6.0,
        numpy.where(max_channel == green, (blue - red) / chroma + 2.0, (red - green) / chroma + 4.0),
    )
    return hue_sextants * 60.0, (max_channel - min_channel) / numpy.maximum(max_channel, 1e-9), max_channel


def compute_hue_differences_deg(hues_deg: numpy.ndarray, hue_deg: float) -> numpy.ndarray:
    """색상끼리의 차이를 색상환에서의 각도(0~180도)로 계산한다."""
    hue_difference_deg = numpy.abs(hues_deg - hue_deg) % FULL_CIRCLE_DEG
    return numpy.minimum(hue_difference_deg, FULL_CIRCLE_DEG - hue_difference_deg)


def compute_block_color_mask(
    hues_deg: numpy.ndarray, saturations: numpy.ndarray, brightness: numpy.ndarray
) -> numpy.ndarray:
    """블록의 윗면일 수 있는 픽셀을 참으로 표시한 배열을 만든다. 팔의 노란색과 상자의 초록색은 제외한다."""
    mask = (saturations >= MIN_SATURATION) & (brightness >= MIN_BRIGHTNESS)
    for min_hue_deg, max_hue_deg in (ARM_HUE_RANGE_DEG, BOX_HUE_RANGE_DEG):
        mask &= (hues_deg < min_hue_deg) | (hues_deg > max_hue_deg)
    return mask


def compute_circular_mean_hue_deg(hues_deg: numpy.ndarray) -> float:
    """색상들의 평균을 계산한다.

    빨간색은 0도와 360도 양쪽에 걸쳐 있어서, 각도를 단위 벡터로 바꿔서 더한 뒤 다시 각도로 바꾼다.
    """
    hue_angles_rad = numpy.deg2rad(hues_deg)
    mean_hue_deg = numpy.rad2deg(numpy.arctan2(numpy.sin(hue_angles_rad).sum(), numpy.cos(hue_angles_rad).sum()))
    return float(mean_hue_deg % FULL_CIRCLE_DEG)


def find_dominant_hue_deg(hues_deg: numpy.ndarray) -> float:
    """가장 많은 픽셀이 가진 색상을 찾는다. 색이 다른 블록이 여러 개 있으면 픽셀이 가장 많은 색을 고른다."""
    counts, bin_edges = numpy.histogram(hues_deg, bins=36, range=(0.0, FULL_CIRCLE_DEG))
    smoothed_counts = counts + numpy.roll(counts, 1) + numpy.roll(counts, -1)
    peak_bin_index = int(numpy.argmax(smoothed_counts))
    peak_hue_deg = (bin_edges[peak_bin_index] + bin_edges[peak_bin_index + 1]) / 2.0
    return compute_circular_mean_hue_deg(
        hues_deg[compute_hue_differences_deg(hues_deg, peak_hue_deg) <= MAX_HUE_DIFFERENCE_DEG]
    )


def find_connected_components(mask: numpy.ndarray) -> list[numpy.ndarray]:
    """서로 붙어 있는 픽셀끼리 묶은 영역을 모두 찾는다.

    픽셀 하나에서 시작해서, 영역이 더 커지지 않을 때까지 옆의 픽셀을 붙인다.
    """
    remaining_mask = mask.copy()
    components = []
    while remaining_mask.any():
        component = numpy.zeros_like(mask)
        component.flat[int(numpy.argmax(remaining_mask))] = True
        previous_area_px = 0
        while component.sum() > previous_area_px:
            previous_area_px = int(component.sum())
            grown = component.copy()
            grown[1:] |= component[:-1]
            grown[:-1] |= component[1:]
            grown[:, 1:] |= component[:, :-1]
            grown[:, :-1] |= component[:, 1:]
            component = grown & remaining_mask
        remaining_mask &= ~component
        components.append(component)
    return components


def compute_bounding_region(mask: numpy.ndarray) -> ImageRegion:
    """참인 픽셀이 모두 들어가는 가장 작은 직사각형 영역을 계산한다."""
    rows_px, columns_px = numpy.nonzero(mask)
    return ImageRegion(int(columns_px.min()), int(rows_px.min()), int(columns_px.max()) + 1, int(rows_px.max()) + 1)


def estimate_square_yaw_rad(forward_m: numpy.ndarray, left_m: numpy.ndarray) -> float:
    """정사각형을 이루는 점들에서 변의 방향(rad, ±45도 안)을 추정한다.

    방향을 가장 잘 알려 주는 점은 모서리에 가까운 점이고, 그런 점일수록 중심에서 멀다.
    그래서 중심까지의 거리의 네제곱을 가중치로 쓴다.
    """
    point_angles_rad = numpy.arctan2(left_m - left_m.mean(), forward_m - forward_m.mean())
    weights = ((left_m - left_m.mean()) ** 2 + (forward_m - forward_m.mean()) ** 2) ** 2
    # 모서리는 변의 방향에서 45도 회전한 곳에 있다. 각도에 4를 곱하면 180도 차이가 나므로, 부호를 바꿔서 맞춘다.
    quadrupled_yaw_rad = numpy.angle(-numpy.sum(weights * numpy.exp(4j * point_angles_rad)))
    return float(quadrupled_yaw_rad / 4.0)


def compute_search_region(previous_detection: DetectedBlock, image: numpy.ndarray) -> ImageRegion:
    """전에 검출한 위치의 주변 영역을 계산한다. 영역이 이미지 밖으로 나가지 않게 한다."""
    height_px, width_px = image.shape[:2]
    return ImageRegion(
        left_px=int(numpy.clip(previous_detection.column_px - SEARCH_RADIUS_PX, 0, width_px - 1)),
        top_px=int(numpy.clip(previous_detection.row_px - SEARCH_RADIUS_PX, 0, height_px - 1)),
        right_px=int(numpy.clip(previous_detection.column_px + SEARCH_RADIUS_PX, 1, width_px)),
        bottom_px=int(numpy.clip(previous_detection.row_px + SEARCH_RADIUS_PX, 1, height_px)),
    )


def compute_bounding_box_center_px(bounding_box_px: BoundingBox) -> numpy.ndarray:
    left_px, top_px, right_px, bottom_px = bounding_box_px
    return numpy.array([(left_px + right_px) / 2.0, (top_px + bottom_px) / 2.0])


def find_min_cost_assignment(costs: numpy.ndarray) -> list[tuple[int, int]]:
    """행과 열을 하나씩 짝지을 때 비용의 합이 가장 작은 짝들을 찾는다. 행과 열 가운데 수가 적은 쪽은 모두 짝지어진다."""
    if costs.shape[0] > costs.shape[1]:
        return [(row_index, column_index) for column_index, row_index in find_min_cost_assignment(costs.T)]
    row_indices = range(costs.shape[0])
    best_column_indices: tuple[int, ...] = ()
    min_total_cost = numpy.inf
    for column_indices in permutations(range(costs.shape[1]), costs.shape[0]):
        total_cost = float(costs[list(row_indices), list(column_indices)].sum())
        if total_cost < min_total_cost:
            best_column_indices, min_total_cost = column_indices, total_cost
    return list(zip(row_indices, best_column_indices, strict=True))


class BlockDetector:
    """이미지 한 장에서 블록을 검출한다."""

    def __init__(self, camera: OverheadCamera) -> None:
        self.camera = camera
        self.top_face_area_px = camera.compute_top_face_side_px() ** 2

    def detect_all_blocks(self, image: numpy.ndarray) -> list[DetectedBlock]:
        """이미지에 보이는 블록을 모두 검출한다.

        픽셀이 가장 많은 색부터 차례로, 그 색의 영역 가운데 넓이가 블록의 윗면과 비슷한 것을 모은다.
        """
        hues_deg, saturations, brightness = convert_rgb_to_hsv(image)
        remaining_mask = compute_block_color_mask(hues_deg, saturations, brightness)
        detections = []
        while remaining_mask.sum() >= MIN_BLOCK_AREA_PX:
            hue_deg = find_dominant_hue_deg(hues_deg[remaining_mask])
            hue_mask = remaining_mask & (compute_hue_differences_deg(hues_deg, hue_deg) <= MAX_HUE_DIFFERENCE_DEG)
            detections.extend(self.detect_blocks_with_hue(hue_mask, hue_deg))
            remaining_mask &= ~hue_mask
        return detections

    def match_blocks_to_bounding_boxes(
        self, image: numpy.ndarray, bounding_boxes_px: Sequence[BoundingBox]
    ) -> list[DetectedBlock | None]:
        """상위 모델이 답한 경계 상자마다 검출한 블록을 하나씩 짝짓는다. 짝이 없는 경계 상자의 자리에는 None을 넣는다.

        경계 상자의 중심과 블록 사이의 거리를 제곱해서 모두 더한 값이 가장 작아지도록 짝짓는다.
        경계 상자와 블록의 수가 같으면, 경계 상자가 모두 한쪽으로 벗어나 있어도 짝은 달라지지 않는다.
        """
        detections = self.detect_all_blocks(image)
        matched_detections: list[DetectedBlock | None] = [None] * len(bounding_boxes_px)
        if not detections or not bounding_boxes_px:
            return matched_detections
        detection_centers_px = numpy.array([[detection.column_px, detection.row_px] for detection in detections])
        box_centers_px = numpy.array(
            [compute_bounding_box_center_px(bounding_box_px) for bounding_box_px in bounding_boxes_px]
        )
        squared_distances_px = ((box_centers_px[:, None, :] - detection_centers_px[None, :, :]) ** 2).sum(axis=2)
        for box_index, detection_index in find_min_cost_assignment(squared_distances_px):
            matched_detections[box_index] = detections[detection_index]
        return matched_detections

    def find_same_block(self, image: numpy.ndarray, previous_detection: DetectedBlock) -> DetectedBlock:
        """전에 검출한 블록을 새 이미지에서 찾는다. 같은 색의 블록 가운데 전의 위치에서 가장 가까운 것을 고른다."""
        nearest_detection = None
        min_distance_px = numpy.inf
        for detection in self.detect_all_blocks(image):
            hue_difference_deg = compute_hue_differences_deg(numpy.array(detection.hue_deg), previous_detection.hue_deg)
            distance_px = float(
                numpy.hypot(
                    detection.column_px - previous_detection.column_px, detection.row_px - previous_detection.row_px
                )
            )
            if hue_difference_deg <= MAX_HUE_DIFFERENCE_DEG and distance_px < min_distance_px:
                nearest_detection, min_distance_px = detection, distance_px
        if nearest_detection is None:
            raise BlockNotDetectedError("그 색의 블록이 이미지에 없습니다.")
        return nearest_detection

    def detect_block_near(self, image: numpy.ndarray, previous_detection: DetectedBlock) -> DetectedBlock:
        """전에 검출한 위치의 주변에서만 같은 색의 블록을 찾는다.

        블록을 집으러 가는 동안 1초에 10번 호출하므로 빨라야 한다.
        """
        region = compute_search_region(previous_detection, image)
        cropped_image = image[region.top_px : region.bottom_px, region.left_px : region.right_px]
        hues_deg, saturations, brightness = convert_rgb_to_hsv(cropped_image)
        hue_deg = previous_detection.hue_deg
        hue_mask = compute_block_color_mask(hues_deg, saturations, brightness)
        hue_mask &= compute_hue_differences_deg(hues_deg, hue_deg) <= MAX_HUE_DIFFERENCE_DEG
        components = find_connected_components(hue_mask)
        if not components:
            raise BlockNotDetectedError("전에 검출한 위치의 주변에 그 색이 없습니다.")
        largest_component = max(components, key=numpy.sum)
        if largest_component.sum() < MIN_BLOCK_AREA_PX:
            raise BlockNotDetectedError("그 색의 영역이 너무 작습니다.")
        return self.build_detected_block(largest_component, region, hue_deg)

    def detect_blocks_with_hue(self, hue_mask: numpy.ndarray, hue_deg: float) -> list[DetectedBlock]:
        region = compute_bounding_region(hue_mask)
        detections = []
        for component in find_connected_components(
            hue_mask[region.top_px : region.bottom_px, region.left_px : region.right_px]
        ):
            area_fraction = component.sum() / self.top_face_area_px
            if MIN_BLOCK_AREA_FRACTION <= area_fraction <= MAX_BLOCK_AREA_FRACTION:
                detections.append(self.build_detected_block(component, region, hue_deg))
        return detections

    def build_detected_block(self, top_face_mask: numpy.ndarray, region: ImageRegion, hue_deg: float) -> DetectedBlock:
        """윗면의 픽셀들에서 블록의 위치와 방향을 계산한다."""
        rows_px, columns_px = numpy.nonzero(top_face_mask)
        rows_px = rows_px + region.top_px + 0.5
        columns_px = columns_px + region.left_px + 0.5
        forward_m, left_m = self.camera.project_pixels_onto_plane(columns_px, rows_px, TOP_FACE_HEIGHT_M)
        return DetectedBlock(
            forward_m=float(forward_m.mean()),
            left_m=float(left_m.mean()),
            yaw_rad=estimate_square_yaw_rad(forward_m, left_m),
            hue_deg=hue_deg,
            visible_fraction=len(rows_px) / self.top_face_area_px,
            column_px=float(columns_px.mean()),
            row_px=float(rows_px.mean()),
        )
