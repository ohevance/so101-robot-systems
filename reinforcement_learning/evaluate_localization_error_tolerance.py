"""검출한 블록의 위치에 오차가 얼마나 있어도 정책이 블록을 집는지 평가한다.

이 결과로 계층 사이의 인터페이스에 넣을 조건(검출한 위치의 오차를 몇 mm까지 허용하는가)을 정한다.

실제 책상에서 검출한 위치에 오차가 생기는 가장 큰 원인은, 카메라의 위치를 실제와 다르게 알고 있는 것이다.
그래서 검출에 쓰는 카메라의 위치를 실제 위치에서 0, 5, 10, 15, 20mm 옮겨서 평가한다. 옮기는 방향은 시도마다 무작위로
고른다. 그러면 검출한 위치가 모두 그만큼 이동하고, 팔이 움직이는 동안 다시 검출해도 오차가 줄어들지 않는다.

실행: python evaluate_localization_error_tolerance.py --scene <장면 json> --motors <모터 json> [--imitation <act.pt>]
          [--policy <.pt>] --policy-name <결과 표에 적을 정책의 이름> --output <결과 표 파일> [--pick-count 60]
"""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy
from block_detector import BlockDetector, build_overhead_camera
from evaluate_three_layer_system import load_lower_policy
from lower_layers import LowerLayers
from motors_of_the_so101 import load_the_motors
from multi_block_table_environment import (
    BLOCKS,
    OVERHEAD_IMAGE_HEIGHT_PX,
    OVERHEAD_IMAGE_WIDTH_PX,
    MultiBlockTableEnvironment,
    sample_layout,
)
from real_table_environment import MIN_SUCCESS_RATE, EvaluatedPolicy, build_real_table, load_scene
from so101_table_scene import SIDE_OF_THE_BLOCK

CAMERA_ERRORS_MM = (0, 5, 10, 15, 20)
DEFAULT_PICK_COUNT = 60
LAYOUT_SEED = 20261231
BOUNDING_BOX_HALF_SIZE_PX = 26.0
MILLIMETERS_PER_METER = 1000.0
PERCENT = 100.0


@dataclass(frozen=True)
class ErrorToleranceRow:
    """카메라의 위치에 그만큼의 오차를 주었을 때의 결과(결과 표의 한 행)."""

    policy: str
    camera_error_mm: int
    pick_count: int
    success_rate: float
    median_duration_s: float


def evaluate_picks_with_camera_error(
    environment: MultiBlockTableEnvironment,
    policy: EvaluatedPolicy,
    renderer: mujoco.Renderer,
    camera_error_mm: float,
    pick_count: int,
) -> tuple[float, float]:
    """성공률과, 걸린 시간의 중앙값을 돌려준다. 오차의 크기가 달라도 블록의 배치와 카메라를 옮기는 방향은 같다."""
    random_generator = numpy.random.default_rng(LAYOUT_SEED)
    camera = build_overhead_camera(environment.model, OVERHEAD_IMAGE_WIDTH_PX, OVERHEAD_IMAGE_HEIGHT_PX)
    success_count = 0
    durations_s = []
    for pick_index in range(pick_count):
        environment.reset_to_layout(sample_layout(environment.real_table, random_generator))
        block_index = pick_index % len(BLOCKS)
        direction_rad = random_generator.uniform(0.0, 2.0 * numpy.pi)
        camera_offset_m = (
            camera_error_mm
            / MILLIMETERS_PER_METER
            * numpy.array([numpy.cos(direction_rad), numpy.sin(direction_rad), 0.0])
        )
        detector = BlockDetector(replace(camera, position_m=camera.position_m + camera_offset_m))
        lower_layers = LowerLayers(environment, policy, renderer, detector)
        top_face_center_m = environment.get_block_position(block_index) + numpy.array([0.0, 0.0, SIDE_OF_THE_BLOCK / 2])
        column_px, row_px = camera.project_point_to_pixel(top_face_center_m)
        bounding_box_px = (
            column_px - BOUNDING_BOX_HALF_SIZE_PX,
            row_px - BOUNDING_BOX_HALF_SIZE_PX,
            column_px + BOUNDING_BOX_HALF_SIZE_PX,
            row_px + BOUNDING_BOX_HALF_SIZE_PX,
        )
        pick_result = lower_layers.pick(
            detector.match_blocks_to_bounding_boxes(lower_layers.capture_image(), [bounding_box_px])[0]
        )
        lower_layers.return_to_start()
        success_count += environment.is_block_settled_in_box(block_index)
        durations_s.append(pick_result.duration_s)
    return success_count / pick_count, float(numpy.median(durations_s))


def main() -> None:
    parser = argparse.ArgumentParser(description="검출한 위치에 오차가 얼마나 있어도 정책이 블록을 집는지 평가한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--imitation", type=Path, default=None)
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--policy-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pick-count", type=int, default=DEFAULT_PICK_COUNT)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    environment = MultiBlockTableEnvironment(build_real_table(load_scene(arguments.scene), motors), motors)
    policy = load_lower_policy(arguments.imitation, arguments.policy, arguments.device)
    renderer = mujoco.Renderer(environment.model, height=OVERHEAD_IMAGE_HEIGHT_PX, width=OVERHEAD_IMAGE_WIDTH_PX)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    rows = []
    max_passing_error_mm = None
    for camera_error_mm in CAMERA_ERRORS_MM:
        success_rate, median_duration_s = evaluate_picks_with_camera_error(
            environment, policy, renderer, camera_error_mm, arguments.pick_count
        )
        rows.append(
            ErrorToleranceRow(
                arguments.policy_name,
                camera_error_mm,
                arguments.pick_count,
                round(success_rate, 4),
                round(median_duration_s, 1),
            )
        )
        if success_rate >= MIN_SUCCESS_RATE:
            max_passing_error_mm = camera_error_mm
        summary_text = (
            f"{arguments.pick_count}번 가운데 {success_rate * PERCENT:.0f}% 성공, "
            f"걸린 시간의 중앙값 {median_duration_s:.1f}초"
        )
        print(f"  {arguments.policy_name} | 카메라 위치 오차 {camera_error_mm:2d}mm: {summary_text}", flush=True)
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    if max_passing_error_mm is None:
        print(f"[허용 오차] 오차가 없어도 성공률이 {MIN_SUCCESS_RATE * PERCENT:.0f}%에 못 미칩니다.")
    else:
        print(f"[허용 오차] 성공률이 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상인 가장 큰 오차: {max_passing_error_mm}mm")


if __name__ == "__main__":
    main()
