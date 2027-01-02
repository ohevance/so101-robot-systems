"""상위 모델(비전 언어 모델)이 이미지에서 블록을 얼마나 정확하게 알아보는지 평가한다. 팔은 움직이지 않는다.

배치마다 블록 3개 가운데 일부는 책상 위에, 일부는 상자 안에 둔다. 상위 모델에게 "책상 위의 블록을 모두 정리해 줘"라고
지시하고, 답에서 다음 3가지를 확인한다.
- 이름: 블록 3개를 모두, 각각 한 번씩만 답했는가.
- 위치: 답한 경계 상자의 중심이 실제 블록에서 몇 cm 떨어져 있는가. 그 경계 상자와 짝지어 검출한 블록의 위치 오차도
  함께 측정한다.
- 상자: 블록이 상자 안에 있는지를 맞게 답했는가.

실행: python evaluate_planner_perception.py --scene <장면 json> --motors <모터 json> --address <Ollama의 주소>
          --output <결과 표 파일> [--layout-count 30]
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy
from block_detector import (
    TOP_FACE_HEIGHT_M,
    BlockDetector,
    BoundingBox,
    DetectedBlock,
    build_overhead_camera,
    compute_bounding_box_center_px,
)
from demonstration_replay import BlockPose
from local_language_model import DEFAULT_MODEL, LocalLanguageModel, ModelRequestError
from motors_of_the_so101 import load_the_motors
from multi_block_table_environment import (
    BLOCKS,
    OVERHEAD_IMAGE_HEIGHT_PX,
    OVERHEAD_IMAGE_WIDTH_PX,
    MultiBlockTableEnvironment,
    TableLayout,
    sample_layout,
)
from real_table_environment import RealTable, build_real_table, load_scene
from vision_language_planner import VisibleBlock, VisionLanguagePlanner

INSTRUCTION_TEXT = "책상 위의 블록을 모두 정리해 줘."
DEFAULT_LAYOUT_COUNT = 30
LAYOUT_SEED = 20261232
IN_BOX_BLOCK_FRACTION = 0.35
IN_BOX_BLOCK_SPACING_M = 0.04
SETTLING_STEPS = 20
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


@dataclass(frozen=True)
class BlockPerceptionRow:
    """블록 하나에 대한 평가 결과(결과 표의 한 행). 모델이 답하지 않은 블록은 오차가 비어 있다."""

    layout_number: int
    block: str
    is_named_once: bool
    bounding_box_error_cm: float | None
    detection_error_cm: float | None
    is_in_box: bool
    is_reported_in_box: bool | None
    planner_duration_s: float


def sample_layout_with_blocks_in_box(real_table: RealTable, random_generator: numpy.random.Generator) -> TableLayout:
    """블록 3개를 책상 위에 놓는 배치를 고른 다음, 그 가운데 일부를 상자 안의 서로 다른 위치로 옮긴다."""
    layout = sample_layout(real_table, random_generator)
    box_center_forward_m, box_center_left_m = real_table.task_table.box_center_m
    block_poses = []
    for block_index, block_pose in enumerate(layout.block_poses):
        if random_generator.random() < IN_BOX_BLOCK_FRACTION:
            offset_m = IN_BOX_BLOCK_SPACING_M * (block_index - 1)
            block_pose = BlockPose(box_center_forward_m, box_center_left_m + offset_m, block_pose.yaw_rad)
        block_poses.append(block_pose)
    return replace(layout, block_poses=tuple(block_poses))


def find_visible_index_by_color(visible_blocks: Sequence[VisibleBlock], label: str) -> int | None:
    """모델이 답한 블록 가운데 그 색의 이름을 가진 것이 정확히 하나일 때만, 그 블록의 번호를 돌려준다."""
    color_name = label.split()[0]
    matching_indices = [visible_index for visible_index, block in enumerate(visible_blocks) if color_name in block.name]
    if len(matching_indices) == 1:
        return matching_indices[0]
    return None


class PlannerPerceptionEvaluation:
    """배치 하나의 이미지를 상위 모델에게 보여 주고, 답을 시뮬레이터가 알고 있는 실제 값과 비교한다."""

    def __init__(self, environment: MultiBlockTableEnvironment, model: LocalLanguageModel) -> None:
        self.environment = environment
        self.planner = VisionLanguagePlanner(model)
        self.camera = build_overhead_camera(environment.model, OVERHEAD_IMAGE_WIDTH_PX, OVERHEAD_IMAGE_HEIGHT_PX)
        self.detector = BlockDetector(self.camera)
        self.renderer = mujoco.Renderer(
            environment.model, height=OVERHEAD_IMAGE_HEIGHT_PX, width=OVERHEAD_IMAGE_WIDTH_PX
        )
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False

    def evaluate_layout(self, layout_number: int, layout: TableLayout) -> list[BlockPerceptionRow]:
        environment = self.environment
        environment.reset_to_layout(layout)
        for _ in range(SETTLING_STEPS):
            environment.step(numpy.zeros((1, environment.model.nu)))
        image = environment.render_overhead_image(self.renderer)
        visible_blocks: list[VisibleBlock] = []
        planner_duration_s = 0.0
        try:
            plan = self.planner.plan(INSTRUCTION_TEXT, image)
            visible_blocks, planner_duration_s = plan.visible_blocks, plan.duration_s
        except ModelRequestError as error:
            print(f"    {layout_number}번 배치: {error}", flush=True)
        detections = self.detector.match_blocks_to_bounding_boxes(
            image, [block.bounding_box_px for block in visible_blocks]
        )
        rows = []
        for block_index, block_definition in enumerate(BLOCKS):
            true_position_m = environment.get_block_position(block_index)[:2]
            bounding_box_error_cm, detection_error_cm, is_reported_in_box = None, None, None
            visible_index = find_visible_index_by_color(visible_blocks, block_definition.label)
            if visible_index is not None:
                bounding_box_error_cm = self.compute_bounding_box_error_cm(
                    true_position_m, visible_blocks[visible_index].bounding_box_px
                )
                detection_error_cm = compute_detection_error_cm(true_position_m, detections[visible_index])
                is_reported_in_box = visible_blocks[visible_index].is_in_box
            rows.append(
                BlockPerceptionRow(
                    layout_number=layout_number,
                    block=block_definition.label,
                    is_named_once=visible_index is not None,
                    bounding_box_error_cm=bounding_box_error_cm,
                    detection_error_cm=detection_error_cm,
                    is_in_box=environment.is_block_in_box(block_index),
                    is_reported_in_box=is_reported_in_box,
                    planner_duration_s=planner_duration_s,
                )
            )
        return rows

    def compute_bounding_box_error_cm(self, true_position_m: numpy.ndarray, bounding_box_px: BoundingBox) -> float:
        """경계 상자의 중심을 책상 위의 위치로 바꿔서, 실제 블록까지의 거리(cm)를 계산한다."""
        column_px, row_px = compute_bounding_box_center_px(bounding_box_px)
        forward_m, left_m = self.camera.project_pixels_onto_plane(
            numpy.array([column_px]), numpy.array([row_px]), TOP_FACE_HEIGHT_M
        )
        return round(
            float(numpy.hypot(forward_m[0] - true_position_m[0], left_m[0] - true_position_m[1]))
            * CENTIMETERS_PER_METER,
            3,
        )


def compute_detection_error_cm(true_position_m: numpy.ndarray, detection: DetectedBlock | None) -> float | None:
    if detection is None:
        return None
    return round(
        float(numpy.hypot(detection.forward_m - true_position_m[0], detection.left_m - true_position_m[1]))
        * CENTIMETERS_PER_METER,
        3,
    )


def print_summary(rows: Sequence[BlockPerceptionRow]) -> None:
    named_rows = [row for row in rows if row.is_named_once]
    bounding_box_errors_cm = [row.bounding_box_error_cm for row in named_rows]
    detection_errors_cm = [row.detection_error_cm for row in named_rows if row.detection_error_cm is not None]
    correct_count = sum(row.is_in_box == row.is_reported_in_box for row in named_rows)
    print(
        f"[이름] 블록 {len(rows)}개 가운데 {len(named_rows)}개를 맞게 답함"
        f"({len(named_rows) / len(rows) * PERCENT:.0f}%)"
    )
    if bounding_box_errors_cm:
        median_cm, percentile_95_cm = numpy.percentile(bounding_box_errors_cm, [50, 95])
        print(f"[경계 상자] 중심이 실제 블록에서 {median_cm:.1f}cm(중앙값), 95%가 {percentile_95_cm:.1f}cm 이내")
    if detection_errors_cm:
        median_cm, percentile_95_cm = numpy.percentile(detection_errors_cm, [50, 95])
        print(
            f"[검출] 경계 상자와 짝지어 검출한 블록의 위치 오차는 {median_cm:.2f}cm(중앙값), "
            f"95%가 {percentile_95_cm:.2f}cm 이내({len(detection_errors_cm)}개)"
        )
    print(f"[상자] 블록이 상자 안에 있는지를 맞게 답한 것 {correct_count}/{len(named_rows)}")
    print(f"[시간] 요청 한 번에 걸린 시간 {numpy.median([row.planner_duration_s for row in rows]):.1f}초(중앙값)")


def main() -> None:
    parser = argparse.ArgumentParser(description="상위 모델이 이미지에서 블록을 얼마나 정확하게 알아보는지 평가한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout-count", type=int, default=DEFAULT_LAYOUT_COUNT)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    evaluation = PlannerPerceptionEvaluation(
        MultiBlockTableEnvironment(real_table, motors), LocalLanguageModel(arguments.model, arguments.address)
    )
    random_generator = numpy.random.default_rng(LAYOUT_SEED)
    rows: list[BlockPerceptionRow] = []
    for layout_number in range(1, arguments.layout_count + 1):
        rows.extend(
            evaluation.evaluate_layout(layout_number, sample_layout_with_blocks_in_box(real_table, random_generator))
        )
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print_summary(rows)
    if not any(row.is_named_once for row in rows):
        raise SystemExit("상위 모델이 블록을 하나도 맞게 답하지 못했습니다. 위에 출력된 내용을 확인해야 합니다.")


if __name__ == "__main__":
    main()
