"""세 계층을 지시 60개로 평가한다. 계층마다 따로도 평가해서, 실패의 원인이 어느 계층에 있는지 구분한다.

상위 모델 자리에는 두 가지 가운데 하나를 쓴다(--planner).
- model: 이 PC에서 실행하는 공개 모델이 이미지를 보고 계획을 세운다.
- answer: 모델 대신 정답으로 계획을 만든다. 하위 계층만 따로 평가할 때 쓴다.
실행 기록(three_layers.jsonl)에 남긴 계획은 RecordedPlanner로 다시 쓸 수 있다. 영상을 만들 때 쓴다.

지시 하나의 수행이 끝나면, 시뮬레이터가 알고 있는 실제 값으로 다음 4가지를 확인한다.
- 이해: 팔이 집으러 간 블록이 지시한 블록과 정확히 같은가(같은 블록을 다시 집으러 간 것은 한 번으로 센다).
  순서를 정한 지시는 순서도 같아야 한다.
- 검출: 집으러 가기 전에 검출한 위치와 실제 위치 사이의 거리.
- 실행: 집으러 간 횟수마다, 그 블록이 상자에 들어갔는가.
- 전체: 상자 안에 있는 블록이 지시한 블록과 정확히 같은가. 다른 블록이 들어가 있으면 실패다.

실행: python evaluate_three_layer_system.py --scene <장면 json> --motors <모터 json> [--imitation <act.pt>]
          [--policy <보정 또는 정책의 .pt>] --planner model --address <Ollama의 주소> --output <폴더>
"""

import argparse
import csv
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy
from action_chunk_queue import ActionChunkQueue
from block_detector import DetectedBlock, build_overhead_camera
from local_language_model import DEFAULT_MODEL, LocalLanguageModel, ModelRequestError
from lower_layers import LowerLayers
from motors_of_the_so101 import load_the_motors
from multi_block_table_environment import (
    BLOCKS,
    OVERHEAD_IMAGE_HEIGHT_PX,
    OVERHEAD_IMAGE_WIDTH_PX,
    MultiBlockTableEnvironment,
)
from normalized_policy import load_policy
from pick_instructions import LAYOUTS_PER_INSTRUCTION, InstructionEpisode, make_instruction_episodes
from real_table_environment import EvaluatedPolicy, build_real_table, load_scene
from residual_action import ImitationWithResidual
from so101_table_scene import SIDE_OF_THE_BLOCK
from three_layer_system import BlockPickRecord, ExecutionListener, ExecutionRecord, ThreeLayerSystem
from vision_language_planner import PickPlan, Planner, VisibleBlock, VisionLanguagePlanner, find_placeable_block

PLANNER_MODEL = "model"
PLANNER_ORACLE = "answer"
PLANNER_RECORDED = "recorded"
# 합격 기준. 언어 모델로 평가를 실행하기 전에 정했다.
MIN_UNDERSTOOD_RATE = 0.90
MIN_COMPLETED_RATE = 0.80
MAX_DETECTION_ERROR_M = 0.005
MIN_DETECTED_RATE = 0.95
ORACLE_BOUNDING_BOX_HALF_SIZE_PX = 26.0
MILLIMETERS_PER_METER = 1000.0
PERCENT = 100.0
INSTRUCTION_RESULTS_CSV_NAME = "three_layers.csv"
PICK_RESULTS_CSV_NAME = "three_layers_picks.csv"
EXECUTION_LOG_NAME = "three_layers.jsonl"


@dataclass(frozen=True)
class InstructionResultRow:
    """지시 하나를 수행한 결과(결과 표의 한 행)."""

    episode_number: int
    instruction: str
    kind: str
    target_blocks: str
    selected_blocks: str
    blocks_in_box: str
    is_understood: bool
    is_completed: bool
    pick_count: int
    outcome: str
    planner_duration_s: float


@dataclass(frozen=True)
class PickResultRow:
    """블록을 집으러 간 시도 하나(결과 표의 한 행).

    이미지에서 블록을 검출하지 못했으면 detection_error_mm가 비어 있다. block은 검출한 위치에 실제로 있던 블록이다.
    """

    episode_number: int
    pick_number: int
    block: str
    detection_error_mm: float | None
    pick_outcome: str
    is_in_box: bool
    duration_s: float


class OraclePlanner:
    """정답인 블록을 순서대로 담은 계획을 만든다. 하위 계층만 평가할 때 상위 모델 대신 쓴다."""

    def __init__(self, environment: MultiBlockTableEnvironment, target_blocks: Sequence[int]) -> None:
        self.environment = environment
        self.target_blocks = target_blocks
        self.camera = build_overhead_camera(environment.model, OVERHEAD_IMAGE_WIDTH_PX, OVERHEAD_IMAGE_HEIGHT_PX)

    def plan(self, _instruction: str, _image: numpy.ndarray) -> PickPlan:
        visible_blocks = []
        for block_index, block_definition in enumerate(BLOCKS):
            visible_blocks.append(
                VisibleBlock(block_definition.label, self.make_bounding_box_around(block_index), is_in_box=False)
            )
        return PickPlan(
            visible_blocks, "정답", [visible_blocks[block_index] for block_index in self.target_blocks], 0.0
        )

    def make_bounding_box_around(self, block_index: int) -> tuple[float, float, float, float]:
        top_face_center_m = self.environment.get_block_position(block_index) + numpy.array(
            [0.0, 0.0, SIDE_OF_THE_BLOCK / 2]
        )
        column_px, row_px = self.camera.project_point_to_pixel(top_face_center_m)
        half_size_px = ORACLE_BOUNDING_BOX_HALF_SIZE_PX
        return column_px - half_size_px, row_px - half_size_px, column_px + half_size_px, row_px + half_size_px


class RecordedPlanner:
    """평가할 때 상위 모델이 답한 계획을 그대로 돌려준다. 언어 모델 없이 같은 에피소드를 다시 실행할 때 쓴다."""

    def __init__(self, recorded_plans: dict[int, PickPlan], episode_number: int) -> None:
        self.recorded_plans = recorded_plans
        self.episode_number = episode_number

    def plan(self, _instruction: str, _image: numpy.ndarray) -> PickPlan:
        if self.episode_number not in self.recorded_plans:
            raise ModelRequestError(f"실행 기록에 {self.episode_number}번 에피소드의 계획이 없습니다.")
        return self.recorded_plans[self.episode_number]


def load_lower_policy(imitation_path: Path | None, policy_path: Path | None, device: str) -> EvaluatedPolicy:
    """하위 계층이 쓸 정책을 불러온다.

    imitation_path만 주면 ACT만 쓰고, 둘 다 주면 ACT의 출력에 강화학습으로 학습한 보정을 더한다.
    policy_path만 주면 강화학습만으로 학습한 정책을 쓴다.
    """
    action_chunk_queue = None
    if imitation_path is not None:
        # LeRobot은 ACT를 쓸 때만 불러온다. 강화학습만으로 학습한 정책은 LeRobot이 없어도 실행할 수 있다.
        from act_imitation_policy import load_imitation_policy

        action_chunk_queue = ActionChunkQueue(load_imitation_policy(imitation_path, device), 1)
    residual_policy = None
    if policy_path is not None:
        residual_policy, _ = load_policy(policy_path)
    return ImitationWithResidual(action_chunk_queue, residual_policy, 1)


@dataclass
class BlockSelection:
    """블록을 집으러 간 시도 하나와, 그때 시뮬레이터가 알고 있던 실제 값.

    이미지에서 블록을 검출하지 못했으면 block_index와 detection_error_mm가 None이다.
    """

    block_index: int | None
    detection_error_mm: float | None
    pick_record: BlockPickRecord | None = None


class GroundTruthListener(ExecutionListener):
    """블록을 집으러 갈 때마다, 검출한 위치에서 가장 가까운 실제 블록과 그 블록까지의 거리를 기록한다.

    이 값은 평가에만 쓰고, 어느 계층에도 알려 주지 않는다.
    """

    def __init__(self, environment: MultiBlockTableEnvironment) -> None:
        self.environment = environment
        self.selections: list[BlockSelection] = []

    def handle_block_selection(self, block_name: str, detection: DetectedBlock | None) -> None:
        del block_name
        if detection is None:
            self.selections.append(BlockSelection(None, None))
            return
        detected_position_m = numpy.array([detection.forward_m, detection.left_m])
        distances_m = []
        for block_index in range(len(BLOCKS)):
            distances_m.append(
                float(numpy.linalg.norm(self.environment.get_block_position(block_index)[:2] - detected_position_m))
            )
        nearest_block_index = int(numpy.argmin(distances_m))
        self.selections.append(
            BlockSelection(nearest_block_index, distances_m[nearest_block_index] * MILLIMETERS_PER_METER)
        )

    def handle_pick_result(self, pick_record: BlockPickRecord) -> None:
        self.selections[-1].pick_record = pick_record


class ThreeLayerEvaluation:
    """지시를 하나씩 수행시키고, 그 결과를 시뮬레이터가 알고 있는 실제 값과 비교한다."""

    def __init__(
        self, environment: MultiBlockTableEnvironment, policy: EvaluatedPolicy, model: LocalLanguageModel | None
    ) -> None:
        self.environment = environment
        self.policy = policy
        self.model = model
        self.renderer = mujoco.Renderer(
            environment.model, height=OVERHEAD_IMAGE_HEIGHT_PX, width=OVERHEAD_IMAGE_WIDTH_PX
        )
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.pick_rows: list[PickResultRow] = []

    def make_planner(self, episode: InstructionEpisode) -> Planner:
        if self.model is None:
            return OraclePlanner(self.environment, episode.target_blocks)
        return VisionLanguagePlanner(self.model)

    def evaluate_episode(self, episode: InstructionEpisode) -> tuple[InstructionResultRow, ExecutionRecord]:
        environment = self.environment
        environment.reset_to_layout(episode.layout)
        ground_truth = GroundTruthListener(environment)
        system = ThreeLayerSystem(
            self.make_planner(episode), LowerLayers(environment, self.policy, self.renderer), ground_truth
        )
        record = system.execute(episode.instruction.text)
        self.record_picks(episode, ground_truth.selections)
        selected_blocks = [selection.block_index for selection in ground_truth.selections]
        blocks_in_box = tuple(
            block_index for block_index in range(len(BLOCKS)) if environment.is_block_settled_in_box(block_index)
        )
        row = InstructionResultRow(
            episode_number=episode.episode_number,
            instruction=episode.instruction.text,
            kind=episode.instruction.kind,
            target_blocks=format_block_names(episode.target_blocks),
            selected_blocks=format_block_names(selected_blocks),
            blocks_in_box=format_block_names(blocks_in_box),
            is_understood=is_understood(episode, selected_blocks) and record.plan is not None,
            is_completed=sorted(blocks_in_box) == sorted(episode.target_blocks) and record.plan is not None,
            pick_count=len(record.pick_records),
            outcome=record.outcome,
            planner_duration_s=get_planner_duration_s(record),
        )
        return row, record

    def record_picks(self, episode: InstructionEpisode, selections: Sequence[BlockSelection]) -> None:
        for index, selection in enumerate(selections):
            if selection.block_index is None or selection.pick_record is None:
                self.pick_rows.append(make_undetected_pick_row(episode.episode_number, index + 1))
                continue
            # 같은 블록을 나중에 다시 집으러 갔다면, 이번 시도에서는 상자에 들어가지 않은 것이다.
            was_selected_again = selection.block_index in [
                later_selection.block_index for later_selection in selections[index + 1 :]
            ]
            self.pick_rows.append(
                PickResultRow(
                    episode_number=episode.episode_number,
                    pick_number=index + 1,
                    block=BLOCKS[selection.block_index].label,
                    detection_error_mm=round(selection.detection_error_mm, 2),
                    pick_outcome=selection.pick_record.result.outcome,
                    is_in_box=self.environment.is_block_settled_in_box(selection.block_index)
                    and not was_selected_again,
                    duration_s=selection.pick_record.result.duration_s,
                )
            )


def make_undetected_pick_row(episode_number: int, pick_number: int) -> PickResultRow:
    """이미지에서 블록을 검출하지 못해서 팔이 움직이지 않은 시도의 행을 만든다."""
    return PickResultRow(
        episode_number=episode_number,
        pick_number=pick_number,
        block="",
        detection_error_mm=None,
        pick_outcome="블록을 찾지 못함",
        is_in_box=False,
        duration_s=0.0,
    )


def get_planner_duration_s(record: ExecutionRecord) -> float:
    if record.plan is None:
        return 0.0
    return record.plan.duration_s


def format_percent(rate: float) -> str:
    return f"{rate * PERCENT:.0f}%"


def format_block_names(block_indices: Sequence[int | None]) -> str:
    block_names = []
    for block_index in block_indices:
        color_name = "(없음)"
        if block_index is not None:
            color_name = BLOCKS[block_index].label.split()[0]
        block_names.append(color_name)
    return " ".join(block_names)


def is_understood(episode: InstructionEpisode, selected_blocks: list[int | None]) -> bool:
    """지시한 블록만, 빠짐없이 집으러 갔는지 확인한다. 같은 블록을 다시 집으러 간 것은 한 번으로 센다."""
    first_selections = list(dict.fromkeys(selected_blocks))
    if episode.instruction.is_ordered:
        return first_selections == list(episode.target_blocks)
    return set(first_selections) == set(episode.target_blocks)


def save_rows_as_csv(rows: Sequence[object], path: Path) -> None:
    row_dictionaries = [asdict(row) for row in rows]
    if not row_dictionaries:
        return
    with path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=list(row_dictionaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(row_dictionaries)


def format_execution_log_line(row: InstructionResultRow, record: ExecutionRecord) -> str:
    """지시 하나의 기록을 JSON 한 줄로 만든다: 결과 표의 행, 상위 모델이 세운 계획, 집으러 간 시도마다의 결과."""
    log_entry = {**asdict(row), "pick_records": [asdict(pick_record) for pick_record in record.pick_records]}
    if record.plan is not None:
        log_entry["reason"] = record.plan.reason
        log_entry["visible_blocks"] = [asdict(block) for block in record.plan.visible_blocks]
        log_entry["blocks_to_place"] = [block.name for block in record.plan.blocks_to_place]
    return json.dumps(log_entry, ensure_ascii=False)


def load_recorded_plans(execution_log_path: Path) -> dict[int, PickPlan]:
    """실행 기록(three_layers.jsonl)에서 에피소드마다의 계획을 읽는다. 계획을 받지 못한 에피소드는 넣지 않는다."""
    recorded_plans = {}
    for line in execution_log_path.read_text(encoding="utf-8").splitlines():
        log_entry = json.loads(line)
        if "blocks_to_place" in log_entry:
            recorded_plans[int(log_entry["episode_number"])] = parse_recorded_plan(log_entry)
    return recorded_plans


def parse_recorded_plan(log_entry: dict[str, object]) -> PickPlan:
    visible_blocks = []
    for recorded_block in log_entry["visible_blocks"]:
        left_px, top_px, right_px, bottom_px = recorded_block["bounding_box_px"]
        visible_blocks.append(
            VisibleBlock(
                str(recorded_block["name"]),
                (float(left_px), float(top_px), float(right_px), float(bottom_px)),
                is_in_box=bool(recorded_block["is_in_box"]),
            )
        )
    blocks_to_place = []
    for name in log_entry["blocks_to_place"]:
        blocks_to_place.append(find_placeable_block(str(name), visible_blocks))
    return PickPlan(visible_blocks, str(log_entry["reason"]), blocks_to_place, float(log_entry["planner_duration_s"]))


def format_verdict(*, meets_criterion: bool) -> str:
    if meets_criterion:
        return "통과"
    return "기준에 못 미침"


def print_summary(rows: list[InstructionResultRow], pick_rows: list[PickResultRow]) -> None:
    understood_rate = sum(row.is_understood for row in rows) / len(rows)
    completed_rate = sum(row.is_completed for row in rows) / len(rows)
    detection_errors_mm = [
        pick_row.detection_error_mm for pick_row in pick_rows if pick_row.detection_error_mm is not None
    ]
    max_error_mm = MAX_DETECTION_ERROR_M * MILLIMETERS_PER_METER
    detected_rate = sum(detection_error_mm <= max_error_mm for detection_error_mm in detection_errors_mm) / max(
        len(pick_rows), 1
    )
    placed_rate = sum(pick_row.is_in_box for pick_row in pick_rows) / max(len(pick_rows), 1)
    verdict = format_verdict(meets_criterion=understood_rate >= MIN_UNDERSTOOD_RATE)
    print(f"[이해] {format_percent(understood_rate)}(기준 {format_percent(MIN_UNDERSTOOD_RATE)}) | {verdict}")
    verdict = format_verdict(meets_criterion=detected_rate >= MIN_DETECTED_RATE)
    print(
        f"[검출] 오차 {max_error_mm:.0f}mm 이내 {format_percent(detected_rate)}"
        f"(기준 {format_percent(MIN_DETECTED_RATE)}) | {verdict}"
    )
    print(f"[실행] 집으러 간 {len(pick_rows)}번 가운데 블록을 상자에 넣은 비율 {format_percent(placed_rate)}")
    verdict = format_verdict(meets_criterion=completed_rate >= MIN_COMPLETED_RATE)
    print(f"[전체] {format_percent(completed_rate)}(기준 {format_percent(MIN_COMPLETED_RATE)}) | {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="세 계층을 지시 60개로 평가한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--imitation", type=Path, default=None, help="ACT의 파일(act.pt)")
    parser.add_argument("--policy", type=Path, default=None, help="보정 또는 강화학습만으로 학습한 정책의 파일")
    parser.add_argument("--planner", choices=(PLANNER_MODEL, PLANNER_ORACLE), default=PLANNER_MODEL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", default="")
    parser.add_argument(
        "--layouts-per-instruction", type=int, default=LAYOUTS_PER_INSTRUCTION, help="지시마다 평가할 배치의 수"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    model = None
    if arguments.planner == PLANNER_MODEL:
        model = LocalLanguageModel(arguments.model, arguments.address)
    policy = load_lower_policy(arguments.imitation, arguments.policy, arguments.device)
    evaluation = ThreeLayerEvaluation(MultiBlockTableEnvironment(real_table, motors), policy, model)
    episodes = make_instruction_episodes(real_table, arguments.layouts_per_instruction)
    rows = []
    start_time_s = time.monotonic()
    with (arguments.output / EXECUTION_LOG_NAME).open("w", encoding="utf-8") as log_file:
        for episode in episodes:
            row, record = evaluation.evaluate_episode(episode)
            rows.append(row)
            log_file.write(format_execution_log_line(row, record) + "\n")
            verdict = format_verdict(meets_criterion=row.is_completed)
            selected_text = f"집으러 간 블록: {row.selected_blocks} | 상자: {row.blocks_in_box}"
            progress_text = f"{row.instruction} | {selected_text} | {verdict}"
            print(
                f"  {row.episode_number:2d}/{len(episodes)} {time.monotonic() - start_time_s:5.0f}초 | {progress_text}",
                flush=True,
            )
    save_rows_as_csv(rows, arguments.output / INSTRUCTION_RESULTS_CSV_NAME)
    save_rows_as_csv(evaluation.pick_rows, arguments.output / PICK_RESULTS_CSV_NAME)
    print_summary(rows, evaluation.pick_rows)


if __name__ == "__main__":
    main()
