"""세 계층을 연결한다: 상위 모델(비전 언어 모델)의 계획 → 블록 검출과 정책(ACT + 강화학습) → 모터.

  사람의 지시
     ↓
  [상위 모델] 처음 이미지를 보고, 상자에 넣을 블록을 순서대로 답함(지시마다 한 번만) ─ 넣을 블록이 없으면 끝
     ↓ 블록마다의 경계 상자
  [검출] 이미지에서 블록을 모두 검출해서 경계 상자와 짝지음
     ↓ 상위 모델이 답한 순서대로 블록 하나씩
  ┌─ [검출] 새 이미지에서 그 블록의 위치(m)와 방향(rad) ─ 이미 상자 안에 있으면 다음 블록으로
  │     ↓
  └─ [정책] 집어서 상자 위에서 놓고, 처음 자세로 돌아감(블록마다 2번까지)

계층 사이의 인터페이스(무엇을 어떤 단위로 주고받는지)는 자료형 3개다: 계획(PickPlan), 검출한 블록(DetectedBlock),
집기 결과(PickResult). 한 계층을 다른 것으로 바꿔도 이 3개만 그대로 지키면 나머지 계층은 고칠 필요가 없다.

정책이 블록을 '놓았다'고 알려 줘도 그대로 믿지 않는다. 새 이미지에서 그 블록이 상자 안에 있는지 확인한다.
"""

from dataclasses import dataclass, field

import numpy
from block_detector import DetectedBlock
from local_language_model import ModelRequestError
from lower_layers import LowerLayers, PickResult
from vision_language_planner import PickPlan, Planner

MAX_PICKS_PER_BLOCK = 2

OUTCOME_ALL_PLACED = "계획한 블록을 모두 넣음"
OUTCOME_NOTHING_TO_PLACE = "넣을 블록이 없다고 함"
OUTCOME_BLOCKS_LEFT = "넣지 못한 블록이 남음"
OUTCOME_NO_PLAN = "위층의 답을 쓸 수 없음"


@dataclass(frozen=True)
class BlockPickRecord:
    """계획에 있는 블록 하나를 한 번 집은 기록. is_detected_in_box는 집은 뒤에 찍은 이미지에서 확인한 값이다."""

    block_name: str
    detection: DetectedBlock
    result: PickResult
    is_detected_in_box: bool


@dataclass
class ExecutionRecord:
    """지시 하나를 처음부터 끝까지 수행한 기록. 상위 모델에게서 쓸 수 있는 계획을 받지 못했으면 plan이 None이다."""

    instruction: str
    plan: PickPlan | None = None
    pick_records: list[BlockPickRecord] = field(default_factory=list)
    outcome: str = OUTCOME_NO_PLAN


class ExecutionListener:
    """세 계층이 지시를 수행하는 동안 단계마다 호출된다. 여기에 있는 메서드는 아무 일도 하지 않는다.

    평가 기록이나 영상이 필요할 때, 필요한 메서드만 다시 정의해서 쓴다.
    """

    def handle_plan(self, image: numpy.ndarray, plan: PickPlan) -> None:
        """상위 모델이 본 이미지와, 그 이미지를 보고 세운 계획을 받는다."""

    def handle_block_selection(self, block_name: str, detection: DetectedBlock | None) -> None:
        """이제 집으러 갈 블록을 받는다. 그 블록이 이미지에 없으면 detection이 None이고, 팔은 움직이지 않는다."""

    def handle_step(self, lower_layers: LowerLayers) -> None:
        """팔이 한 스텝 움직일 때마다 호출된다."""

    def handle_pick_result(self, pick_record: BlockPickRecord) -> None:
        """블록을 한 번 집고 처음 자세로 돌아온 뒤에, 그 결과를 받는다."""


def describe_outcome(planned_count: int, placed_count: int) -> str:
    if planned_count == 0:
        return OUTCOME_NOTHING_TO_PLACE
    if placed_count < planned_count:
        return OUTCOME_BLOCKS_LEFT
    return OUTCOME_ALL_PLACED


class ThreeLayerSystem:
    """상위 모델이 세운 계획을 받아서, 블록을 하나씩 하위 계층에 맡긴다."""

    def __init__(self, planner: Planner, lower_layers: LowerLayers, listener: ExecutionListener) -> None:
        self.planner = planner
        self.lower_layers = lower_layers
        self.listener = listener

    def execute(self, instruction: str) -> ExecutionRecord:
        """지시 하나를 끝까지 수행한다."""
        record = ExecutionRecord(instruction)
        image = self.lower_layers.capture_image()
        try:
            plan = self.planner.plan(instruction, image)
        except ModelRequestError:
            return record
        record.plan = plan
        self.listener.handle_plan(image, plan)
        bounding_boxes_px = [visible_block.bounding_box_px for visible_block in plan.visible_blocks]
        detections = self.lower_layers.detector.match_blocks_to_bounding_boxes(image, bounding_boxes_px)
        placed_count = 0
        for planned_block in plan.blocks_to_place:
            detection = detections[plan.visible_blocks.index(planned_block)]
            placed_count += self.place_block(planned_block.name, detection, record)
        record.outcome = describe_outcome(len(plan.blocks_to_place), placed_count)
        return record

    def place_block(self, block_name: str, first_detection: DetectedBlock | None, record: ExecutionRecord) -> bool:
        """그 블록이 상자 안에서 검출될 때까지 집는다(MAX_PICKS_PER_BLOCK번까지).

        앞의 블록을 옮기는 동안 이 블록이 밀렸을 수 있어서, 집기 전에 이미지를 새로 찍어 위치를 다시 확인한다.
        """
        lower_layers = self.lower_layers
        detection = lower_layers.locate_block(first_detection)
        for _ in range(MAX_PICKS_PER_BLOCK):
            if lower_layers.is_in_box(detection):
                return True
            self.listener.handle_block_selection(block_name, detection)
            if detection is None:
                return False
            pick_result = lower_layers.pick(detection, self.listener.handle_step)
            lower_layers.return_to_start(self.listener.handle_step)
            detection_after_pick = lower_layers.locate_block(detection)
            pick_record = BlockPickRecord(
                block_name, detection, pick_result, lower_layers.is_in_box(detection_after_pick)
            )
            record.pick_records.append(pick_record)
            self.listener.handle_pick_result(pick_record)
            detection = detection_after_pick
        return lower_layers.is_in_box(detection)
