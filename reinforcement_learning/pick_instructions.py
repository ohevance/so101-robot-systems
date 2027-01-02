"""세 계층을 평가할 때 쓰는 지시들. 지시마다 책상 위의 배치를 보고 정답(상자에 들어가야 할 블록들)을 정한다.

지시는 12개다. 블록의 색을 직접 말한 것, 블록 여러 개를 말한 것, 순서를 정한 것, 하나만 빼라고 한 것,
위치로 말한 것, 다른 물건에 비유해서 말한 것, 그리고 수행할 수 없는 것(책상에 없는 색)이 있다.
지시마다 배치 5개에서 평가한다. 지시의 문장은 평가했을 때 쓴 그대로 둔다. 공개한 결과 표에 그대로 기록되어 있기
때문이다. 종류의 이름(색, 여러 개, 순서, 제외, 위치, 비유, 할 수 없는 것)은 결과 표의 `kind` 열에 적힌다.
"""

from dataclasses import dataclass

import numpy
from multi_block_table_environment import BLOCKS, TableLayout, compute_distance_to_box_m, sample_layout
from real_table_environment import RealTable

RED_BLOCK, BLUE_BLOCK, PURPLE_BLOCK = range(len(BLOCKS))
ALL_BLOCKS = (RED_BLOCK, BLUE_BLOCK, PURPLE_BLOCK)
LAYOUTS_PER_INSTRUCTION = 5
LAYOUT_SEED = 20261230
# '가장 가까운 블록'이 분명하게 하나로 정해지도록, 상자까지의 거리가 블록끼리 이 값(m) 이상 차이 나는 배치만 쓴다.
MIN_DISTANCE_DIFFERENCE_M = 0.03
MAX_SAMPLING_ATTEMPTS = 1000

RULE_NEAREST_TO_BOX = "nearest"
RULE_FARTHEST_FROM_BOX = "farthest"


@dataclass(frozen=True)
class Instruction:
    """지시 하나. target_blocks가 정답이다. selection_rule이 있으면 정답을 배치에 따라 정한다.

    is_ordered가 참이면 target_blocks의 순서대로 넣어야 한다.
    """

    text: str
    kind: str
    target_blocks: tuple[int, ...] = ()
    selection_rule: str = ""
    is_ordered: bool = False


INSTRUCTIONS = (
    Instruction("빨간 블록을 상자에 넣어 줘.", "색", (RED_BLOCK,)),
    Instruction("파란 블록을 치워 줘.", "색", (BLUE_BLOCK,)),
    Instruction("보라색 블록만 상자에 담아 줘.", "색", (PURPLE_BLOCK,)),
    Instruction("빨간 것과 파란 것을 상자에 넣어 줘.", "여러 개", (RED_BLOCK, BLUE_BLOCK)),
    Instruction("책상 위의 블록을 모두 정리해 줘.", "여러 개", ALL_BLOCKS),
    Instruction("파란 블록을 먼저, 그다음 보라색 블록을 넣어 줘.", "순서", (BLUE_BLOCK, PURPLE_BLOCK), is_ordered=True),
    Instruction("빨간 블록만 빼고 모두 넣어 줘.", "제외", (BLUE_BLOCK, PURPLE_BLOCK)),
    Instruction("상자에서 가장 가까운 블록을 넣어 줘.", "위치", selection_rule=RULE_NEAREST_TO_BOX),
    Instruction("상자에서 가장 먼 블록을 넣어 줘.", "위치", selection_rule=RULE_FARTHEST_FROM_BOX),
    Instruction("소방차와 같은 색의 블록을 넣어 줘.", "비유", (RED_BLOCK,)),
    Instruction("맑은 하늘과 같은 색의 블록을 넣어 줘.", "비유", (BLUE_BLOCK,)),
    Instruction("초록 블록을 상자에 넣어 줘.", "할 수 없는 것"),
)


@dataclass(frozen=True)
class InstructionEpisode:
    """지시 하나를 배치 하나에서 평가하는 에피소드. target_blocks는 상자에 들어가야 할 블록의 번호다."""

    episode_number: int
    instruction: Instruction
    layout: TableLayout
    target_blocks: tuple[int, ...]


def compute_distances_to_box_m(real_table: RealTable, layout: TableLayout) -> numpy.ndarray:
    return numpy.array(
        [
            compute_distance_to_box_m(real_table, block_pose.forward_m, block_pose.left_m)
            for block_pose in layout.block_poses
        ]
    )


def sample_unambiguous_layout(real_table: RealTable, random_generator: numpy.random.Generator) -> TableLayout:
    """블록마다 상자까지의 거리가 충분히 다른 배치를 무작위로 고른다."""
    for _ in range(MAX_SAMPLING_ATTEMPTS):
        layout = sample_layout(real_table, random_generator)
        distances_m = numpy.sort(compute_distances_to_box_m(real_table, layout))
        if numpy.min(numpy.diff(distances_m)) >= MIN_DISTANCE_DIFFERENCE_M:
            return layout
    raise ValueError("블록마다 상자까지의 거리가 충분히 다른 배치를 찾지 못했습니다.")


def resolve_target_blocks(instruction: Instruction, distances_m: numpy.ndarray) -> tuple[int, ...]:
    if instruction.selection_rule == RULE_NEAREST_TO_BOX:
        return (int(numpy.argmin(distances_m)),)
    if instruction.selection_rule == RULE_FARTHEST_FROM_BOX:
        return (int(numpy.argmax(distances_m)),)
    return instruction.target_blocks


def make_instruction_episodes(
    real_table: RealTable, layouts_per_instruction: int = LAYOUTS_PER_INSTRUCTION
) -> list[InstructionEpisode]:
    random_generator = numpy.random.default_rng(LAYOUT_SEED)
    episodes = []
    for instruction in INSTRUCTIONS:
        for _ in range(layouts_per_instruction):
            layout = sample_unambiguous_layout(real_table, random_generator)
            target_blocks = resolve_target_blocks(instruction, compute_distances_to_box_m(real_table, layout))
            episodes.append(InstructionEpisode(len(episodes) + 1, instruction, layout, target_blocks))
    return episodes
