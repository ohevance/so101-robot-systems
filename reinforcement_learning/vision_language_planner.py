"""상위 모델: 책상을 위에서 찍은 이미지 한 장과 사람의 지시를 받아서, 어느 블록을 어떤 순서로 상자에 넣을지 정한다.

이 PC에서 실행하는 공개 모델(비전 언어 모델, VLM)에게 요청한다. 모델은 미리 정한 JSON 스키마에 맞춰 답한다.
먼저 이미지에 보이는 블록을 모두 경계 상자로 표시하게 하고, 그다음 지시가 어느 블록을 말하는지 쓰게 하고,
마지막에 상자에 넣을 블록을 고르게 한다. 고르는 것부터 시키면 이유를 따져 보지 않고 고르기 때문이다.

지시마다 한 번만 요청한다. 처음에는 블록 하나를 옮길 때마다 새 이미지를 보내서 다시 요청했다. 그랬더니 지시한 블록을
넣은 뒤에도 멈추지 않고 다른 블록까지 넣었다(지시 60개 가운데 21개를 잘못 수행했고, 그 가운데 18개가 이 문제였다).
'가장 먼 블록'을 넣고 나면 남은 블록 가운데 가장 먼 블록을 또 골랐다. 처음에 고른 블록은 거의 다 맞았다.
"""

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy
from local_language_model import Message, ModelRequestError, make_image_message
from PIL import Image

COORDINATE_SCALE = 1000.0
BOUNDING_BOX_COORDINATE_COUNT = 4
MAX_REQUESTS_PER_PLAN = 3
MAX_BLOCKS_TO_PLACE = 10

# 모델에게 보내는 글(아래의 프롬프트 2개와, 답을 쓸 수 없을 때 돌려주는 문장)은 평가했을 때 쓴 그대로 둔다.
# 공개한 기록에 남아 있는 대화와 같아야 하기 때문이다.
PLANNER_SYSTEM_PROMPT = """\
당신은 로봇 팔의 계획을 맡습니다. 책상을 위에서 내려다본 사진 한 장과 사람의 부탁을 받고, 어느 블록을 어떤 차례로 상자에
넣을지 정합니다. 계획은 지금 한 번만 세웁니다. 팔은 당신이 적은 블록을 차례대로 모두 넣고, 적지 않은 블록은 건드리지
않습니다.

[사진]
- 책상 위에 한 변 3cm의 색 블록이 몇 개 있습니다. 테두리가 초록색인 검은 상자가 하나 있습니다. 노란 것은 로봇 팔입니다.
- 사진의 위쪽이 팔의 앞쪽입니다.

[답]
- blocks: 사진에 보이는 블록을 하나도 빠짐없이 적습니다. name은 '빨간 블록'처럼 색으로 부르고, box_2d는 그 블록을 둘러싼
  네모 [왼쪽, 위, 오른쪽, 아래]입니다. 사진의 왼쪽 위가 (0, 0), 오른쪽 아래가 (1000, 1000)입니다.
  is_in_the_box는 그 블록이 이미 상자 안에 있는가입니다.
- reason: 부탁이 어느 블록을 말하는지 한두 문장으로 적습니다.
- blocks_to_put: 상자에 넣을 블록의 이름을, blocks에 적은 그대로, 넣을 차례대로 적습니다. 없으면 빈 목록입니다.

[지킬 것]
- 부탁에 없는 블록은 적지 않습니다. 부탁한 블록이 사진에 없으면 다른 블록으로 대신하지 말고 빈 목록으로 답합니다.
- 이미 상자 안에 있는 블록은 적지 않습니다.
- '가장 가까운 블록', '가장 먼 블록'처럼 하나를 말한 부탁이면 하나만 적습니다."""

PLANNER_USER_PROMPT = """\
[부탁]
{request}

사진은 지금의 책상입니다. 상자에 넣을 블록과 차례를 정하세요."""

PLAN_SCHEMA: Message = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "box_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": BOUNDING_BOX_COORDINATE_COUNT,
                        "maxItems": BOUNDING_BOX_COORDINATE_COUNT,
                    },
                    "is_in_the_box": {"type": "boolean"},
                },
                "required": ["name", "box_2d", "is_in_the_box"],
            },
        },
        "reason": {"type": "string"},
        "blocks_to_put": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_BLOCKS_TO_PLACE},
    },
    "required": ["blocks", "reason", "blocks_to_put"],
}


class InvalidPlanError(Exception):
    """모델의 답을 받았지만, 그 답을 계획으로 쓸 수 없다."""


@dataclass(frozen=True)
class VisibleBlock:
    """모델이 이미지에서 보았다고 답한 블록 하나. bounding_box_px는 경계 상자의 왼쪽, 위, 오른쪽, 아래(픽셀)다."""

    name: str
    bounding_box_px: tuple[float, float, float, float]
    is_in_box: bool


@dataclass(frozen=True)
class PickPlan:
    """지시 하나에 대한 계획.

    visible_blocks는 이미지에 보이는 블록 모두다.
    blocks_to_place는 그 가운데 상자에 넣을 블록을, 넣을 순서대로 담은 것이다.
    """

    visible_blocks: list[VisibleBlock]
    reason: str
    blocks_to_place: list[VisibleBlock]
    duration_s: float


class VisionLanguageModel(Protocol):
    """이미지를 보고 JSON 스키마에 맞춰 답하는 모델. 테스트에서는 미리 적어 둔 답을 돌려주는 것으로 바꿔서 쓴다."""

    def generate_structured_reply(
        self, messages: Sequence[Message], schema: Message
    ) -> tuple[dict[str, object], float]: ...


class Planner(Protocol):
    """상위 모델의 역할. 어느 블록을 넣을지만 정하고, 어떻게 집을지는 정하지 않는다."""

    def plan(self, instruction: str, image: numpy.ndarray) -> PickPlan: ...


def encode_png(image: numpy.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def convert_bounding_box_to_pixels(
    coordinates: object, width_px: int, height_px: int
) -> tuple[float, float, float, float]:
    """0에서 1000까지의 좌표로 답한 경계 상자를 픽셀로 바꾼다. 왼쪽과 오른쪽, 위와 아래가 뒤바뀐 답은 바로잡는다."""
    if not isinstance(coordinates, list) or len(coordinates) != BOUNDING_BOX_COORDINATE_COUNT:
        raise InvalidPlanError(f"box_2d는 숫자 넷이어야 합니다: {coordinates!r}")
    coordinate_values = [float(item) for item in coordinates]
    x_coordinates = sorted((coordinate_values[0], coordinate_values[2]))
    y_coordinates = sorted((coordinate_values[1], coordinate_values[3]))
    x_scale, y_scale = width_px / COORDINATE_SCALE, height_px / COORDINATE_SCALE
    return (
        x_coordinates[0] * x_scale,
        y_coordinates[0] * y_scale,
        x_coordinates[1] * x_scale,
        y_coordinates[1] * y_scale,
    )


def parse_plan(reply: dict[str, object], width_px: int, height_px: int, duration_s: float) -> PickPlan:
    """모델의 답을 계획으로 바꾼다.

    넣겠다고 답한 블록이 보이는 블록의 목록에 없거나 이미 상자 안에 있다고 답한 블록이면, 쓸 수 없는 답으로 처리한다.
    """
    visible_blocks = []
    for item in reply["blocks"]:
        bounding_box_px = convert_bounding_box_to_pixels(item["box_2d"], width_px, height_px)
        visible_blocks.append(VisibleBlock(str(item["name"]).strip(), bounding_box_px, bool(item["is_in_the_box"])))
    blocks_to_place = []
    for name in dict.fromkeys(str(item).strip() for item in reply["blocks_to_put"]):
        blocks_to_place.append(find_placeable_block(name, visible_blocks))
    return PickPlan(visible_blocks, str(reply["reason"]).strip(), blocks_to_place, duration_s)


def find_placeable_block(name: str, visible_blocks: Sequence[VisibleBlock]) -> VisibleBlock:
    matching_blocks = [block for block in visible_blocks if block.name == name]
    if not matching_blocks:
        visible_names = ", ".join(block.name for block in visible_blocks)
        raise InvalidPlanError(f"blocks_to_put의 '{name}'이 blocks에 없습니다. {visible_names} 가운데서 고르세요.")
    if matching_blocks[0].is_in_box:
        raise InvalidPlanError(f"'{name}'은 이미 상자 안에 있다고 적었습니다. blocks_to_put에서 빼세요.")
    return matching_blocks[0]


class VisionLanguagePlanner:
    """비전 언어 모델에게 계획을 요청한다. 쓸 수 없는 답이 오면 이유를 알려 주고 다시 요청한다."""

    def __init__(self, model: VisionLanguageModel) -> None:
        self.model = model
        self.rejected_reply_count = 0

    def plan(self, instruction: str, image: numpy.ndarray) -> PickPlan:
        height_px, width_px = image.shape[:2]
        user_prompt = PLANNER_USER_PROMPT.format(request=instruction)
        messages: list[Message] = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            make_image_message(user_prompt, encode_png(image)),
        ]
        total_duration_s = 0.0
        rejection_reason = ""
        for _ in range(MAX_REQUESTS_PER_PLAN):
            reply, duration_s = self.model.generate_structured_reply(messages, PLAN_SCHEMA)
            total_duration_s += duration_s
            try:
                return parse_plan(reply, width_px, height_px, round(total_duration_s, 1))
            except (KeyError, TypeError, ValueError, InvalidPlanError) as error:
                self.rejected_reply_count += 1
                rejection_reason = str(error)
                messages = [*messages, {"role": "assistant", "content": str(reply)}]
                messages.append(
                    {"role": "user", "content": f"그 답은 쓸 수 없습니다. {rejection_reason} 다시 답하세요."}
                )
        error_message = f"{MAX_REQUESTS_PER_PLAN}번 요청했지만 쓸 수 있는 답을 받지 못했습니다: {rejection_reason}"
        raise ModelRequestError(error_message)
