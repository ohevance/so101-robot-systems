"""세 계층이 지시 3개를 수행하는 과정을, 설명이 들어간 영상으로 만든다.

화면의 왼쪽은 위쪽 카메라의 이미지다. 처음에는 상위 모델이 답한 경계 상자와 블록의 이름을 그 위에 그린다.
상자에 넣겠다고 답한 블록은 초록색으로 그리고, 넣을 순서를 번호로 붙인다. 그다음부터는 검출할 때 새로 찍은 이미지를
보여 주고, 이제 집을 블록이나 방금 집은 블록에 원을 그린다.
화면의 오른쪽은 그 동작을 하는 팔이다. 아래쪽에는 계층마다 지금 하는 일과 값을 글로 보여 준다.
보여 주는 지시는 3개다: 순서를 정한 것, 하나만 빼라고 한 것, 수행할 수 없는 것. 평가에 쓴 지시 가운데 종류마다 첫 번째
배치를 쓴다.
--planner recorded를 주면 언어 모델에게 묻지 않고, 평가할 때 상위 모델이 답한 계획을 다시 쓴다. 그 계획은 결과 표와
같은 폴더의 실행 기록(three_layers.jsonl)에서 읽는다.

실행: python render_three_layer_video.py --scene <장면 json> --motors <모터 json> [--imitation <act.pt>]
          [--policy <.pt>] --planner model --address <Ollama의 주소> --results-table <three_layers.csv>
          --output <영상 파일>
      python render_three_layer_video.py --scene <장면 json> --motors <모터 json> [--policy <.pt>]
          --planner recorded --results-table <three_layers.csv> --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import numpy
from block_detector import BoundingBox, DetectedBlock
from episode_video_panels import GRID_STEPS_PER_FRAME, TableRenderer, compute_frame_duration_s
from evaluate_three_layer_system import (
    EXECUTION_LOG_NAME,
    MAX_DETECTION_ERROR_M,
    MILLIMETERS_PER_METER,
    MIN_COMPLETED_RATE,
    MIN_DETECTED_RATE,
    MIN_UNDERSTOOD_RATE,
    PICK_RESULTS_CSV_NAME,
    PLANNER_MODEL,
    PLANNER_ORACLE,
    PLANNER_RECORDED,
    RecordedPlanner,
    ThreeLayerEvaluation,
    load_lower_policy,
    load_recorded_plans,
)
from explained_video import (
    BLUE,
    DARK,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    lines_that_fit,
    regular_font,
)
from local_language_model import DEFAULT_MODEL, LocalLanguageModel
from lower_layers import LowerLayers
from motors_of_the_so101 import load_the_motors
from multi_block_table_environment import MultiBlockTableEnvironment
from pick_instructions import InstructionEpisode, make_instruction_episodes
from PIL import Image, ImageDraw
from real_table_environment import build_real_table, load_scene
from three_layer_system import BlockPickRecord, ExecutionListener, ThreeLayerSystem
from vision_language_planner import PickPlan, Planner

SHOWN_INSTRUCTION_KINDS = ("순서", "제외", "할 수 없는 것")
IMAGE_WIDTH_PX = 640
IMAGE_HEIGHT_PX = 480
IMAGE_TOP_PX = 60
LABEL_LEFT_PX = 12
LABEL_WIDTH_PX = 110
TEXT_LEFT_PX = 136
TEXT_TOP_PX = IMAGE_TOP_PX + IMAGE_HEIGHT_PX + 10
TEXT_LINE_HEIGHT_PX = 42
# 결과를 적는 이름표. 가장 긴 글(474픽셀)이 들어가는 너비다.
RESULT_LABEL_BOX_PX = (
    IMAGE_WIDTH_PX + 50,
    IMAGE_TOP_PX + 400,
    WIDTH_OF_THE_VIDEO - 50,
    IMAGE_TOP_PX + 456,
)
NAME_FONT_SIZE = 18
NAME_GAP_PX = 6
BOX_OUTLINE_WIDTH_PX = 4
BOX_OUTLINE_MARGIN_PX = 3
LEFT_TITLE_HEIGHT_PX = 34
CIRCLE_RADIUS_PX = 26
PLAN_READING_DURATION_S = 6.0
DETECTION_READING_DURATION_S = 2.0
RESULT_HOLD_DURATION_S = 3.0
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0


class VideoRecordingListener(ExecutionListener):
    """세 계층이 지시를 수행하는 동안 단계마다 호출되어, 영상의 프레임을 하나씩 만든다."""

    def __init__(self, video: ExplainedVideo, renderer: TableRenderer) -> None:
        self.video = video
        self.renderer = renderer
        self.instruction = ""
        self.lower_layers: LowerLayers | None = None
        self.left_image = Image.new("RGB", (IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX), DARK)
        self.left_title = ""
        self.planner_list_text = ""
        self.planner_reason_text = ""
        self.detector_text = ""
        self.step_count = 0

    def start_instruction(self, instruction: str, lower_layers: LowerLayers) -> None:
        self.instruction = instruction
        self.lower_layers = lower_layers
        self.step_count = 0

    def handle_plan(self, image: numpy.ndarray, plan: PickPlan) -> None:
        self.left_image = draw_bounding_boxes(image, plan)
        self.left_title = "상위 모델이 본 이미지(지시마다 한 번)"
        self.planner_list_text = "넣을 블록이 없음"
        if plan.blocks_to_place:
            block_names = [
                f"{order}. {visible_block.name}" for order, visible_block in enumerate(plan.blocks_to_place, start=1)
            ]
            self.planner_list_text = "넣을 순서: " + " → ".join(block_names)
        self.planner_reason_text = f"이유: {plan.reason}"
        self.detector_text = "기다리는 중"
        self.add_frame("기다리는 중", LESS_DARK, PLAN_READING_DURATION_S)

    def handle_block_selection(self, block_name: str, detection: DetectedBlock | None) -> None:
        self.left_title = "검출에 쓴 새 이미지"
        self.detector_text = f"{block_name}을 검출하지 못함"
        color = RED
        if detection is not None:
            forward_cm, left_cm = detection.forward_m * CENTIMETERS_PER_METER, detection.left_m * CENTIMETERS_PER_METER
            yaw_deg = float(numpy.rad2deg(detection.yaw_rad))
            sideways_text = describe_sideways_position(left_cm)
            position_text = f"앞쪽 {forward_cm:.1f}cm, {sideways_text}, 방향 {yaw_deg:.0f}도"
            self.detector_text = f"이제 집을 블록: {block_name} | {position_text}"
            color = GREEN
        self.left_image = draw_detection_circle(self.lower_layers.capture_image(), detection, color)
        self.add_frame("기다리는 중", LESS_DARK, DETECTION_READING_DURATION_S)

    def handle_step(self, lower_layers: LowerLayers) -> None:
        self.step_count += 1
        if self.step_count % GRID_STEPS_PER_FRAME != 0:
            return
        policy_text = "관절 목표를 1초에 30번 보냄: 블록으로 가는 중"
        if lower_layers.tracker is not None and lower_layers.tracker.is_held:
            policy_text = "관절 목표를 1초에 30번 보냄: 블록을 쥐고 옮기는 중"
        elif lower_layers.tracker is not None and lower_layers.tracker.was_held:
            policy_text = "블록을 놓음. 처음 자세로 돌아가는 중"
        self.add_frame(policy_text, BLUE, compute_frame_duration_s(GRID_STEPS_PER_FRAME))

    def handle_pick_result(self, pick_record: BlockPickRecord) -> None:
        self.detector_text = f"새 이미지에서 {pick_record.block_name}이 상자 안에서 검출됨"
        color = GREEN
        if not pick_record.is_detected_in_box:
            self.detector_text = f"새 이미지에서 {pick_record.block_name}이 상자 안에서 검출되지 않음"
            color = RED
        detection_after_pick = self.lower_layers.locate_block(pick_record.detection)
        self.left_image = draw_detection_circle(self.lower_layers.capture_image(), detection_after_pick, color)
        self.add_frame("기다리는 중", LESS_DARK, DETECTION_READING_DURATION_S)

    def add_frame(
        self, policy_text: str, color: tuple[int, int, int], duration_s: float, *, result_text: str = ""
    ) -> None:
        frame = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        draw = ImageDraw.Draw(frame)
        draw.text((14, 10), f"지시: “{self.instruction}”", fill=WHITE, font=bold_font(30))
        frame.paste(self.left_image, (0, IMAGE_TOP_PX))
        state = self.lower_layers.environment.states[0]
        frame.paste(self.renderer.render(state), (IMAGE_WIDTH_PX, IMAGE_TOP_PX))
        draw.text((10, IMAGE_TOP_PX + 6), self.left_title, fill=DARK, font=bold_font(20))
        draw.text((IMAGE_WIDTH_PX + 10, IMAGE_TOP_PX + 6), "팔(2배속)", fill=DARK, font=bold_font(20))
        text_rows = (
            ("상위 모델", LESS_DARK, self.planner_list_text),
            ("", LESS_DARK, self.planner_reason_text),
            ("검출", LESS_DARK, self.detector_text),
            ("정책", color, policy_text),
        )
        for row_index, (label, label_color, text) in enumerate(text_rows):
            self.draw_text_row(draw, TEXT_TOP_PX + row_index * TEXT_LINE_HEIGHT_PX, label, label_color, text)
        if result_text:
            result_color = GREEN
            if result_text.startswith("문제"):
                result_color = RED
            draw_a_filled_label(draw, RESULT_LABEL_BOX_PX, result_text, result_color, bold_font(26))
        self.video.add(numpy.asarray(frame), duration_s=duration_s)

    def draw_text_row(
        self, draw: ImageDraw.ImageDraw, top_px: int, label: str, color: tuple[int, int, int], text: str
    ) -> None:
        """이름표 하나와 글 한 줄을 그린다. 이름표가 비어 있으면 앞 줄에 이어지는 글이다."""
        if label:
            label_box_px = (LABEL_LEFT_PX, top_px, LABEL_LEFT_PX + LABEL_WIDTH_PX, top_px + 34)
            draw_a_filled_label(draw, label_box_px, label, color, bold_font(21))
        text_width_px = WIDTH_OF_THE_VIDEO - TEXT_LEFT_PX - 20
        line = lines_that_fit(text, regular_font(22), text_width_px)[0]
        draw.text((TEXT_LEFT_PX, top_px + 3), line, fill=LIGHT_GRAY, font=regular_font(22))


def scale_outline(bounding_box_px: BoundingBox, scale: float) -> BoundingBox:
    """경계 상자를 화면의 이미지 크기로 줄이고, 테두리가 블록을 가리지 않도록 바깥쪽으로 조금 넓힌다."""
    left_px, top_px, right_px, bottom_px = (value * scale for value in bounding_box_px)
    margin_px = BOX_OUTLINE_MARGIN_PX
    return left_px - margin_px, top_px - margin_px, right_px + margin_px, bottom_px + margin_px


def is_overlapping(first_region_px: BoundingBox, second_region_px: BoundingBox) -> bool:
    """두 사각형(왼쪽, 위, 오른쪽, 아래)이 서로 겹치는지 알려 준다."""
    first_left_px, first_top_px, first_right_px, first_bottom_px = first_region_px
    second_left_px, second_top_px, second_right_px, second_bottom_px = second_region_px
    is_side_by_side = first_right_px <= second_left_px or second_right_px <= first_left_px
    is_one_above_other = first_bottom_px <= second_top_px or second_bottom_px <= first_top_px
    return not (is_side_by_side or is_one_above_other)


def is_inside_image(region_px: BoundingBox) -> bool:
    """사각형이 왼쪽 이미지 안에 있고, 이미지의 위쪽에 쓴 제목을 가리지 않는지 알려 준다."""
    left_px, top_px, right_px, bottom_px = region_px
    is_inside_horizontally = left_px >= 0 and right_px <= IMAGE_WIDTH_PX
    is_inside_vertically = top_px >= LEFT_TITLE_HEIGHT_PX and bottom_px <= IMAGE_HEIGHT_PX
    return is_inside_horizontally and is_inside_vertically


def list_name_regions(outline_px: BoundingBox, name_width_px: float, name_height_px: float) -> list[BoundingBox]:
    """블록의 이름을 쓸 수 있는 자리 4곳을, 먼저 써 볼 순서대로 돌려준다: 경계 상자의 위, 아래, 오른쪽, 왼쪽."""
    left_px, top_px, right_px, bottom_px = outline_px
    top_beside_px = (top_px + bottom_px - name_height_px) / 2
    top_left_corners_px = [
        (left_px, top_px - NAME_GAP_PX - name_height_px),
        (left_px, bottom_px + NAME_GAP_PX),
        (right_px + NAME_GAP_PX, top_beside_px),
        (left_px - NAME_GAP_PX - name_width_px, top_beside_px),
    ]
    name_regions_px = []
    for name_left_px, name_top_px in top_left_corners_px:
        name_regions_px.append((name_left_px, name_top_px, name_left_px + name_width_px, name_top_px + name_height_px))
    return name_regions_px


def choose_free_name_region(
    candidate_regions_px: Sequence[BoundingBox], occupied_regions_px: Sequence[BoundingBox]
) -> BoundingBox:
    """다른 경계 상자나 이미 쓴 이름과 겹치지 않는 첫 번째 자리를 고른다. 그런 자리가 없으면 첫 번째 자리를 쓴다."""
    for candidate_region_px in candidate_regions_px:
        overlap_count = sum(
            is_overlapping(candidate_region_px, occupied_region_px) for occupied_region_px in occupied_regions_px
        )
        if overlap_count == 0 and is_inside_image(candidate_region_px):
            return candidate_region_px
    return candidate_regions_px[0]


def describe_sideways_position(left_cm: float) -> str:
    """팔에서 볼 때 블록이 왼쪽과 오른쪽 가운데 어느 쪽으로 몇 cm 떨어져 있는지를 글로 적는다."""
    if left_cm < 0:
        return f"오른쪽 {-left_cm:.1f}cm"
    return f"왼쪽 {left_cm:.1f}cm"


def draw_bounding_boxes(overhead_image: numpy.ndarray, plan: PickPlan) -> Image.Image:
    """상위 모델이 본 이미지 위에, 모델이 답한 경계 상자와 블록의 이름을 그린다.

    상자에 넣겠다고 답한 블록은 넣을 순서의 번호를 붙여 초록색으로 그리고, 나머지는 회색으로 그린다.
    """
    image = Image.fromarray(overhead_image).resize((IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX))
    draw = ImageDraw.Draw(image)
    scale = IMAGE_WIDTH_PX / overhead_image.shape[1]
    name_font = bold_font(NAME_FONT_SIZE)
    outlines_px = [scale_outline(visible_block.bounding_box_px, scale) for visible_block in plan.visible_blocks]
    # 이름이 다른 블록의 경계 상자나 이름을 가리지 않도록, 이름을 하나 쓸 때마다 비어 있는 자리를 찾는다.
    occupied_regions_px = list(outlines_px)
    for visible_block, outline_px in zip(plan.visible_blocks, outlines_px, strict=True):
        box_color = LESS_DARK
        block_name = visible_block.name
        if visible_block in plan.blocks_to_place:
            box_color = GREEN
            block_name = f"{plan.blocks_to_place.index(visible_block) + 1}. {visible_block.name}"
        draw.rectangle(outline_px, outline=box_color, width=BOX_OUTLINE_WIDTH_PX)
        name_width_px, name_height_px = name_font.getbbox(block_name)[2:]
        name_regions_px = list_name_regions(outline_px, name_width_px, name_height_px)
        name_region_px = choose_free_name_region(name_regions_px, occupied_regions_px)
        occupied_regions_px.append(name_region_px)
        draw.text(name_region_px[:2], block_name, fill=box_color, font=name_font)
    return image


def draw_detection_circle(
    overhead_image: numpy.ndarray, detection: DetectedBlock | None, color: tuple[int, int, int]
) -> Image.Image:
    """검출에 쓴 이미지 위에, 검출한 블록을 둘러싸는 원을 그린다. 검출하지 못했으면 이미지만 돌려준다."""
    image = Image.fromarray(overhead_image).resize((IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX))
    if detection is None:
        return image
    scale = IMAGE_WIDTH_PX / overhead_image.shape[1]
    column_px, row_px = detection.column_px * scale, detection.row_px * scale
    top_left_px = (column_px - CIRCLE_RADIUS_PX, row_px - CIRCLE_RADIUS_PX)
    bottom_right_px = (column_px + CIRCLE_RADIUS_PX, row_px + CIRCLE_RADIUS_PX)
    ImageDraw.Draw(image).ellipse((*top_left_px, *bottom_right_px), outline=color, width=5)
    return image


def select_shown_episodes(episodes: Sequence[InstructionEpisode]) -> list[InstructionEpisode]:
    """정해 둔 종류마다 첫 번째 에피소드를 고른다. 잘된 에피소드를 골라서 보여 주지 않으려는 것이다."""
    shown_episodes = []
    for kind in SHOWN_INSTRUCTION_KINDS:
        shown_episodes.append(next(episode for episode in episodes if episode.instruction.kind == kind))
    return shown_episodes


def describe_result(episode: InstructionEpisode, *, is_completed: bool) -> str:
    if not is_completed:
        return "문제: 지시와 다르게 끝남"
    if not episode.target_blocks:
        return "정상: 책상에 없는 블록이어서 움직이지 않음"
    return "정상: 지시한 블록만 상자에 있음"


def make_planner_for_video(
    evaluation: ThreeLayerEvaluation, recorded_plans: dict[int, PickPlan] | None, episode: InstructionEpisode
) -> Planner:
    if recorded_plans is None:
        return evaluation.make_planner(episode)
    return RecordedPlanner(recorded_plans, episode.episode_number)


def count_detections_within(pick_rows: Sequence[dict[str, str]], max_error_mm: float) -> int:
    """집으러 가기 전에 검출한 위치의 오차가 max_error_mm 이내였던 횟수를 센다. 검출하지 못한 시도는 세지 않는다."""
    detected_count = 0
    for pick_row in pick_rows:
        if pick_row["detection_error_mm"] and float(pick_row["detection_error_mm"]) <= max_error_mm:
            detected_count += 1
    return detected_count


def build_first_card() -> numpy.ndarray:
    card_rows = [
        RowOfACard(
            "상위 모델",
            LESS_DARK,
            "이 PC에서 실행하는 공개 모델이 지시와 처음 이미지를 보고, 넣을 블록을 순서대로 답합니다.",
        ),
        RowOfACard(
            "검출",
            LESS_DARK,
            "경계 상자가 벗어나 있어도 이미지에서 블록을 검출해 위치와 방향을 구하고, "
            "집은 뒤에는 상자 안에 있는지 확인합니다.",
        ),
        RowOfACard(
            "정책", BLUE, "강화학습으로 학습한 정책이 관절 목표를 1초에 30번 보내서, 블록을 집어 상자에 넣습니다."
        ),
        RowOfACard("정상이면", GREEN, "지시한 블록만 상자에 들어가고, 책상에 없는 블록을 지시하면 팔이 움직이지 않음"),
        RowOfACard("문제이면", RED, "지시하지 않은 블록을 넣거나, 지시한 블록을 남김"),
    ]
    return card("말로 지시하면 세 계층이 나눠서 수행합니다", card_rows)


def build_last_card(results_table_path: Path, *, uses_recorded_plans: bool) -> numpy.ndarray:
    with results_table_path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    understood_count = sum(row["is_understood"] == "True" for row in rows)
    completed_count = sum(row["is_completed"] == "True" for row in rows)
    with results_table_path.with_name(PICK_RESULTS_CSV_NAME).open(encoding="utf-8") as file:
        pick_rows = list(csv.DictReader(file))
    max_error_mm = MAX_DETECTION_ERROR_M * MILLIMETERS_PER_METER
    detected_count = count_detections_within(pick_rows, max_error_mm)
    detected_criterion_percent = round(MIN_DETECTED_RATE * PERCENT)
    understood_criterion_percent, completed_criterion_percent = (
        round(MIN_UNDERSTOOD_RATE * PERCENT),
        round(MIN_COMPLETED_RATE * PERCENT),
    )
    understood_color, detected_color, completed_color = GREEN, GREEN, GREEN
    meaning = "세 합격 기준을 모두 통과했습니다."
    if understood_count < MIN_UNDERSTOOD_RATE * len(rows):
        understood_color, meaning = RED, "상위 모델이 지시를 잘못 이해한 경우가 기준보다 많습니다."
    if detected_count < MIN_DETECTED_RATE * len(pick_rows):
        detected_color, meaning = RED, "검출한 위치의 오차가 허용 범위를 벗어난 경우가 기준보다 많습니다."
    if completed_count < MIN_COMPLETED_RATE * len(rows):
        completed_color, meaning = RED, "끝까지 수행한 지시가 기준보다 적습니다."
    count_text = f"지시 {len(rows)}개 가운데"
    note = "시뮬레이션에서 실행한 것입니다. 모터 값은 실제 팔의 기록에서 찾은 값을 썼습니다."
    if uses_recorded_plans:
        note += " 상위 모델의 계획은 평가할 때 기록한 것을 다시 실행했습니다."
    card_rows = [
        RowOfACard(
            "이해",
            understood_color,
            f"{count_text} {understood_count}개에서 지시한 블록을 맞게 골랐습니다"
            f"(기준 {understood_criterion_percent}% 이상).",
        ),
        RowOfACard(
            "검출",
            detected_color,
            f"집으러 간 {len(pick_rows)}번 가운데 {detected_count}번에서 검출한 위치의 오차가 "
            f"{max_error_mm:.0f}mm 이내였습니다(기준 {detected_criterion_percent}% 이상).",
        ),
        RowOfACard(
            "전체",
            completed_color,
            f"{count_text} {completed_count}개를 끝까지 수행했습니다(기준 {completed_criterion_percent}% 이상).",
        ),
        RowOfACard("뜻", BLUE, meaning),
        RowOfACard("참고", LESS_DARK, note),
    ]
    return card(f"결과: 말로 한 지시 {len(rows)}개", card_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="세 계층이 지시를 수행하는 영상을 만든다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--imitation", type=Path, default=None)
    parser.add_argument("--policy", type=Path, default=None)
    planner_choices = (PLANNER_MODEL, PLANNER_ORACLE, PLANNER_RECORDED)
    parser.add_argument("--planner", choices=planner_choices, default=PLANNER_MODEL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", default="")
    parser.add_argument("--results-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    model = None
    if arguments.planner == PLANNER_MODEL:
        model = LocalLanguageModel(arguments.model, arguments.address)
    recorded_plans = None
    if arguments.planner == PLANNER_RECORDED:
        recorded_plans = load_recorded_plans(arguments.results_table.with_name(EXECUTION_LOG_NAME))
    environment = MultiBlockTableEnvironment(real_table, motors)
    policy = load_lower_policy(arguments.imitation, arguments.policy, arguments.device)
    evaluation = ThreeLayerEvaluation(environment, policy, model)

    video = ExplainedVideo(arguments.output)
    video.add(build_first_card(), duration_s=SECONDS_OF_THE_FIRST_CARD)
    listener = VideoRecordingListener(
        video, TableRenderer(environment, IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX, uses_shadows=True)
    )
    for episode in select_shown_episodes(make_instruction_episodes(real_table)):
        environment.reset_to_layout(episode.layout)
        lower_layers = LowerLayers(environment, policy, evaluation.renderer)
        listener.start_instruction(episode.instruction.text, lower_layers)
        planner = make_planner_for_video(evaluation, recorded_plans, episode)
        ThreeLayerSystem(planner, lower_layers, listener).execute(episode.instruction.text)
        blocks_in_box = [
            block_index
            for block_index in range(len(episode.layout.block_poses))
            if environment.is_block_settled_in_box(block_index)
        ]
        result_text = describe_result(episode, is_completed=sorted(blocks_in_box) == sorted(episode.target_blocks))
        listener.add_frame("기다리는 중", LESS_DARK, RESULT_HOLD_DURATION_S, result_text=result_text)
    last_card = build_last_card(arguments.results_table, uses_recorded_plans=recorded_plans is not None)
    video.add(last_card, duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
