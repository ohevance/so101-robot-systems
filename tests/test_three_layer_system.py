"""세 계층의 테스트: 상위 모델의 답을 계획으로 바꾸기, 이미지에서 블록을 검출해서 경계 상자와 짝짓기,
쥐고 있는 블록의 위치 추적, 계층을 연결해서 수행하는 순서, 지시의 정답.
"""

import base64
import io
import os
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy
import pytest
from block_detector import (
    BlockDetector,
    BlockNotDetectedError,
    BoundingBox,
    DetectedBlock,
    OverheadCamera,
    build_overhead_camera,
    compute_bounding_box_center_px,
    estimate_square_yaw_rad,
    find_min_cost_assignment,
)
from demonstration_replay import BlockPose, SceneFromJointRecords
from evaluate_three_layer_system import (
    InstructionResultRow,
    RecordedPlanner,
    format_execution_log_line,
    is_understood,
    load_recorded_plans,
)
from local_language_model import Message, ModelRequestError
from lower_layers import (
    BLOCK_OFFSET_IN_GRIPPER_M,
    OUTCOME_RELEASED_OVER_BOX,
    RELEASE_CONFIRMATION_STEPS,
    BlockTracker,
    PickResult,
    wrap_yaw_to_training_range,
)
from motors_of_the_so101 import load_the_motors
from multi_block_table_environment import (
    BLOCKS,
    MIN_BLOCK_SPACING_M,
    OVERHEAD_IMAGE_HEIGHT_PX,
    OVERHEAD_IMAGE_WIDTH_PX,
    MultiBlockTableEnvironment,
    TableLayout,
    sample_layout,
)
from pick_instructions import (
    BLUE_BLOCK,
    INSTRUCTIONS,
    PURPLE_BLOCK,
    RED_BLOCK,
    make_instruction_episodes,
    resolve_target_blocks,
)
from PIL import Image
from real_table_environment import RealTable, build_real_table
from render_three_layer_video import choose_free_name_region, is_overlapping, list_name_regions
from so101_table_scene import FILE_OF_THE_SO101_MODEL
from three_layer_system import (
    MAX_PICKS_PER_BLOCK,
    OUTCOME_ALL_PLACED,
    OUTCOME_BLOCKS_LEFT,
    OUTCOME_NO_PLAN,
    OUTCOME_NOTHING_TO_PLACE,
    ExecutionListener,
    ExecutionRecord,
    ThreeLayerSystem,
)
from vision_language_planner import (
    MAX_REQUESTS_PER_PLAN,
    InvalidPlanError,
    PickPlan,
    VisibleBlock,
    VisionLanguagePlanner,
    parse_plan,
)

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))
RED_RGB = (200, 30, 30)
BLUE_RGB = (30, 80, 210)
TABLE_RGB = (222, 204, 173)

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않았다")


def make_reply_listing(*block_names: str) -> dict[str, object]:
    block_entries = [
        {"name": "빨간 블록", "box_2d": [100, 200, 150, 260], "is_in_the_box": False},
        {"name": "파란 블록", "box_2d": [500, 600, 540, 660], "is_in_the_box": True},
        {"name": "보라색 블록", "box_2d": [700, 600, 740, 660], "is_in_the_box": False},
    ]
    return {"blocks": block_entries, "reason": "빨간 블록과 보라색 블록을 말한다", "blocks_to_put": list(block_names)}


class ScriptedVisionModel:
    """미리 적어 둔 답을 순서대로 돌려주는 모델."""

    def __init__(self, replies: list[dict[str, object]]) -> None:
        self.replies = replies
        self.requests: list[list[Message]] = []

    def generate_structured_reply(
        self, messages: Sequence[Message], schema: Message
    ) -> tuple[dict[str, object], float]:
        assert schema["type"] == "object"
        self.requests.append(list(messages))
        return self.replies[len(self.requests) - 1], 1.5


def make_empty_table_image() -> numpy.ndarray:
    image = numpy.zeros((480, 640, 3), dtype=numpy.uint8)
    image[:] = TABLE_RGB
    return image


def draw_square(
    image: numpy.ndarray, column_px: int, row_px: int, rgb: tuple[int, int, int], yaw_deg: float = 0.0
) -> None:
    rows_px, columns_px = numpy.mgrid[0:480, 0:640]
    yaw_rad = numpy.deg2rad(yaw_deg)
    across = (columns_px - column_px) * numpy.cos(yaw_rad) - (rows_px - row_px) * numpy.sin(yaw_rad)
    along = (columns_px - column_px) * numpy.sin(yaw_rad) + (rows_px - row_px) * numpy.cos(yaw_rad)
    image[(numpy.abs(across) <= 11) & (numpy.abs(along) <= 11)] = rgb


def make_image_with_square(yaw_deg: float) -> numpy.ndarray:
    """밝은 색 책상 위에 빨간 정사각형이 하나 있는 이미지를 만든다."""
    image = make_empty_table_image()
    draw_square(image, 300, 200, RED_RGB, yaw_deg)
    return image


def make_bounding_box_around(column_px: float, row_px: float) -> BoundingBox:
    return column_px - 15.0, row_px - 15.0, column_px + 15.0, row_px + 15.0


def make_downward_camera() -> OverheadCamera:
    """바로 아래를 보는 카메라를 만든다. 이미지의 오른쪽이 팔의 오른쪽(-y)이고, 이미지의 위쪽이 팔의 앞쪽(x)이다."""
    rotation = numpy.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return OverheadCamera(numpy.array([0.2, 0.0, 0.6]), rotation, float(numpy.deg2rad(60.0)), 640, 480)


def make_detection_at(forward_m: float, left_m: float, yaw_rad: float = 0.0) -> DetectedBlock:
    return DetectedBlock(forward_m, left_m, yaw_rad, 0.0, 1.0, 320.0, 240.0)


@pytest.fixture(scope="module")
def real_table() -> RealTable:
    return build_real_table(SCENE, load_the_motors(REAL_ARM_MOTORS_PATH))


@pytest.fixture(scope="module")
def environment(real_table: RealTable) -> MultiBlockTableEnvironment:
    return MultiBlockTableEnvironment(real_table, load_the_motors(REAL_ARM_MOTORS_PATH))


def test_model_reply_becomes_plan_in_pixels() -> None:
    plan = parse_plan(make_reply_listing("보라색 블록", "빨간 블록"), 1280, 960, 2.0)
    assert [visible_block.name for visible_block in plan.blocks_to_place] == ["보라색 블록", "빨간 블록"]
    assert plan.blocks_to_place[1].bounding_box_px == pytest.approx((128.0, 192.0, 192.0, 249.6))
    assert len(plan.visible_blocks) == 3
    assert parse_plan(make_reply_listing(), 1280, 960, 2.0).blocks_to_place == []


def test_block_listed_twice_is_placed_once() -> None:
    plan = parse_plan(make_reply_listing("빨간 블록", "보라색 블록", "빨간 블록"), 1280, 960, 2.0)
    assert [visible_block.name for visible_block in plan.blocks_to_place] == ["빨간 블록", "보라색 블록"]


def test_block_not_visible_or_already_in_box_cannot_be_listed() -> None:
    for block_name in ("초록 블록", "파란 블록"):
        with pytest.raises(InvalidPlanError):
            parse_plan(make_reply_listing("빨간 블록", block_name), 1280, 960, 2.0)


def test_planner_retries_with_reason_when_reply_is_invalid() -> None:
    model = ScriptedVisionModel([make_reply_listing("초록 블록"), make_reply_listing("빨간 블록")])
    image = make_image_with_square(0.0)
    plan = VisionLanguagePlanner(model).plan("빨간 블록을 넣어 줘.", image)
    assert [visible_block.name for visible_block in plan.blocks_to_place] == ["빨간 블록"]
    assert plan.duration_s == pytest.approx(3.0)
    first_request = model.requests[0][-1]
    assert "빨간 블록을 넣어 줘." in str(first_request["content"])
    png_bytes = base64.b64decode(first_request["images"][0])
    assert numpy.array_equal(numpy.asarray(Image.open(io.BytesIO(png_bytes))), image)
    assert "초록 블록" in str(model.requests[1][-1]["content"])


def test_planner_gives_up_after_too_many_invalid_replies() -> None:
    model = ScriptedVisionModel([make_reply_listing("초록 블록")] * MAX_REQUESTS_PER_PLAN)
    with pytest.raises(ModelRequestError):
        VisionLanguagePlanner(model).plan("지시", make_image_with_square(0.0))


@pytest.mark.parametrize("yaw_deg", [0.0, 20.0, -35.0])
def test_square_is_detected_with_position_and_yaw(yaw_deg: float) -> None:
    camera = make_downward_camera()
    (detection,) = BlockDetector(camera).detect_all_blocks(make_image_with_square(yaw_deg))
    assert (detection.column_px, detection.row_px) == pytest.approx((300.5, 200.5), abs=0.6)
    assert camera.project_point_to_pixel(numpy.array([detection.forward_m, detection.left_m, 0.03])) == pytest.approx(
        (300.5, 200.5), abs=0.6
    )
    assert float(numpy.rad2deg(detection.yaw_rad)) == pytest.approx(yaw_deg, abs=2.5)


def test_region_much_larger_or_smaller_than_block_is_not_detected() -> None:
    image = make_empty_table_image()
    image[100:200, 100:200] = RED_RGB
    image[300:305, 300:305] = BLUE_RGB
    assert BlockDetector(make_downward_camera()).detect_all_blocks(image) == []


def test_bounding_boxes_match_their_blocks_even_when_all_are_shifted() -> None:
    """경계 상자 3개가 모두 왼쪽으로 60픽셀 벗어나 있어서, 두 번째와 세 번째 경계 상자는 옆의 블록에 더 가깝다."""
    image = make_empty_table_image()
    columns_px = (200, 270, 340)
    for column_px, rgb in zip(columns_px, (RED_RGB, BLUE_RGB, RED_RGB), strict=True):
        draw_square(image, column_px, 200, rgb)
    bounding_boxes_px = [make_bounding_box_around(column_px - 60.0, 205.0) for column_px in columns_px]
    detections = BlockDetector(make_downward_camera()).match_blocks_to_bounding_boxes(image, bounding_boxes_px)
    assert [round(detection.column_px) for detection in detections] == pytest.approx(columns_px, abs=1)


def test_bounding_box_without_block_stays_unmatched() -> None:
    bounding_boxes_px = [make_bounding_box_around(500.0, 400.0), make_bounding_box_around(310.0, 195.0)]
    detector = BlockDetector(make_downward_camera())
    unmatched, detection = detector.match_blocks_to_bounding_boxes(make_image_with_square(0.0), bounding_boxes_px)
    assert unmatched is None
    assert detection.column_px == pytest.approx(300.5, abs=0.6)
    assert detector.match_blocks_to_bounding_boxes(make_empty_table_image(), bounding_boxes_px) == [None, None]


def test_assignment_has_min_total_cost_whichever_side_is_longer() -> None:
    costs = numpy.array([[1.0, 2.0, 9.0], [1.5, 9.0, 9.0]])
    assert find_min_cost_assignment(costs) == [(0, 1), (1, 0)]
    assert sorted(find_min_cost_assignment(costs.T)) == [(0, 1), (1, 0)]


def test_same_block_is_nearest_one_of_that_color() -> None:
    detector = BlockDetector(make_downward_camera())
    (previous_detection,) = detector.detect_all_blocks(make_image_with_square(0.0))
    image = make_empty_table_image()
    draw_square(image, 100, 100, RED_RGB)
    draw_square(image, 340, 200, BLUE_RGB)
    draw_square(image, 440, 100, RED_RGB)
    assert detector.find_same_block(image, previous_detection).column_px == pytest.approx(440.5, abs=0.6)
    with pytest.raises(BlockNotDetectedError):
        detector.find_same_block(make_empty_table_image(), previous_detection)


def test_square_yaw_does_not_depend_on_which_side_comes_first() -> None:
    grid_steps = numpy.linspace(-1.0, 1.0, 21)
    across, along = (values.reshape(-1) for values in numpy.meshgrid(grid_steps, grid_steps))
    for yaw_rad in (0.3, 0.3 + numpy.pi / 2, 0.3 - numpy.pi):
        forward_m = across * numpy.cos(yaw_rad) - along * numpy.sin(yaw_rad)
        left_m = across * numpy.sin(yaw_rad) + along * numpy.cos(yaw_rad)
        assert estimate_square_yaw_rad(forward_m, left_m) == pytest.approx(0.3, abs=1e-6)


def test_yaw_is_wrapped_to_training_range() -> None:
    """바꾼 각도는 팔의 받침에서 블록을 향하는 방향에서 45도 안에 있고, 원래 각도와는 90도의 배수만큼만 다르다."""
    direction_rad = numpy.arctan2(-0.2, 0.3)
    for yaw_rad in (-1.4, -0.2, 0.7):
        wrapped_yaw_rad = wrap_yaw_to_training_range(yaw_rad, 0.3, -0.2)
        assert abs(wrapped_yaw_rad - direction_rad) <= numpy.pi / 4 + 1e-9
        quarter_turns = (wrapped_yaw_rad - yaw_rad) / (numpy.pi / 2)
        assert quarter_turns == pytest.approx(round(quarter_turns))


def test_held_block_moves_with_gripper_and_stays_where_released() -> None:
    tracker = BlockTracker(BlockDetector(make_downward_camera()), make_detection_at(0.3, -0.1))
    gripper_position_m = numpy.array([0.29, -0.1, 0.03])
    tracker.update_from_gripper(gripper_position_m, numpy.eye(3), has_both_jaw_contacts=True)
    tracker.update_from_gripper(gripper_position_m + 0.1, numpy.eye(3), has_both_jaw_contacts=True)
    assert tracker.is_held
    assert tracker.position_m == pytest.approx(gripper_position_m + 0.1 + BLOCK_OFFSET_IN_GRIPPER_M)
    for _ in range(RELEASE_CONFIRMATION_STEPS):
        tracker.update_from_gripper(gripper_position_m, numpy.eye(3), has_both_jaw_contacts=False)
    assert tracker.was_held
    assert not tracker.is_held
    assert tracker.position_m == pytest.approx([*(gripper_position_m + 0.1 + BLOCK_OFFSET_IN_GRIPPER_M)[:2], 0.015])


def test_sampled_blocks_are_spaced_apart(real_table: RealTable) -> None:
    layout = sample_layout(real_table, numpy.random.default_rng(1))
    positions_m = [numpy.array([block_pose.forward_m, block_pose.left_m]) for block_pose in layout.block_poses]
    for first, second in ((0, 1), (0, 2), (1, 2)):
        assert numpy.linalg.norm(positions_m[first] - positions_m[second]) >= MIN_BLOCK_SPACING_M


def test_blocks_lie_where_layout_says(environment: MultiBlockTableEnvironment) -> None:
    block_poses = (BlockPose(0.28, 0.0, 0.0), BlockPose(0.30, -0.10, 0.2), BlockPose(0.32, -0.20, 0.4))
    environment.reset_to_layout(TableLayout(block_poses, start_pose_index=0))
    for block_index, block_pose in enumerate(block_poses):
        assert environment.get_block_position(block_index)[:2] == pytest.approx(
            [block_pose.forward_m, block_pose.left_m], abs=0.002
        )
        assert not environment.is_block_in_box(block_index)


@pytest.mark.skipif("MUJOCO_GL" not in os.environ, reason="그림을 그리는 방식(MUJOCO_GL)을 정하지 않았다")
def test_blocks_are_detected_in_overhead_image(environment: MultiBlockTableEnvironment, real_table: RealTable) -> None:
    height_px, width_px = OVERHEAD_IMAGE_HEIGHT_PX, OVERHEAD_IMAGE_WIDTH_PX
    renderer = mujoco.Renderer(environment.model, height=height_px, width=width_px)
    layout = sample_layout(real_table, numpy.random.default_rng(4))
    environment.reset_to_layout(layout)
    camera = build_overhead_camera(environment.model, width_px, height_px)
    detector = BlockDetector(camera)
    image = environment.render_overhead_image(renderer)
    bounding_boxes_px = [
        make_bounding_box_around(*camera.project_point_to_pixel(environment.get_block_position(block_index)))
        for block_index in range(len(BLOCKS))
    ]
    for block_index, detection in enumerate(detector.match_blocks_to_bounding_boxes(image, bounding_boxes_px)):
        assert [detection.forward_m, detection.left_m] == pytest.approx(
            environment.get_block_position(block_index)[:2], abs=0.001
        )


class FakeLowerLayers:
    """블록 검출과 하위 계층을 대신하는 테스트용 객체. 이미지의 열(column)로 블록을 구분한다.

    블록마다 몇 번 집어야 상자에 들어가는지를 미리 정해 둔다.
    """

    def __init__(self, remaining_picks_by_column: dict[float, int]) -> None:
        self.detector = self
        self.remaining_picks_by_column = remaining_picks_by_column
        self.picked_columns_px: list[float] = []

    def capture_image(self) -> numpy.ndarray:
        return make_empty_table_image()

    def match_blocks_to_bounding_boxes(
        self, _image: numpy.ndarray, bounding_boxes_px: Sequence[BoundingBox]
    ) -> list[DetectedBlock | None]:
        detections = []
        for bounding_box_px in bounding_boxes_px:
            column_px = float(compute_bounding_box_center_px(bounding_box_px)[0])
            detection = None
            if column_px in self.remaining_picks_by_column:
                detection = DetectedBlock(0.3, 0.0, 0.0, 0.0, 1.0, column_px, 200.0)
            detections.append(detection)
        return detections

    def locate_block(self, previous_detection: DetectedBlock | None) -> DetectedBlock | None:
        return previous_detection

    def is_in_box(self, detection: DetectedBlock | None) -> bool:
        return detection is not None and self.remaining_picks_by_column[detection.column_px] <= 0

    def pick(self, detection: DetectedBlock, _on_step: object) -> PickResult:
        self.picked_columns_px.append(detection.column_px)
        self.remaining_picks_by_column[detection.column_px] -= 1
        return PickResult(OUTCOME_RELEASED_OVER_BOX, 3.0)

    def return_to_start(self, _on_step: object) -> None:
        return


class ScriptedPlanner:
    """블록 3개(열 100, 200, 300)가 보인다고 답하고, 그 가운데 미리 정해 둔 블록을 순서대로 넣는 계획을 돌려준다."""

    def __init__(self, columns_to_place_px: Sequence[float]) -> None:
        self.columns_to_place_px = columns_to_place_px
        self.plan_count = 0

    def plan(self, _instruction: str, _image: numpy.ndarray) -> PickPlan:
        self.plan_count += 1
        visible_blocks_by_column = {}
        for column_px in (100.0, 200.0, 300.0):
            visible_blocks_by_column[column_px] = VisibleBlock(
                f"{column_px:.0f}의 블록", make_bounding_box_around(column_px, 200.0), is_in_box=False
            )
        return PickPlan(
            list(visible_blocks_by_column.values()),
            "이유",
            [visible_blocks_by_column[column_px] for column_px in self.columns_to_place_px],
            1.0,
        )


class FailingPlanner:
    def plan(self, _instruction: str, _image: numpy.ndarray) -> PickPlan:
        raise ModelRequestError("답이 없다")


class UndetectedBlockListener(ExecutionListener):
    def __init__(self) -> None:
        self.undetected_block_names: list[str] = []

    def handle_block_selection(self, block_name: str, detection: DetectedBlock | None) -> None:
        if detection is None:
            self.undetected_block_names.append(block_name)


def test_planned_blocks_are_placed_in_order_and_plan_is_made_once() -> None:
    planner, lower_layers = ScriptedPlanner([300.0, 100.0]), FakeLowerLayers({100.0: 1, 200.0: 1, 300.0: 2})
    record = ThreeLayerSystem(planner, lower_layers, ExecutionListener()).execute("지시")
    assert lower_layers.picked_columns_px == [300.0, 300.0, 100.0]
    assert [pick_record.is_detected_in_box for pick_record in record.pick_records] == [False, True, True]
    assert record.outcome == OUTCOME_ALL_PLACED
    assert planner.plan_count == 1


def test_block_that_does_not_go_in_is_given_up_and_next_one_is_tried() -> None:
    lower_layers = FakeLowerLayers({100.0: 99, 200.0: 1, 300.0: 1})
    record = ThreeLayerSystem(ScriptedPlanner([100.0, 200.0]), lower_layers, ExecutionListener()).execute("지시")
    assert lower_layers.picked_columns_px == [100.0] * MAX_PICKS_PER_BLOCK + [200.0]
    assert record.outcome == OUTCOME_BLOCKS_LEFT


def test_arm_does_not_move_for_block_not_in_image() -> None:
    lower_layers, listener = FakeLowerLayers({100.0: 1, 200.0: 1}), UndetectedBlockListener()
    record = ThreeLayerSystem(ScriptedPlanner([300.0]), lower_layers, listener).execute("지시")
    assert lower_layers.picked_columns_px == []
    assert listener.undetected_block_names == ["300의 블록"]
    assert record.outcome == OUTCOME_BLOCKS_LEFT


def test_empty_plan_and_missing_reply_end_execution() -> None:
    lower_layers = FakeLowerLayers({})
    record = ThreeLayerSystem(ScriptedPlanner([]), lower_layers, ExecutionListener()).execute("지시")
    assert record.outcome == OUTCOME_NOTHING_TO_PLACE
    record = ThreeLayerSystem(FailingPlanner(), lower_layers, ExecutionListener()).execute("지시")
    assert record.outcome == OUTCOME_NO_PLAN
    assert record.plan is None
    assert lower_layers.picked_columns_px == []


def test_target_blocks_are_resolved_from_layout(real_table: RealTable) -> None:
    instructions_by_text = {instruction.text: instruction for instruction in INSTRUCTIONS}
    distances_m = numpy.array([0.10, 0.05, 0.20])
    assert resolve_target_blocks(instructions_by_text["상자에서 가장 가까운 블록을 넣어 줘."], distances_m) == (
        BLUE_BLOCK,
    )
    assert resolve_target_blocks(instructions_by_text["상자에서 가장 먼 블록을 넣어 줘."], distances_m) == (
        PURPLE_BLOCK,
    )
    assert resolve_target_blocks(instructions_by_text["소방차와 같은 색의 블록을 넣어 줘."], distances_m) == (
        RED_BLOCK,
    )
    episodes = make_instruction_episodes(real_table, layouts_per_instruction=1)
    assert len(episodes) == len(INSTRUCTIONS)


def test_order_counts_only_when_instruction_is_ordered(real_table: RealTable) -> None:
    episodes = {
        episode.instruction.kind: episode
        for episode in make_instruction_episodes(real_table, layouts_per_instruction=1)
    }
    assert is_understood(episodes["순서"], [BLUE_BLOCK, BLUE_BLOCK, PURPLE_BLOCK])
    assert not is_understood(episodes["순서"], [PURPLE_BLOCK, BLUE_BLOCK])
    assert is_understood(episodes["제외"], [PURPLE_BLOCK, BLUE_BLOCK])
    assert is_understood(episodes["할 수 없는 것"], [])
    assert not is_understood(episodes["할 수 없는 것"], [None])


def make_instruction_result_row(episode_number: int, outcome: str, planner_duration_s: float) -> InstructionResultRow:
    return InstructionResultRow(
        episode_number=episode_number,
        instruction="빨간 블록을 상자에 넣어 줘.",
        kind="색",
        target_blocks="빨간",
        selected_blocks="빨간",
        blocks_in_box="빨간",
        is_understood=True,
        is_completed=True,
        pick_count=1,
        outcome=outcome,
        planner_duration_s=planner_duration_s,
    )


def test_recorded_planner_returns_plan_from_execution_log(tmp_path: Path) -> None:
    visible_blocks = [
        VisibleBlock("빨간 블록", (10.0, 20.0, 60.0, 70.0), is_in_box=False),
        VisibleBlock("파란 블록", (110.0, 20.0, 160.0, 70.0), is_in_box=True),
    ]
    plan = PickPlan(visible_blocks, "빨간 블록만 책상 위에 있습니다.", [visible_blocks[0]], 12.5)
    planned_row = make_instruction_result_row(3, OUTCOME_ALL_PLACED, plan.duration_s)
    unplanned_row = make_instruction_result_row(4, OUTCOME_NO_PLAN, 0.0)
    log_lines = [
        format_execution_log_line(planned_row, ExecutionRecord(planned_row.instruction, plan)),
        format_execution_log_line(unplanned_row, ExecutionRecord(unplanned_row.instruction)),
    ]
    execution_log_path = tmp_path / "three_layers.jsonl"
    execution_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    recorded_plans = load_recorded_plans(execution_log_path)

    image = make_empty_table_image()
    assert RecordedPlanner(recorded_plans, planned_row.episode_number).plan(planned_row.instruction, image) == plan
    with pytest.raises(ModelRequestError):
        RecordedPlanner(recorded_plans, unplanned_row.episode_number).plan(unplanned_row.instruction, image)


def test_block_names_avoid_boxes_and_other_names() -> None:
    # 평가의 26번 에피소드에서 상위 모델이 답한 경계 상자를 화면의 크기로 줄인 것이다. 블록 3개가 삼각형으로 모여 있다.
    outlines_px = [(342.0, 142.0, 367.0, 168.0), (403.0, 103.0, 429.0, 129.0), (444.0, 142.0, 470.0, 168.0)]
    name_sizes_px = [(92.0, 23.0), (71.0, 23.0), (108.0, 23.0)]
    occupied_regions_px = list(outlines_px)
    name_regions_px = []
    for outline_px, (name_width_px, name_height_px) in zip(outlines_px, name_sizes_px, strict=True):
        candidate_regions_px = list_name_regions(outline_px, name_width_px, name_height_px)
        name_regions_px.append(choose_free_name_region(candidate_regions_px, occupied_regions_px))
        occupied_regions_px.append(name_regions_px[-1])

    for name_index, name_region_px in enumerate(name_regions_px):
        other_regions_px = outlines_px + name_regions_px[:name_index] + name_regions_px[name_index + 1 :]
        assert not any(is_overlapping(name_region_px, other_region_px) for other_region_px in other_regions_px)
