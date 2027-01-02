"""무작위로 움직이는 손과 학습한 손을 나란히 보여 주는, 설명이 들어간 영상을 만든다.

움직임은 평가할 때 기록한 것이다(movements_for_the_video.npz). 두 손은 같은 시작 상태에서 시작한다. 정육면체가 돈 바퀴
수를 화면에 적고, 합격 기준(25초에 2바퀴)보다 빠르게 돌고 있으면 초록색, 그보다 느리거나 떨어뜨렸으면 빨간색으로
표시한다.

실행: MUJOCO_GL=egl python render_cube_rotation_video.py --hand <leap 또는 allex>
      --motions <movements_for_the_video.npz> --results-table <hand_policies.csv> --policy <정책의 이름> --output
      <영상 파일>
"""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy
from cube_rotation_environment import CONTROL_PERIOD_S
from evaluate_cube_rotation_policies import (
    CONDITION_NOMINAL,
    EPISODE_DURATION_S,
    MAX_DROP_RATE,
    MIN_REVOLUTIONS,
    RANDOM_HAND_NAME,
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
    YELLOW,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from hand_options import add_hand_options, load_selected_hand
from PIL import Image, ImageDraw
from rotation_hand import CUBE_NAME, RotationHand

VIEW_WIDTH_PX = 640
VIEW_HEIGHT_PX = 480
VIEW_TOP_PX = 126
# 움직임의 한 행은 [손의 관절들, 정육면체의 위치 3개, 정육면체의 방향 4개]의 순서다.
CUBE_HEIGHT_INDEX = -5
FIRST_CUBE_QUATERNION_INDEX = -4
CENTIMETERS_PER_METER = 100.0
RECENT_DURATION_S = 3.0
RECENT_STEPS = round(RECENT_DURATION_S / CONTROL_PERIOD_S)
# 돌리고 있다고 판단하는 조건 2가지: 시작부터 지금까지의 속도가 합격 기준(25초에 2바퀴) 이상이고, 지난 3초의 속도가 그
# 절반 이상이다.
MIN_REVOLUTIONS_PER_STEP = MIN_REVOLUTIONS / EPISODE_DURATION_S * CONTROL_PERIOD_S
MIN_RECENT_REVOLUTIONS = MIN_REVOLUTIONS_PER_STEP * RECENT_STEPS / 2
LAST_FRAME_DURATION_S = 1.5
PERCENT = 100.0
FACE_COLORS = {
    "윗면": ((0, 0, 1), (0.95, 0.75, 0.10)),
    "옆면 1": ((1, 0, 0), (0.88, 0.25, 0.20)),
    "옆면 2": ((0, 1, 0), (0.13, 0.62, 0.38)),
    "옆면 3": ((-1, 0, 0), (0.95, 0.95, 0.95)),
    "옆면 4": ((0, -1, 0), (0.45, 0.28, 0.70)),
}
STICKER_THICKNESS_M = 0.0004
STICKER_FACE_FRACTION = 0.86


def compute_cumulative_revolutions(motion: numpy.ndarray) -> numpy.ndarray:
    """시작부터 스텝마다, 위에서 볼 때 돈 바퀴 수를 계산한다. 이웃한 두 자세의 차이에서 수직축을 중심으로 돈 각도를
    더한다."""
    quaternions = motion[:, FIRST_CUBE_QUATERNION_INDEX:]
    revolutions = [0.0]
    for before, after in zip(quaternions[:-1], quaternions[1:], strict=True):
        inverse_quaternion = numpy.zeros(4)
        difference = numpy.zeros(4)
        rotation = numpy.zeros(3)
        mujoco.mju_negQuat(inverse_quaternion, before)
        # 두 자세의 차이를 세계 좌표계에서 구해야, 수직축을 중심으로 돈 각도를 바로 읽을 수 있다.
        mujoco.mju_mulQuat(difference, after, inverse_quaternion)
        mujoco.mju_quat2Vel(rotation, difference, 1.0)
        revolutions.append(revolutions[-1] + rotation[2] / (2 * numpy.pi))
    return numpy.asarray(revolutions)


def find_drop_step(motion: numpy.ndarray, drop_height_m: float) -> int:
    """정육면체가 떨어진 스텝을 찾는다. 떨어뜨리지 않았으면 마지막 스텝을 돌려준다."""
    heights = motion[:, CUBE_HEIGHT_INDEX]
    drop_steps = numpy.flatnonzero(heights < drop_height_m)
    if len(drop_steps) == 0:
        return len(motion) - 1
    return int(drop_steps[0])


def add_face_stickers(scene: mujoco.MjvScene, data: mujoco.MjData, side_m: float) -> None:
    """면마다 다른 색을 붙인다. 한 가지 색이면 도는지 멈췄는지 알아볼 수 없다."""
    body = data.body(CUBE_NAME)
    rotation = body.xmat.reshape(3, 3)
    half_side_m = side_m / 2
    for direction, color in FACE_COLORS.values():
        normal = numpy.array(direction, dtype=numpy.float64)
        size = numpy.where(normal != 0, STICKER_THICKNESS_M, half_side_m * STICKER_FACE_FRACTION)
        sticker = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            sticker,
            mujoco.mjtGeom.mjGEOM_BOX,
            size,
            body.xpos + rotation @ (normal * half_side_m),
            body.xmat,
            numpy.array([*color, 1.0], dtype=numpy.float32),
        )
        scene.ngeom += 1


class HandPanel:
    """영상의 반쪽: 손 하나의 움직임과 그때까지 돈 바퀴 수."""

    def __init__(self, hand: RotationHand, title: str, motion: numpy.ndarray) -> None:
        self.hand = hand
        self.title = title
        self.motion = motion
        self.revolutions = compute_cumulative_revolutions(motion)
        self.final_step = find_drop_step(motion, hand.drop_height_m)
        self.is_dropped = self.final_step < len(motion) - 1
        self.data = mujoco.MjData(hand.model)
        self.renderer = mujoco.Renderer(hand.model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = hand.camera_view.look_at_point_m
        self.camera.distance = hand.camera_view.distance_m
        self.camera.azimuth = hand.camera_view.azimuth_deg
        self.camera.elevation = hand.camera_view.elevation_deg

    def render_image(self, step: int) -> numpy.ndarray:
        self.data.qpos[:] = self.motion[min(step, self.final_step)]
        mujoco.mj_forward(self.hand.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        add_face_stickers(self.renderer.scene, self.data, self.hand.cube.side_m)
        return self.renderer.render()

    def get_revolutions(self, step: int) -> float:
        return float(self.revolutions[min(step, self.final_step)])

    def describe_state(self, step: int) -> tuple[str, tuple[int, int, int]]:
        if self.is_dropped and step >= self.final_step:
            return "문제: 떨어뜨림", RED
        if step < RECENT_STEPS:
            return "시작", BLUE
        total_revolutions = self.get_revolutions(step)
        recent_revolutions = total_revolutions - self.get_revolutions(step - RECENT_STEPS)
        if total_revolutions >= MIN_REVOLUTIONS_PER_STEP * step and recent_revolutions >= MIN_RECENT_REVOLUTIONS:
            return "정상: 돌리는 중", GREEN
        return "문제: 거의 돌리지 못함", RED


def make_heading(hand: RotationHand) -> str:
    return f"{hand.name}으로 정육면체 돌리기: 강화학습(시뮬레이션)"


def render_frame(panels: list[HandPanel], step: int) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((14, 8), make_heading(panels[0].hand), fill=WHITE, font=bold_font(27))
    info_text = f"볼 곳: 정육면체의 색이 계속 바뀌는지 | 지난 시간 {step * CONTROL_PERIOD_S:.0f}초 | 실제 속도"
    draw.text((14, 46), info_text, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * VIEW_WIDTH_PX
        draw.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        image.paste(Image.fromarray(panel.render_image(step)), (left, VIEW_TOP_PX))
        state_text, color = panel.describe_state(step)
        top = VIEW_TOP_PX + VIEW_HEIGHT_PX + 8
        box = (left + 6, top, left + VIEW_WIDTH_PX - 6, top + 56)
        draw_a_filled_label(draw, box, state_text, color, bold_font(27))
        # 0을 더해서 '-0.0'으로 나오지 않게 한다.
        info_text = f"지금까지 돈 바퀴 수: {round(panel.get_revolutions(step), 1) + 0.0:.1f}"
        draw.text((left + 14, top + 66), info_text, fill=WHITE, font=regular_font(23))
    return numpy.asarray(image)


def find_policy_row(results_table_path: Path, policy: str) -> dict[str, str]:
    with results_table_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["policy"] == policy and row["condition"] == CONDITION_NOMINAL:
                return row
    raise ValueError(f"결과 표에 정책이 없습니다: {policy}")


def describe_result(row: dict[str, str]) -> str:
    # 0을 더해서 '-0.0'으로 나오지 않게 한다.
    revolutions = round(float(row["median_revolutions"]), 1) + 0.0
    drop_percent = float(row["drop_rate"]) * PERCENT
    episode_count = row["episode_count"]
    return f"25초에 {revolutions:.1f}바퀴(중앙값), 떨어뜨린 비율 {drop_percent:.0f}%(에피소드 {episode_count}개)."


def get_result_color(row: dict[str, str]) -> tuple[int, int, int]:
    if row["meets_criteria"] == "True":
        return GREEN
    return RED


def main() -> None:
    parser = argparse.ArgumentParser(description="무작위로 움직이는 손과 학습한 손을 나란히 보여 주는 영상을 만든다.")
    add_hand_options(parser)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--results-table", type=Path, required=True)
    parser.add_argument("--policy", required=True, help="보여 줄 정책의 이름")
    parser.add_argument("--episode", type=int, default=0, help="기록한 에피소드 가운데 보여 줄 것의 번호(0부터)")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    hand = load_selected_hand(arguments, has_visuals=True)
    with numpy.load(arguments.motions) as motions:
        panels = [
            HandPanel(hand, "무작위로 움직이는 손", motions[RANDOM_HAND_NAME][:, arguments.episode]),
            HandPanel(hand, "강화학습으로 학습한 손", motions[arguments.policy][:, arguments.episode]),
        ]
    video = ExplainedVideo(arguments.output)
    side_cm = hand.cube.side_m * CENTIMETERS_PER_METER
    first_rows = [
        RowOfACard(
            "무엇", LESS_DARK, f"손 위의 정육면체(한 변 {side_cm:.0f}cm)를 떨어뜨리지 않고 한 방향으로 계속 돌립니다."
        ),
        RowOfACard("어려운 점", BLUE, "한 바퀴를 넘게 돌리려면 손가락을 떼었다가 다시 대는 동작을 반복해야 합니다."),
        RowOfACard("정상이면", GREEN, "정육면체의 색이 계속 바뀌고, 돈 바퀴 수가 늘어납니다."),
        RowOfACard("문제이면", RED, "정육면체가 제자리에서 멈추거나 손에서 떨어집니다."),
    ]
    video.add(card(make_heading(hand), first_rows), duration_s=SECONDS_OF_THE_FIRST_CARD)
    step_count = len(panels[0].motion)
    for step in range(step_count):
        video.add(render_frame(panels, step), duration_s=CONTROL_PERIOD_S)
    video.add(render_frame(panels, step_count - 1), duration_s=LAST_FRAME_DURATION_S)
    random_hand_row = find_policy_row(arguments.results_table, RANDOM_HAND_NAME)
    trained_hand_row = find_policy_row(arguments.results_table, arguments.policy)
    max_drop_percent = MAX_DROP_RATE * PERCENT
    criterion_text = (
        f"{EPISODE_DURATION_S:.0f}초에 {MIN_REVOLUTIONS:.0f}바퀴 이상, 떨어뜨린 비율 {max_drop_percent:.0f}% 이하."
    )
    last_rows = [
        RowOfACard("무작위", get_result_color(random_hand_row), describe_result(random_hand_row)),
        RowOfACard("학습한 손", get_result_color(trained_hand_row), describe_result(trained_hand_row)),
        RowOfACard("합격 기준", LESS_DARK, criterion_text),
        RowOfACard("참고", BLUE, "공개된 로봇 모델의 손입니다. 시뮬레이션에서만 확인했습니다."),
    ]
    video.add(card(f"결과: {hand.name}으로 정육면체 돌리기", last_rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
