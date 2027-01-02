"""블록 집어 넣기 정책 2개를 나란히 실행해, 설명이 들어간 영상을 만든다.

왼쪽은 항상 처음부터 시작해 학습한 정책, 오른쪽은 절반의 에피소드를 과제의 중간 상태에서 시작해 학습한 정책이다.
블록 위치 5곳에서 한 번씩 실행한다.
두 정책은 같은 위치의 같은 블록으로 시작한다. 정책마다 지금 상태를 아래에 색과 글로 적는다.
초록은 상자에 넣음, 빨강은 멈춤(2초 동안 다음 단계로 넘어가지 못함), 파랑은 하는 중이다. 결과의 숫자는 실행해서 나온
값이다.

실행: python render_pick_policy_video.py --without-mid-task-starts <정책 폴더> --with-mid-task-starts <정책 폴더>
           --table <pick_policies.csv> --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy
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
from motors_of_the_so101 import MotorValues
from PIL import Image, ImageDraw
from so101_pick_policy import (
    EPISODES_PER_POSITION,
    NAME_OF_THE_POLICY_FILE,
    PolicyInTheTableEnvironment,
    TrialToRun,
    load_the_policy,
    trials_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import places_of_the_block

HEADING = "블록을 집어 상자에 넣기: 강화학습으로 학습한 두 정책"
VIEW_WIDTH_PX = 640
VIEW_HEIGHT_PX = 480
VIEW_TOP_PX = 126
VIEW_LOOK_AT_POINT = (0.20, 0.05, 0.05)
VIEW_DISTANCE_M = 0.75
VIEW_AZIMUTH_DEG = 150.0
VIEW_ELEVATION_DEG = -28.0
MAX_EPISODE_DURATION_S = 6
STOP_DETECTION_DURATION_S = 2
FRAMES_PER_STEP = 2
LAST_FRAME_DURATION_S = 1.5
PERCENT = 100.0

POSITION_NUMBERS = tuple(places_of_the_block())

STAGE_APPROACHING = 0
STAGE_GRASPED = 1
STAGE_LIFTED = 2
STAGE_DONE = 3
STAGE_TEXTS = {
    STAGE_APPROACHING: "하는 중: 블록으로 가기",
    STAGE_GRASPED: "하는 중: 블록을 쥠",
    STAGE_LIFTED: "하는 중: 들어서 옮기기",
    STAGE_DONE: "정상: 상자에 넣음",
}
STOP_TEXT = {
    STAGE_APPROACHING: "문제: 쥐지 못함",
    STAGE_GRASPED: "문제: 쥐었지만 들지 못함",
    STAGE_LIFTED: "문제: 들었지만 넣지 못함",
}


class PolicyPanel:
    """영상의 반쪽: 정책 하나의 장면과 지금 상태."""

    def __init__(self, policy_directory: Path, title: str, motors: MotorValues | None = None) -> None:
        policy, _ = load_the_policy(policy_directory / NAME_OF_THE_POLICY_FILE)
        self.runner = PolicyInTheTableEnvironment(policy, motors=motors)
        self.title = title
        self.renderer = mujoco.Renderer(self.runner.environment.model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = VIEW_LOOK_AT_POINT
        self.camera.distance = VIEW_DISTANCE_M
        self.camera.azimuth = VIEW_AZIMUTH_DEG
        self.camera.elevation = VIEW_ELEVATION_DEG
        self.success_count = 0
        self.stage = STAGE_APPROACHING
        self.steps_in_stage = 0
        self.is_over = False

    def start(self, episode: TrialToRun) -> None:
        self.runner.start(episode)
        self.stage = STAGE_APPROACHING
        self.steps_in_stage = 0
        self.is_over = False

    def move(self) -> tuple[bool, dict[str, object]]:
        """정책이 낸 명령 하나로 팔을 움직인다. 에피소드가 끝났는지와 환경의 판정을 돌려준다."""
        return self.runner.step()

    def step(self) -> None:
        """한 스텝 실행한다. 끝난 에피소드는 마지막 장면에서 멈춰 둔다."""
        if self.is_over:
            return
        self.is_over, information = self.move()
        stage = STAGE_APPROACHING
        if self.runner.was_grasped:
            stage = STAGE_GRASPED
        if self.runner.was_lifted:
            stage = STAGE_LIFTED
        if information["is_success"]:
            stage = STAGE_DONE
        if stage == self.stage:
            self.steps_in_stage += 1
            return
        self.stage = stage
        self.steps_in_stage = 0
        if stage == STAGE_DONE:
            self.success_count += 1

    def get_text_and_color(self) -> tuple[str, tuple[int, int, int]]:
        if self.stage == STAGE_DONE:
            return STAGE_TEXTS[STAGE_DONE], GREEN
        if self.steps_in_stage >= STOP_DETECTION_DURATION_S * CONTROL_STEPS_PER_SECOND:
            return STOP_TEXT[self.stage], RED
        return STAGE_TEXTS[self.stage], BLUE

    def render_image(self) -> numpy.ndarray:
        self.renderer.update_scene(self.runner.environment.data, camera=self.camera)
        return self.renderer.render()


def draw_frame(panels: Sequence[PolicyPanel], position_number: int, heading: str = HEADING) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(image)
    pen.text((14, 8), heading, fill=WHITE, font=bold_font(27))
    text = f"블록 위치 {position_number}번(다섯 곳 가운데) | 볼 곳: 빨간 블록이 초록 상자에 들어가는지 | 절반 속도"
    pen.text((14, 46), text, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * VIEW_WIDTH_PX
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        image.paste(Image.fromarray(panel.render_image()), (left, VIEW_TOP_PX))
        state_text, color = panel.get_text_and_color()
        top = VIEW_TOP_PX + VIEW_HEIGHT_PX + 8
        box = (left + 6, top, left + VIEW_WIDTH_PX - 6, top + 56)
        draw_a_filled_label(pen, box, state_text, color, bold_font(27))
        pen.text((left + 14, top + 66), f"넣은 횟수: {panel.success_count}번", fill=WHITE, font=regular_font(23))
    return numpy.asarray(image)


def add_episode_per_position(
    video: ExplainedVideo,
    panels: Sequence[PolicyPanel],
    heading: str,
    position_numbers: Sequence[int] = POSITION_NUMBERS,
) -> None:
    """정한 위치에서 한 번씩, 두 정책을 같은 블록으로 나란히 실행해 영상에 추가한다."""
    for episode in trials_of_the_evaluation(EPISODES_PER_POSITION)[::EPISODES_PER_POSITION]:
        if episode.number_of_the_place not in position_numbers:
            continue
        for panel in panels:
            panel.start(episode)
        for _ in range(MAX_EPISODE_DURATION_S * CONTROL_STEPS_PER_SECOND):
            for panel in panels:
                panel.step()
            frame = draw_frame(panels, episode.number_of_the_place, heading)
            video.add(frame, duration_s=FRAMES_PER_STEP / CONTROL_STEPS_PER_SECOND)
            if all(panel.is_over for panel in panels):
                break
        video.add(draw_frame(panels, episode.number_of_the_place, heading), duration_s=LAST_FRAME_DURATION_S)


def describe_evaluation(table: Path, name: str) -> tuple[str, bool]:
    """300번 평가의 결과를 표에서 읽는다."""
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["name"] == name:
                percent = float(row["success_rate"]) * PERCENT
                return f"300번 가운데 {percent:.1f}% 성공(기준 85% 이상).", row["is_passing"] == "True"
    raise ValueError(f"표에 그 정책이 없습니다: {name}")


def make_last_card_rows(directories: tuple[Path, Path], table: Path) -> list[RowOfACard]:
    """마지막 화면의 줄들: 왼쪽과 오른쪽 정책의 300번 평가. 왼쪽만 기준에 못 미쳤을 때에만 그 뜻을 적는다."""
    rows = []
    judgments = []
    for side_name, directory in zip(("왼쪽", "오른쪽"), directories, strict=True):
        text, passed = describe_evaluation(table, directory.name)
        color = RED
        if passed:
            color = GREEN
        judgments.append(passed)
        rows.append(RowOfACard(side_name, color, text))
    if judgments == [False, True]:
        rows.append(
            RowOfACard("뜻", BLUE, "과제의 뒤쪽 단계를 일찍부터 연습시키면, 같은 학습량으로 과제를 끝까지 수행합니다.")
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책 2개를 나란히 실행해 영상을 만든다.")
    parser.add_argument("--without-mid-task-starts", type=Path, required=True)
    parser.add_argument("--with-mid-task-starts", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    panels = [
        PolicyPanel(arguments.without_mid_task_starts, "항상 처음부터 시작해 학습"),
        PolicyPanel(arguments.with_mid_task_starts, "절반은 과제의 중간에서 시작해 학습"),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "사람의 시범 없이 시행착오로 학습한 정책 2개가 같은 블록을 옮깁니다."),
        RowOfACard("다른 점", BLUE, "학습량은 같고, 연습을 시작하는 상태만 다릅니다."),
        RowOfACard("정상이면", GREEN, "블록을 쥐고, 들어서, 상자에 넣고 집게를 벌립니다"),
        RowOfACard("문제이면", RED, "블록 앞에서 멈추거나, 블록을 쥔 채 멈추거나, 떨어뜨립니다"),
    ]
    video.add(card(HEADING, first_rows), duration_s=SECONDS_OF_THE_FIRST_CARD)

    add_episode_per_position(video, panels, HEADING)
    final_rows = make_last_card_rows(
        (arguments.without_mid_task_starts, arguments.with_mid_task_starts), arguments.table
    )
    video.add(card("결과: 블록을 집어 상자에 넣기", final_rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
