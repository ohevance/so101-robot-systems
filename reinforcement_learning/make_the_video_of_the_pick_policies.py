"""블록 집어 넣기 정책 둘을 나란히 돌려, 설명이 들어간 영상을 만든다.

왼쪽은 처음부터만 시작해 학습한 정책, 오른쪽은 과제의 중간 상태를 섞어 학습한 정책이다.
블록 자리 다섯 곳에서 한 번씩 한다.
두 정책은 같은 자리의 같은 블록으로 시작한다. 정책마다의 지금 상태를 아래에 색과 글로 적는다.
초록은 상자에 넣음, 빨강은 멈춤(2초 동안 단계가 나아가지 않음), 파랑은 하는 중이다. 결과의 숫자는 돌린 값에서 쓴다.

사용:  python make_the_video_of_the_pick_policies.py --without-the-middle <정책 폴더> --with-the-middle <정책 폴더>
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
    NAME_OF_THE_POLICY_FILE,
    TRIALS_ON_EACH_PLACE,
    PolicyInTheTableEnvironment,
    TrialToRun,
    load_the_policy,
    trials_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import places_of_the_block

HEADING = "블록을 집어 상자에 넣기: 강화학습으로 배운 두 정책"
WIDTH_OF_A_VIEW = 640
HEIGHT_OF_A_VIEW = 480
TOP_OF_THE_VIEWS = 126
POINT_THE_VIEW_LOOKS_AT = (0.20, 0.05, 0.05)
DISTANCE_OF_THE_VIEW = 0.75
ANGLE_OF_THE_VIEW = 150.0
ELEVATION_OF_THE_VIEW = -28.0
MOST_SECONDS_OF_A_TRIAL = 6
SECONDS_TO_SEE_A_STOP = 2
FRAMES_FOR_ONE_STEP = 2
SECONDS_TO_HOLD_THE_END = 1.5
PERCENT = 100.0

NUMBERS_OF_THE_PLACES = tuple(places_of_the_block())

STAGE_COMING_NEAR = 0
STAGE_GRASPED = 1
STAGE_LIFTED = 2
STAGE_DONE = 3
WORDS_OF_THE_STAGES = {
    STAGE_COMING_NEAR: "하는 중: 블록으로 가기",
    STAGE_GRASPED: "하는 중: 쥠",
    STAGE_LIFTED: "하는 중: 들어서 옮기기",
    STAGE_DONE: "정상: 상자에 넣음",
}
WORDS_OF_A_STOP = {
    STAGE_COMING_NEAR: "문제: 쥐지 못함",
    STAGE_GRASPED: "문제: 쥐었지만 들지 못함",
    STAGE_LIFTED: "문제: 들었지만 넣지 못함",
}


class PanelOfAPolicy:
    """영상의 반쪽: 정책 하나의 장면과 지금의 상태."""

    def __init__(self, folder_of_the_policy: Path, title: str, motors: MotorValues | None = None) -> None:
        policy, _ = load_the_policy(folder_of_the_policy / NAME_OF_THE_POLICY_FILE)
        self.runner = PolicyInTheTableEnvironment(policy, motors=motors)
        self.title = title
        self.renderer = mujoco.Renderer(self.runner.environment.model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = POINT_THE_VIEW_LOOKS_AT
        self.camera.distance = DISTANCE_OF_THE_VIEW
        self.camera.azimuth = ANGLE_OF_THE_VIEW
        self.camera.elevation = ELEVATION_OF_THE_VIEW
        self.number_of_successes = 0
        self.stage = STAGE_COMING_NEAR
        self.steps_in_the_stage = 0
        self.is_over = False

    def start(self, trial: TrialToRun) -> None:
        self.runner.start(trial)
        self.stage = STAGE_COMING_NEAR
        self.steps_in_the_stage = 0
        self.is_over = False

    def move(self) -> tuple[bool, dict[str, object]]:
        """정책이 낸 행동 하나로 움직인다. 시도가 끝났는지와 환경의 판정을 돌려준다."""
        return self.runner.step()

    def step(self) -> None:
        """한 스텝 돌린다. 끝난 시도는 마지막 장면에 멈춰 둔다."""
        if self.is_over:
            return
        self.is_over, information = self.move()
        stage = STAGE_COMING_NEAR
        if self.runner.was_grasped:
            stage = STAGE_GRASPED
        if self.runner.was_lifted:
            stage = STAGE_LIFTED
        if information["is_success"]:
            stage = STAGE_DONE
        if stage == self.stage:
            self.steps_in_the_stage += 1
            return
        self.stage = stage
        self.steps_in_the_stage = 0
        if stage == STAGE_DONE:
            self.number_of_successes += 1

    def words_and_color(self) -> tuple[str, tuple[int, int, int]]:
        if self.stage == STAGE_DONE:
            return WORDS_OF_THE_STAGES[STAGE_DONE], GREEN
        if self.steps_in_the_stage >= SECONDS_TO_SEE_A_STOP * CONTROL_STEPS_PER_SECOND:
            return WORDS_OF_A_STOP[self.stage], RED
        return WORDS_OF_THE_STAGES[self.stage], BLUE

    def picture(self) -> numpy.ndarray:
        self.renderer.update_scene(self.runner.environment.data, camera=self.camera)
        return self.renderer.render()


def frame_of(panels: Sequence[PanelOfAPolicy], number_of_the_place: int, heading: str = HEADING) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), heading, fill=WHITE, font=bold_font(27))
    words = (
        f"블록 자리 {number_of_the_place}번(다섯 곳 가운데) | 볼 곳: 빨간 블록이 초록 상자에 들어가는지 | 절반 빠르기"
    )
    pen.text((14, 46), words, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * WIDTH_OF_A_VIEW
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        picture.paste(Image.fromarray(panel.picture()), (left, TOP_OF_THE_VIEWS))
        words_of_the_state, color = panel.words_and_color()
        top = TOP_OF_THE_VIEWS + HEIGHT_OF_A_VIEW + 8
        box = (left + 6, top, left + WIDTH_OF_A_VIEW - 6, top + 56)
        draw_a_filled_label(pen, box, words_of_the_state, color, bold_font(27))
        pen.text((left + 14, top + 66), f"넣은 횟수: {panel.number_of_successes}번", fill=WHITE, font=regular_font(23))
    return numpy.asarray(picture)


def add_one_trial_on_each_place(
    video: ExplainedVideo,
    panels: Sequence[PanelOfAPolicy],
    heading: str,
    numbers_of_the_places: Sequence[int] = NUMBERS_OF_THE_PLACES,
) -> None:
    """고른 자리에서 한 번씩, 두 정책을 같은 블록으로 나란히 돌려 영상에 더한다."""
    for trial in trials_of_the_evaluation(TRIALS_ON_EACH_PLACE)[::TRIALS_ON_EACH_PLACE]:
        if trial.number_of_the_place not in numbers_of_the_places:
            continue
        for panel in panels:
            panel.start(trial)
        for _ in range(MOST_SECONDS_OF_A_TRIAL * CONTROL_STEPS_PER_SECOND):
            for panel in panels:
                panel.step()
            frame = frame_of(panels, trial.number_of_the_place, heading)
            video.add(frame, seconds=FRAMES_FOR_ONE_STEP / CONTROL_STEPS_PER_SECOND)
            if all(panel.is_over for panel in panels):
                break
        video.add(frame_of(panels, trial.number_of_the_place, heading), seconds=SECONDS_TO_HOLD_THE_END)


def words_of_the_evaluation(table: Path, name: str) -> tuple[str, bool]:
    """300번 평가의 결과를 표에서 읽는다."""
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["name"] == name:
                percent = float(row["share_of_successes"]) * PERCENT
                return f"300번 가운데 {percent:.1f}% 성공(기준 85% 이상).", row["passes"] == "True"
    raise ValueError(f"표에 그 정책이 없습니다: {name}")


def rows_of_the_last_card(folders: tuple[Path, Path], table: Path) -> list[RowOfACard]:
    """마지막 화면의 줄들: 왼쪽과 오른쪽 정책의 300번 평가. 왼쪽만 떨어졌을 때에만 그 뜻을 적는다."""
    rows = []
    judgments = []
    for name_of_the_side, folder in zip(("왼쪽", "오른쪽"), folders, strict=True):
        words, passed = words_of_the_evaluation(table, folder.name)
        color = RED
        if passed:
            color = GREEN
        judgments.append(passed)
        rows.append(RowOfACard(name_of_the_side, color, words))
    if judgments == [False, True]:
        rows.append(RowOfACard("뜻", BLUE, "뒤의 단계를 일찍 겪게 하면, 같은 학습량으로 끝까지 배웁니다."))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책 둘을 나란히 돌려 영상을 만든다.")
    parser.add_argument("--without-the-middle", type=Path, required=True)
    parser.add_argument("--with-the-middle", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    panels = [
        PanelOfAPolicy(arguments.without_the_middle, "언제나 처음부터 시작해 배움"),
        PanelOfAPolicy(arguments.with_the_middle, "절반은 과제의 중간에서 시작해 배움"),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "사람의 시범 없이 시행착오로 배운 정책 둘이 같은 블록을 옮깁니다."),
        RowOfACard("다른 점", BLUE, "학습량은 같고, 연습을 시작하는 자리만 다릅니다."),
        RowOfACard("정상이면", GREEN, "블록을 쥐고, 들어서, 상자에 넣고 집게를 벌림"),
        RowOfACard("문제이면", RED, "블록 앞에서 멈추거나, 쥐고 멈추거나, 떨어뜨림"),
    ]
    video.add(card(HEADING, first_rows), seconds=SECONDS_OF_THE_FIRST_CARD)

    add_one_trial_on_each_place(video, panels, HEADING)
    last_rows = rows_of_the_last_card((arguments.without_the_middle, arguments.with_the_middle), arguments.table)
    video.add(card("결과: 블록을 집어 상자에 넣기", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
