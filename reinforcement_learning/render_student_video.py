"""카메라 이미지를 보고 움직이는 student가 블록을 집어 넣는 모습을, 설명이 들어간 영상으로 만든다.

왼쪽은 student가 카메라 이미지를 보며 움직이는 것이고, 오른쪽은 같은 student의 두 카메라를 일부러 가린 것이다.
장면의 위쪽 두 모서리에 student가 받는 이미지를 크게 늘려 보여 준다(왼쪽은 위쪽 카메라, 오른쪽은 손목 카메라).
오른쪽이 블록을 넣지 못해야, 왼쪽이 정말 카메라 이미지를 보고 움직인다는 뜻이다.

실행: MUJOCO_GL=egl python render_student_video.py --teacher <teacher 정책 폴더> --student <student 폴더>
      --table <students.csv> --output <영상 파일>
"""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy
from explained_video import (
    BLUE,
    DARK,
    GREEN,
    LESS_DARK,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    ExplainedVideo,
    RowOfACard,
    card,
    regular_font,
)
from PIL import Image, ImageDraw
from render_pick_policy_video import (
    STAGE_DONE,
    VIEW_HEIGHT_PX,
    VIEW_WIDTH_PX,
    PolicyPanel,
    add_episode_per_position,
)
from so101_student_policy import (
    STUDENT_FILE_NAME,
    TableEnvironmentStudent,
    WhatTheStudentSees,
    action_of_the_student,
    load_the_student,
)

HEADING = "카메라만 보고 블록을 집어 상자에 넣기"
SHOWN_IMAGE_SIDE_PX = 150
SHOWN_IMAGE_MARGIN_PX = 8
NAME_HEIGHT_PX = 26
ANTIALIASING_SAMPLE_COUNT = 4
PERCENT = 100.0


class StudentPanel(PolicyPanel):
    """영상의 반쪽: student의 장면과, student가 받는 이미지 2장."""

    def __init__(self, teacher_directory: Path, student_file: Path, title: str, *, is_covered: bool) -> None:
        super().__init__(teacher_directory, title)
        self.student, _ = load_the_student(student_file)
        self.environment = TableEnvironmentStudent(self.runner.policy)
        self.runner = self.environment.runner
        self.is_covered = is_covered
        model = self.runner.environment.model
        model.vis.quality.offsamples = ANTIALIASING_SAMPLE_COUNT
        self.renderer.close()
        self.renderer = mujoco.Renderer(model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)

    def make_student_observation(self) -> WhatTheStudentSees:
        return self.environment.make_student_observation(cameras_are_covered=self.is_covered)

    def move(self) -> tuple[bool, dict[str, object]]:
        return self.runner.step_with(action_of_the_student(self.student, self.make_student_observation()))

    def get_text_and_color(self) -> tuple[str, tuple[int, int, int]]:
        """카메라를 가린 쪽은 블록을 넣지 못하는 것이 맞으므로, 멈추면 초록이고 넣으면 빨강이다."""
        text, color = super().get_text_and_color()
        if not self.is_covered:
            return text, color
        if self.stage == STAGE_DONE:
            return "문제: 가렸는데도 넣음", RED
        if color == RED:
            return "예상대로: 보지 못해서 넣지 못함", GREEN
        return text, color

    def render_image(self) -> numpy.ndarray:
        scene = Image.fromarray(super().render_image())
        observed = self.make_student_observation()
        right = VIEW_WIDTH_PX - SHOWN_IMAGE_SIDE_PX - SHOWN_IMAGE_MARGIN_PX
        paste_small_image(scene, observed.top_picture, SHOWN_IMAGE_MARGIN_PX, "위쪽 카메라")
        paste_small_image(scene, observed.wrist_picture, right, "손목 카메라")
        return numpy.asarray(scene)


def paste_small_image(scene: Image.Image, small_image: numpy.ndarray, left: int, name: str) -> None:
    """student가 받는 작은 이미지를 늘려 장면의 위쪽에 붙이고, 그 아래에 이름을 적는다."""
    size = (SHOWN_IMAGE_SIDE_PX, SHOWN_IMAGE_SIDE_PX)
    top = SHOWN_IMAGE_MARGIN_PX
    bottom = top + SHOWN_IMAGE_SIDE_PX
    pen = ImageDraw.Draw(scene)
    frame = (left - 3, top - 3, left + SHOWN_IMAGE_SIDE_PX + 2, bottom + NAME_HEIGHT_PX)
    pen.rectangle(frame, fill=DARK)
    scene.paste(Image.fromarray(small_image).resize(size, Image.Resampling.NEAREST), (left, top))
    pen.text((left + 6, bottom), name, fill=WHITE, font=regular_font(18))


def make_last_card_rows(table: Path, student_name: str) -> list[RowOfACard]:
    """마지막 화면의 줄들. 숫자는 평가 표에서 읽는다. 첫 줄은 teacher다."""
    with table.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    teacher_percent = float(rows[0]["success_rate"]) * PERCENT
    teacher_text = f"300번 가운데 {teacher_percent:.1f}% 성공(블록의 위치를 직접 받음)."
    for row in rows[1:]:
        if row["name"] != student_name:
            continue
        color = RED
        if row["is_passing"] == "True":
            color = GREEN
        percent = float(row["success_rate"]) * PERCENT
        percent_when_covered = float(row["covered_camera_success_rate"]) * PERCENT
        return [
            RowOfACard("student", color, f"300번 가운데 {percent:.1f}% 성공(카메라만 봄)."),
            RowOfACard("teacher", LESS_DARK, teacher_text),
            RowOfACard("가리면", LESS_DARK, f"50번 가운데 {percent_when_covered:.0f}% 성공."),
            RowOfACard("기준", BLUE, "student가 teacher보다 10%p 넘게 낮지 않으면 통과."),
        ]
    raise ValueError(f"표에 그 student가 없습니다: {student_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="카메라 이미지를 보고 움직이는 student의 영상을 만든다.")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    student_file = arguments.student / STUDENT_FILE_NAME
    panels = [
        StudentPanel(arguments.teacher, student_file, "카메라의 이미지를 봄", is_covered=False),
        StudentPanel(arguments.teacher, student_file, "카메라를 일부러 가림", is_covered=True),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "카메라의 이미지와 관절의 각도만 받는 student 정책이 블록을 옮깁니다."),
        RowOfACard("다른 점", BLUE, "왼쪽과 오른쪽은 같은 정책입니다. 오른쪽은 두 카메라를 일부러 가렸습니다."),
        RowOfACard(
            "정상이면", GREEN, "왼쪽은 상자에 넣고, 오른쪽은 넣지 못합니다(카메라를 보고 움직인다는 증거입니다)"
        ),
        RowOfACard("문제이면", RED, "왼쪽이 넣지 못하거나, 오른쪽이 카메라를 가렸는데도 넣습니다"),
    ]
    video.add(card(HEADING, first_rows), duration_s=SECONDS_OF_THE_FIRST_CARD)
    add_episode_per_position(video, panels, HEADING)
    final_rows = make_last_card_rows(arguments.table, arguments.student.name)
    video.add(card("결과: 카메라만 보고 넣기", final_rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
