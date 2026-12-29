"""카메라를 보는 student가 블록을 집어 넣는 것을, 설명이 들어간 영상으로 만든다.

왼쪽은 student가 카메라로 보며 하는 것이고, 오른쪽은 같은 student의 두 카메라를 일부러 가린 것이다.
장면의 위쪽 두 귀퉁이에 student가 받는 그림을 크게 늘려 보여 준다(왼쪽은 위쪽 카메라, 오른쪽은 손목 카메라).
오른쪽이 못 넣어야, 왼쪽이 정말 보고 한다는 뜻이다.

실행: MUJOCO_GL=egl python make_the_video_of_the_student.py --teacher <teacher 정책 폴더> --student <student 폴더>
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
from make_the_video_of_the_pick_policies import (
    HEIGHT_OF_A_VIEW,
    STAGE_DONE,
    WIDTH_OF_A_VIEW,
    PanelOfAPolicy,
    add_one_trial_on_each_place,
)
from PIL import Image, ImageDraw
from so101_student_policy import (
    NAME_OF_THE_STUDENT_FILE,
    StudentInTheTableEnvironment,
    WhatTheStudentSees,
    action_of_the_student,
    load_the_student,
)

HEADING = "카메라만 보고 블록을 집어 상자에 넣기"
SIDE_OF_A_SHOWN_PICTURE = 150
MARGIN_OF_A_SHOWN_PICTURE = 8
HEIGHT_OF_A_NAME = 26
SAMPLES_FOR_SMOOTH_EDGES = 4
PERCENT = 100.0


class PanelOfTheStudent(PanelOfAPolicy):
    """영상의 반쪽: student의 장면과, student가 받는 그림 둘."""

    def __init__(self, folder_of_the_teacher: Path, file_of_the_student: Path, title: str, *, is_covered: bool) -> None:
        super().__init__(folder_of_the_teacher, title)
        self.student, _ = load_the_student(file_of_the_student)
        self.environment = StudentInTheTableEnvironment(self.runner.policy)
        self.runner = self.environment.runner
        self.is_covered = is_covered
        model = self.runner.environment.model
        model.vis.quality.offsamples = SAMPLES_FOR_SMOOTH_EDGES
        self.renderer.close()
        self.renderer = mujoco.Renderer(model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)

    def what_it_sees(self) -> WhatTheStudentSees:
        return self.environment.what_the_student_sees(cameras_are_covered=self.is_covered)

    def move(self) -> tuple[bool, dict[str, object]]:
        return self.runner.step_with(action_of_the_student(self.student, self.what_it_sees()))

    def words_and_color(self) -> tuple[str, tuple[int, int, int]]:
        """카메라를 가린 쪽은 넣지 못하는 것이 맞으므로, 멈추면 초록이고 넣으면 빨강이다."""
        words, color = super().words_and_color()
        if not self.is_covered:
            return words, color
        if self.stage == STAGE_DONE:
            return "문제: 가렸는데도 넣음", RED
        if color == RED:
            return "예상대로: 보지 못해 넣지 못함", GREEN
        return words, color

    def picture(self) -> numpy.ndarray:
        scene = Image.fromarray(super().picture())
        seen = self.what_it_sees()
        right = WIDTH_OF_A_VIEW - SIDE_OF_A_SHOWN_PICTURE - MARGIN_OF_A_SHOWN_PICTURE
        put_a_small_picture(scene, seen.top_picture, MARGIN_OF_A_SHOWN_PICTURE, "위쪽 카메라")
        put_a_small_picture(scene, seen.wrist_picture, right, "손목 카메라")
        return numpy.asarray(scene)


def put_a_small_picture(scene: Image.Image, small_picture: numpy.ndarray, left: int, name: str) -> None:
    """student가 받는 작은 그림을 늘려 장면의 위쪽에 얹고, 그 아래에 이름을 적는다."""
    size = (SIDE_OF_A_SHOWN_PICTURE, SIDE_OF_A_SHOWN_PICTURE)
    top = MARGIN_OF_A_SHOWN_PICTURE
    bottom = top + SIDE_OF_A_SHOWN_PICTURE
    pen = ImageDraw.Draw(scene)
    frame = (left - 3, top - 3, left + SIDE_OF_A_SHOWN_PICTURE + 2, bottom + HEIGHT_OF_A_NAME)
    pen.rectangle(frame, fill=DARK)
    scene.paste(Image.fromarray(small_picture).resize(size, Image.Resampling.NEAREST), (left, top))
    pen.text((left + 6, bottom), name, fill=WHITE, font=regular_font(18))


def rows_of_the_last_card(table: Path, name_of_the_student: str) -> list[RowOfACard]:
    """마지막 화면의 줄들. 숫자는 평가의 표에서 읽는다. 첫 줄은 teacher다."""
    with table.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    percent_of_the_teacher = float(rows[0]["share_of_successes"]) * PERCENT
    words_of_the_teacher = f"300번 가운데 {percent_of_the_teacher:.1f}% 성공(블록의 위치를 직접 받음)."
    for row in rows[1:]:
        if row["name"] != name_of_the_student:
            continue
        color = RED
        if row["passes"] == "True":
            color = GREEN
        percent = float(row["share_of_successes"]) * PERCENT
        percent_when_covered = float(row["share_with_covered_cameras"]) * PERCENT
        return [
            RowOfACard("student", color, f"300번 가운데 {percent:.1f}% 성공(카메라만 봄)."),
            RowOfACard("teacher", LESS_DARK, words_of_the_teacher),
            RowOfACard("가리면", LESS_DARK, f"50번 가운데 {percent_when_covered:.0f}% 성공."),
            RowOfACard("기준", BLUE, "student가 teacher보다 10%p 넘게 낮지 않으면 통과."),
        ]
    raise ValueError(f"표에 그 student가 없습니다: {name_of_the_student}")


def main() -> None:
    parser = argparse.ArgumentParser(description="카메라를 보는 student의 영상을 만든다.")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    file_of_the_student = arguments.student / NAME_OF_THE_STUDENT_FILE
    panels = [
        PanelOfTheStudent(arguments.teacher, file_of_the_student, "카메라로 보며 함", is_covered=False),
        PanelOfTheStudent(arguments.teacher, file_of_the_student, "카메라를 일부러 가림", is_covered=True),
    ]
    video = ExplainedVideo(arguments.output)
    first_rows = [
        RowOfACard("무엇", LESS_DARK, "카메라의 그림과 관절의 각도만 받는 student 정책이 블록을 옮깁니다."),
        RowOfACard("다른 점", BLUE, "왼쪽과 오른쪽은 같은 정책입니다. 오른쪽은 두 카메라를 일부러 가렸습니다."),
        RowOfACard("정상이면", GREEN, "왼쪽은 상자에 넣고, 오른쪽은 넣지 못함(보고 한다는 증거)"),
        RowOfACard("문제이면", RED, "왼쪽이 넣지 못하거나, 오른쪽이 가려도 넣음"),
    ]
    video.add(card(HEADING, first_rows), seconds=SECONDS_OF_THE_FIRST_CARD)
    add_one_trial_on_each_place(video, panels, HEADING)
    last_rows = rows_of_the_last_card(arguments.table, arguments.student.name)
    video.add(card("결과: 카메라만 보고 넣기", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
