"""ROS 2로 돌린 팔의 기록에서 같은 시도 둘을 나란히 다시 그려, 설명이 들어간 영상을 만든다.

왼쪽은 지연을 모르는 정책, 오른쪽은 앞을 내다보는 정책이다. 신경망과 블록의 자리는 같다. 손이 블록에 닿는 때는 천천히
보이고, 왼쪽이 끝내 집지 못하는 나머지 시간은 빨리 넘긴다. 숫자는 모두 기록과 표에서 읽는다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_running_arm.py
          --before <지연을 모르는 정책으로 돌린 폴더> --after <앞을 내다보는 정책으로 돌린 폴더>
          --trial 16 --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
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
from motion_of_a_trial import MotionOfATrial, load_the_motion, places_of_the_block, pushed_distances_cm
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from scene_in_a_video import SceneInAVideo, ViewOfTheDesk
from so101_table_environment import SECONDS_OF_ONE_TRIAL, build_the_model_of_the_environment

HEADING = "ROS 2로 도는 팔: 지연을 셈에 넣기 전과 뒤"
WIDTH_OF_A_VIEW = 640
HEIGHT_OF_A_VIEW = 480
TOP_OF_THE_VIEWS = 126
VIEW_OF_THE_BLOCK = ViewOfTheDesk(point=(0.22, 0.06, 0.04), distance=0.62, turn=150.0, elevation=-30.0)
SECONDS_TO_HOLD_THE_END = 1.5
# 놓인 블록은 0.1mm쯤 흔들린다. 이보다 적게 움직인 것은 닿지 않은 것으로 본다.
DISTANCE_THAT_IS_A_TOUCH_CM = 0.05
# 블록이 이보다 멀리 밀리면(블록 하나의 너비) 문제로 본다.
DISTANCE_THAT_IS_A_PROBLEM_CM = 3.0
PERCENT = 100.0


@dataclass(frozen=True)
class PartOfTheVideo:
    """기록의 어느 때를 어떤 빠르기로 보이는가. speed가 0.25면 네 배 느리다."""

    first_second: float
    last_second: float
    speed: float
    words: str


class PanelOfAMotion:
    """영상의 반쪽: 기록 하나의 장면과 지금의 상태."""

    def __init__(self, model: mujoco.MjModel, motion: MotionOfATrial, title: str) -> None:
        self.title = title
        self._motion = motion
        self._pushed_cm = pushed_distances_cm(places_of_the_block(model, motion))
        self._second_of_the_success = motion.second_of_the_success()
        self._scene = SceneInAVideo(WIDTH_OF_A_VIEW, HEIGHT_OF_A_VIEW, VIEW_OF_THE_BLOCK)

    def picture_at(self, second: float) -> NDArray[numpy.uint8]:
        return self._scene.picture_of(self._motion.positions[self._motion.scene_at(second)])

    def words_and_color_at(self, second: float) -> tuple[str, tuple[int, int, int]]:
        if self._second_of_the_success is not None and second >= self._second_of_the_success:
            return "정상: 상자에 넣음", GREEN
        pushed_cm = float(self._pushed_cm[self._motion.scene_at(second)])
        if second >= SECONDS_OF_ONE_TRIAL - 0.5:
            return "문제: 40초가 지나도 넣지 못함", RED
        if numpy.isnan(pushed_cm):
            return "하는 중: 들어서 옮기기", BLUE
        if self._was_pushed_too_far_by(second):
            return "문제: 블록을 밀어 버림", RED
        if pushed_cm < DISTANCE_THAT_IS_A_TOUCH_CM:
            return "하는 중: 블록으로 가기", BLUE
        return "하는 중: 블록에 닿음", BLUE

    def words_about_the_push_at(self, second: float) -> str:
        pushed_cm = self._pushed_cm[: self._motion.scene_at(second) + 1]
        return f"블록이 책상 위에서 밀린 거리: 가장 멀 때 {numpy.nanmax(pushed_cm):.1f}cm"

    def second_of_the_success(self) -> float | None:
        return self._second_of_the_success

    def _was_pushed_too_far_by(self, second: float) -> bool:
        pushed_cm = self._pushed_cm[: self._motion.scene_at(second) + 1]
        return bool(numpy.nanmax(pushed_cm) > DISTANCE_THAT_IS_A_PROBLEM_CM)


def parts_for(second_of_the_success: float) -> list[PartOfTheVideo]:
    """손이 블록에 닿을 무렵은 천천히, 넣을 때까지는 제 빠르기로, 그 뒤는 빨리 보인다."""
    return [
        PartOfTheVideo(0.0, 0.8, 0.5, "두 배 느리게"),
        PartOfTheVideo(0.8, 1.8, 0.2, "다섯 배 느리게"),
        PartOfTheVideo(1.8, second_of_the_success + 0.3, 1.0, "제 빠르기"),
        PartOfTheVideo(second_of_the_success + 0.3, float(SECONDS_OF_ONE_TRIAL), 10.0, "열 배 빠르게"),
    ]


def moments_of(parts: list[PartOfTheVideo]) -> Iterator[tuple[float, str]]:
    """영상의 한 장마다: 보일 기록의 시각과, 빠르기를 알리는 글."""
    for part in parts:
        number_of_frames = round((part.last_second - part.first_second) / part.speed * FRAMES_PER_SECOND)
        for index in range(number_of_frames):
            yield part.first_second + index * part.speed / FRAMES_PER_SECOND, part.words


def frame_at(panels: list[PanelOfAMotion], second: float, words_of_the_speed: str) -> NDArray[numpy.uint8]:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(27))
    words = f"볼 곳: 손이 빨간 블록에 닿을 때 블록이 밀리는가 | 정책이 깨어나고 {second:.1f}초 | {words_of_the_speed}"
    pen.text((14, 46), words, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * WIDTH_OF_A_VIEW
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        picture.paste(Image.fromarray(panel.picture_at(second)), (left, TOP_OF_THE_VIEWS))
        words_of_the_state, color = panel.words_and_color_at(second)
        top = TOP_OF_THE_VIEWS + HEIGHT_OF_A_VIEW + 8
        box = (left + 6, top, left + WIDTH_OF_A_VIEW - 6, top + 56)
        draw_a_filled_label(pen, box, words_of_the_state, color, bold_font(27))
        pen.text((left + 14, top + 66), panel.words_about_the_push_at(second), fill=WHITE, font=regular_font(23))
    return numpy.asarray(picture)


def numbers_of(folder: Path) -> tuple[int, int, float]:
    """성공한 수, 시도한 수, 그림이 찍힌 때부터 목표가 나갈 때까지의 가운데값(ms)."""
    with (folder / "trials.csv").open(encoding="utf-8", newline="") as file:
        trials = list(csv.DictReader(file))
    with (folder / "pictures_to_motors.csv").open(encoding="utf-8", newline="") as file:
        delays_ms = [float(row["picture_to_motor_ms"]) for row in csv.DictReader(file)]
    successes = sum(trial["is_success"] == "True" for trial in trials)
    return successes, len(trials), float(numpy.median(delays_ms))


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇",
            LESS_DARK,
            "같은 신경망이 카메라를 보며 같은 자리의 블록을 옮깁니다. ROS 2로 실제 시간에 돌린 기록입니다.",
        ),
        RowOfACard(
            "다른 점", BLUE, "왼쪽은 그림이 찍힌 순간의 팔을 보고, 오른쪽은 목표가 모터에 닿을 때의 팔을 셈해서 봅니다."
        ),
        RowOfACard("정상이면", GREEN, "블록이 거의 밀리지 않고 들려, 초록 상자에 들어감"),
        RowOfACard("문제이면", RED, "손이 블록을 밀어 버리고 끝내 집지 못함"),
    ]


def rows_of_the_last_card(before: Path, after: Path) -> list[RowOfACard]:
    successes_before, trials_before, delay_before_ms = numbers_of(before)
    successes_after, trials_after, delay_after_ms = numbers_of(after)
    percent_before = successes_before / trials_before * PERCENT
    percent_after = successes_after / trials_after * PERCENT
    return [
        RowOfACard(
            "왼쪽",
            RED,
            f"{trials_before}번 가운데 {successes_before}번 넣음({percent_before:.0f}%). 지연 {delay_before_ms:.0f}ms.",
        ),
        RowOfACard(
            "오른쪽",
            GREEN,
            f"{trials_after}번 가운데 {successes_after}번 넣음({percent_after:.0f}%). 지연 {delay_after_ms:.0f}ms.",
        ),
        RowOfACard(
            "뜻",
            BLUE,
            "지연은 그대로입니다. 그동안 팔이 어디까지 갈지 셈해서 정책에 주면, 다시 배우지 않아도 집습니다.",
        ),
        RowOfACard("한계", LESS_DARK, "시뮬레이션의 팔입니다. 실제 팔에서는 아직 돌리지 않았습니다."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="지연을 셈에 넣기 전과 뒤의 영상을 만든다")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--trial", type=int, required=True, help="두 폴더에 motion_<번호>.npz로 있는 시도")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    model = build_the_model_of_the_environment()
    name_of_the_motion = f"motion_{arguments.trial}.npz"
    panels = [
        PanelOfAMotion(model, load_the_motion(arguments.before / name_of_the_motion), "지연을 모르는 정책"),
        PanelOfAMotion(model, load_the_motion(arguments.after / name_of_the_motion), "앞을 내다보는 정책"),
    ]
    second_of_the_success = panels[1].second_of_the_success()
    if second_of_the_success is None:
        raise ValueError("오른쪽 시도가 성공하지 않았습니다. 다른 시도를 고르십시오.")
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING, rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    for second, words in moments_of(parts_for(second_of_the_success)):
        last_frame = frame_at(panels, second, words)
        video.add(last_frame)
    video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    last_rows = rows_of_the_last_card(arguments.before, arguments.after)
    video.add(card("결과: 지연을 셈에 넣기 전과 뒤", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
