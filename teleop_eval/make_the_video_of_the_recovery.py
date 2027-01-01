"""행동 트리로 블록을 넣는 도중에 고장이 난 기록을 다시 그려, 설명이 들어간 영상을 만든다.

왼쪽은 책상의 장면, 오른쪽은 감독이 알린 시스템의 상태와 트리가 하는 일, 아래는 상태가 바뀌어 온 띠다. 초록은 정상,
빨강은 문제, 파랑은 하는 중이다. 숫자와 상태는 모두 기록과 표에서 읽는다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/make_the_video_of_the_recovery.py
          --task <블록을 넣은 폴더. block_<번호>.npz가 있어야 한다> --blocks 2 12 14
          --faults <faults.csv> --output <영상 파일>
"""

import argparse
import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy
from draw_the_recovery import NAMES_OF_THE_FAULTS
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
    lines_that_fit,
    regular_font,
)
from numpy.typing import NDArray
from outcomes_of_the_blocks import (
    NAME_OF_THE_TABLE_OF_THE_BLOCKS,
    NAME_OF_THE_TABLE_OF_THE_FAULTS,
    blocks_with_a_fault,
    read_the_outcomes,
)
from PIL import Image, ImageDraw
from scene_in_a_video import SceneInAVideo, ViewOfTheDesk
from work_on_one_block import (
    LEAF_THAT_DRIVES,
    LEAF_THAT_PUTS_THE_BLOCK,
    READY,
    RECOVERING,
    RUNNING,
    WorkOnOneBlock,
    load_the_work,
)

HEADING = "고장이 나도 블록을 끝까지 넣기: 감독과 행동 트리"
WIDTH_OF_THE_VIEW = 760
HEIGHT_OF_THE_VIEW = 520
TOP_OF_THE_VIEW = 88
LEFT_OF_THE_WORDS = 780
RIGHT_OF_THE_WORDS = 1266
TOP_OF_THE_BAND = 646
BOTTOM_OF_THE_BAND = 674
VIEW_FROM_A_LITTLE_FARTHER = ViewOfTheDesk(point=(0.19, 0.06, 0.09), distance=0.70, turn=150.0, elevation=-28.0)
SECONDS_TO_HOLD_THE_END = 1.0
WORDS_OF_THE_LEAVES = {
    "SystemIsReady": "모두 멀쩡한지 봄",
    "MoveToTheStartPose": "시작 자세로 감(물고 있으면 내려놓고)",
    "PutANewBlock": "블록을 놓음",
    "PolicyPutsTheBlockIntoTheBox": "정책이 집어 넣음",
}
COLORS_OF_THE_STATES = {READY: GREEN, RUNNING: BLUE, RECOVERING: RED}
WORDS_OF_THE_STATES = {
    READY: "정상: 준비됨",
    RUNNING: "하는 중: 정책이 팔을 움직임",
    RECOVERING: "문제: 고장. 되살리는 중",
}


@dataclass(frozen=True)
class FaultInTheVideo:
    name: str
    second: float


@dataclass(frozen=True)
class Clip:
    """영상의 한 도막: 블록 하나에 들인 일과 그 도중에 난 고장."""

    block: int
    work: WorkOnOneBlock
    fault: FaultInTheVideo

    def first_second(self) -> float:
        return self.work.first_second_of(LEAF_THAT_PUTS_THE_BLOCK)

    def last_second(self) -> float:
        return float(self.work.seconds[-1])


def words_and_color_of_the_system(clip: Clip, second: float) -> tuple[str, tuple[int, int, int]]:
    in_the_box_at = clip.work.second_in_the_box()
    if in_the_box_at is not None and second >= in_the_box_at:
        return "정상: 상자에 넣음", GREEN
    state = clip.work.state_at(second).state
    return WORDS_OF_THE_STATES[state], COLORS_OF_THE_STATES[state]


def second_of_the_recovery(clip: Clip) -> float:
    """고장 때문에 되살리던 일이 끝난 때."""
    for span in clip.work.states:
        if span.state == RECOVERING and span.last_second > clip.fault.second:
            return span.last_second
    raise ValueError(f"{clip.block}번째 블록의 기록에 되살리는 동안이 없습니다")


def frame_at(scene: SceneInAVideo, clip: Clip, second: float) -> NDArray[numpy.uint8]:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), HEADING, fill=WHITE, font=bold_font(27))
    seconds_passed = second - clip.first_second()
    words = f"볼 곳: 오른쪽 위가 빨강이 되면 팔이 그 자리에 서는가 | 블록을 놓고 {seconds_passed:.1f}초 | 제 빠르기"
    pen.text((14, 48), words, fill=YELLOW, font=regular_font(21))
    positions = clip.work.positions[clip.work.scene_at(second)]
    picture.paste(Image.fromarray(scene.picture_of(positions)), (0, TOP_OF_THE_VIEW))
    draw_the_system(pen, clip, second)
    draw_the_tree(pen, clip, second)
    draw_the_fault(pen, clip, second)
    draw_the_band(pen, clip, second)
    return numpy.asarray(picture)


def draw_the_system(pen: ImageDraw.ImageDraw, clip: Clip, second: float) -> None:
    pen.text((LEFT_OF_THE_WORDS, 92), "시스템의 상태(감독이 알린 것)", fill=LIGHT_GRAY, font=bold_font(21))
    words, color = words_and_color_of_the_system(clip, second)
    draw_a_filled_label(pen, (LEFT_OF_THE_WORDS, 124, RIGHT_OF_THE_WORDS, 176), words, color, bold_font(25))
    why = clip.work.state_at(second).why
    width = RIGHT_OF_THE_WORDS - LEFT_OF_THE_WORDS
    for number, line in enumerate(lines_that_fit(f"까닭: {why}", regular_font(20), width)[:2]):
        pen.text((LEFT_OF_THE_WORDS, 184 + 27 * number), line, fill=WHITE, font=regular_font(20))


def draw_the_tree(pen: ImageDraw.ImageDraw, clip: Clip, second: float) -> None:
    pen.text((LEFT_OF_THE_WORDS, 252), "하는 일(행동 트리)", fill=LIGHT_GRAY, font=bold_font(21))
    place = clip.work.leaf_at(second)
    leaf_now = clip.work.leaves[place]
    for number, (leaf, words) in enumerate(WORDS_OF_THE_LEAVES.items()):
        top = 284 + 40 * number
        words_of_the_row = words
        if leaf == LEAF_THAT_DRIVES:
            words_of_the_row = f"{words} (시도 {max(1, clip.work.attempts[place])})"
        if leaf == leaf_now:
            box = (LEFT_OF_THE_WORDS, top, RIGHT_OF_THE_WORDS, top + 36)
            draw_a_filled_label(pen, box, words_of_the_row, BLUE, bold_font(21))
        else:
            pen.text((LEFT_OF_THE_WORDS + 14, top + 4), words_of_the_row, fill=LIGHT_GRAY, font=regular_font(21))


def draw_the_fault(pen: ImageDraw.ImageDraw, clip: Clip, second: float) -> None:
    recovered_at = second_of_the_recovery(clip)
    if second < clip.fault.second:
        name, color, words = "이제 곧 낸다", LESS_DARK, ""
    elif second < recovered_at:
        name, color, words = clip.fault.name, RED, f"고장 난 지 {second - clip.fault.second:.1f}초"
    else:
        seconds_it_took = recovered_at - clip.fault.second
        name, color, words = f"{clip.fault.name}: 되살아남", GREEN, f"{seconds_it_took:.1f}초 만에 사람 없이 되살아남"
    pen.text((LEFT_OF_THE_WORDS, 462), "일부러 낸 고장", fill=LIGHT_GRAY, font=bold_font(21))
    draw_a_filled_label(pen, (LEFT_OF_THE_WORDS, 494, RIGHT_OF_THE_WORDS, 546), name, color, bold_font(25))
    pen.text((LEFT_OF_THE_WORDS, 556), words, fill=WHITE, font=regular_font(22))


def draw_the_band(pen: ImageDraw.ImageDraw, clip: Clip, second: float) -> None:
    """블록을 놓은 때부터 끝까지의 상태를 색으로 이은 띠. 흰 줄이 지금이다."""
    first, last = clip.first_second(), clip.last_second()

    def place_of(moment: float) -> int:
        share = (min(max(moment, first), last) - first) / (last - first)
        return round(14 + share * (WIDTH_OF_THE_VIDEO - 28))

    in_the_box_at = clip.work.second_in_the_box()
    for span in clip.work.states:
        color = COLORS_OF_THE_STATES[span.state]
        pen.rectangle(
            (place_of(span.first_second), TOP_OF_THE_BAND, place_of(span.last_second), BOTTOM_OF_THE_BAND), fill=color
        )
    if in_the_box_at is not None:
        pen.rectangle((place_of(in_the_box_at), TOP_OF_THE_BAND, place_of(last), BOTTOM_OF_THE_BAND), fill=GREEN)
    place_of_the_fault = place_of(clip.fault.second)
    pen.text((place_of_the_fault - 20, TOP_OF_THE_BAND - 30), "고장", fill=WHITE, font=bold_font(20))
    pen.line((place_of_the_fault, TOP_OF_THE_BAND - 6, place_of_the_fault, BOTTOM_OF_THE_BAND), fill=WHITE, width=2)
    place_of_now = place_of(second)
    pen.line((place_of_now, TOP_OF_THE_BAND - 8, place_of_now, BOTTOM_OF_THE_BAND + 8), fill=WHITE, width=5)
    words = "초록: 정상   파랑: 정책이 움직이는 중   빨강: 고장. 팔은 서 있고 저절로 되살아나는 중"
    pen.text((14, BOTTOM_OF_THE_BAND + 12), words, fill=LIGHT_GRAY, font=regular_font(20))


def clip_of(task: Path, block: int) -> Clip:
    work = load_the_work(task / f"block_{block}.npz")
    with (task / NAME_OF_THE_TABLE_OF_THE_FAULTS).open(encoding="utf-8", newline="") as file:
        rows = {int(row["block"]): row for row in csv.DictReader(file)}
    second = work.first_second_of(LEAF_THAT_DRIVES) + float(rows[block]["seconds_after_the_policy_woke"])
    return Clip(block, work, FaultInTheVideo(NAMES_OF_THE_FAULTS[rows[block]["fault"]], second))


def rows_of_the_first_card(clips: Sequence[Clip]) -> list[RowOfACard]:
    names = ", ".join(clip.fault.name for clip in clips)
    return [
        RowOfACard(
            "무엇", LESS_DARK, f"블록을 상자에 넣는 도중에 고장을 일부러 냅니다: {names}. 기록을 다시 그린 것입니다."
        ),
        RowOfACard("정상이면", GREEN, "팔이 그 자리에 서고, 사람 없이 되살아나, 블록을 이어서 상자에 넣음"),
        RowOfACard("문제이면", RED, "고장 뒤에도 팔이 움직이거나, 블록을 넣지 못한 채 끝남"),
        RowOfACard("볼 곳", BLUE, "오른쪽 위의 상태(빨강이 고장)와, 그때 왼쪽의 팔이 서는지"),
    ]


def rows_of_the_last_card(task: Path, faults: Path) -> list[RowOfACard]:
    outcomes = read_the_outcomes(task / NAME_OF_THE_TABLE_OF_THE_BLOCKS)
    broken_blocks = blocks_with_a_fault(task / NAME_OF_THE_TABLE_OF_THE_FAULTS)
    in_the_box = sum(outcome.is_in_the_box for outcome in outcomes)
    with faults.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    came_back = sum(row["time_to_be_ready_s"] != "" for row in rows)
    # '길어야'와 '멀어야'라고 적으므로 올림한다.
    slowest_ms = math.ceil(max(float(row["time_to_stop_the_arm_ms"]) for row in rows))
    farthest_mm = math.ceil(max(float(row["distance_the_hand_went_mm"]) for row in rows))
    return [
        RowOfACard(
            "블록",
            GREEN,
            f"{len(outcomes)}개 가운데 {in_the_box}개를 넣음. {len(broken_blocks)}개는 도중에 고장이 났습니다.",
        ),
        RowOfACard(
            "고장",
            GREEN,
            f"일곱 가지를 {len(rows)}번 내어 {came_back}번 되살아남. 팔은 길어야 {slowest_ms}ms 만에 섰고,"
            f" 손끝은 멀어야 {farthest_mm}mm 더 갔습니다.",
        ),
        RowOfACard(
            "뜻", BLUE, "멈추는 일은 제어기가, 되살리는 일은 감독이, 다시 하는 일은 행동 트리가 나누어 맡습니다."
        ),
        RowOfACard("한계", LESS_DARK, "시뮬레이션의 팔입니다. 실제 팔에서는 아직 돌리지 않았습니다."),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="고장이 나고 되살아나 일을 마치는 영상을 만든다")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--blocks", type=int, nargs="+", required=True)
    parser.add_argument("--faults", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    clips = [clip_of(arguments.task, block) for block in arguments.blocks]
    scene = SceneInAVideo(WIDTH_OF_THE_VIEW, HEIGHT_OF_THE_VIEW, VIEW_FROM_A_LITTLE_FARTHER)
    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING, rows_of_the_first_card(clips)), seconds=SECONDS_OF_THE_FIRST_CARD)
    for clip in clips:
        number_of_frames = round((clip.last_second() - clip.first_second()) * FRAMES_PER_SECOND)
        for index in range(number_of_frames):
            last_frame = frame_at(scene, clip, clip.first_second() + index / FRAMES_PER_SECOND)
            video.add(last_frame)
        video.add(last_frame, seconds=SECONDS_TO_HOLD_THE_END)
    video.add(
        card("결과: 고장이 나도 블록을 끝까지 넣기", rows_of_the_last_card(arguments.task, arguments.faults)),
        seconds=SECONDS_OF_THE_LAST_CARD,
    )
    video.close()


if __name__ == "__main__":
    main()
