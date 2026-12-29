"""길잡이를 켠 조종 창을 스텝마다 그대로 읽어, 설명이 들어간 영상을 만든다.

조종할 때와 같은 코드가 창을 그린다(collection_in_the_window.py, window_of_the_teleoperation.py). 키는 사람이 아니라
길잡이를 따르는 사람의 모형(person_who_follows_the_guide.py)이 누른다. 사람이 조종한 영상이 아니다.

영상의 위쪽은 창에 그려진 것 그대로다(창의 글은 MuJoCo의 글꼴이라 영어다). 아래 띠에는 지금의 단계와, 사람의 모형과
길잡이가 저마다 누르는 키를 한글로 적는다. 파랑은 하는 중, 초록은 정상, 빨강은 문제다
(explanation_of_the_guide_in_the_window.py). 첫 화면에는 무엇을 보는 영상인지를, 마지막 화면에는 결과를 적는다.

블록 자리 다섯 곳에서 한 번씩 성공할 때까지 돈다. 끝나면 남긴 시도들을 검사하고(check_the_recorded_attempts.py)
다시 돌려(replay_the_recorded_attempts.py), 그 결과와 남긴 기록에서 센 숫자를 마지막 화면에 적는다.

스텝마다 창을 읽느라 실제 시간에 맞춰 돌지 않는다. 그래서 남긴 시도의 실제 시간(seconds_on_the_clock)은 조종의 박자가
아니다. 영상은 한 스텝을 한 장으로 적어 실제 시간대로(1초에 30장) 보인다.

창을 띄우므로 화면이 있어야 한다. 화면이 없는 PC에서는 가상 화면 위에서 돌린다.
실행: xvfb-run -a -s '-screen 0 1600x900x24' python make_the_video_of_the_guide_in_the_window.py
          --folder <시도를 남길 새 폴더> --output <영상 파일>
"""

import argparse
import subprocess
import sys
from pathlib import Path

import glfw
import mujoco
import numpy
from collection_in_the_window import STAGE_FINISHED, STAGE_RUNNING, STAGE_SHOWING_THE_RESULT, CollectionInTheWindow
from explained_video import (
    DARK,
    HEIGHT_OF_THE_VIDEO,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    ExplainedVideo,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from explanation_of_the_guide_in_the_window import (
    HEADING_OF_THE_RESULT,
    HEADING_OF_THE_VIDEO,
    MomentOfTheCollection,
    WordsOnTheBand,
    rows_of_the_first_card,
    rows_of_the_last_card,
    summary_of,
    words_on_the_band,
)
from hand_command_from_keys import KEY_SPACE
from person_who_follows_the_guide import PersonWhoFollowsTheGuide, keys_the_person_holds_for
from PIL import Image, ImageDraw
from recorded_attempts import files_of_the_attempts, load_the_attempt
from session_of_attempts import SessionOfAttempts
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from so101_table_scene import places_of_the_block
from window_of_the_teleoperation import WindowOfTheTeleoperation

WIDTH_OF_THE_WINDOW = 1440
HEIGHT_OF_THE_WINDOW = 720
NUMBER_OF_COLORS = 3
# 창(가로와 세로가 2 대 1)을 영상의 폭에 맞춰 줄인 높이. 남는 아래쪽이 띠다.
HEIGHT_OF_THE_WINDOW_ON_THE_VIDEO = WIDTH_OF_THE_VIDEO * HEIGHT_OF_THE_WINDOW // WIDTH_OF_THE_WINDOW
EDGE_OF_THE_BAND = 6
TOP_OF_THE_STATE = HEIGHT_OF_THE_WINDOW_ON_THE_VIDEO + 5
HEIGHT_OF_THE_STATE = 42
TOP_OF_THE_KEYS = TOP_OF_THE_STATE + HEIGHT_OF_THE_STATE + 3
LEFT_EDGE_OF_THE_KEYS = 14
SIZE_OF_THE_STATE = 25
SIZE_OF_THE_KEYS = 19
# 화면에 내보낸 뒤에 그리던 판에 무엇이 남는지는 그리는 장치마다 다르다. 같은 것을 두 번 그려 두 판을 같게 만든다.
DRAWINGS_BEFORE_READING = 2
# 실패가 이어져도 끝나게 하는 상한. 시도 하나는 길어야 1,200스텝이고 결과를 45스텝 동안 보여 준다.
ATTEMPTS_ALLOWED_FOR_ONE_SUCCESS = 2
MOST_STEPS_OF_ONE_ATTEMPT_ON_THE_VIDEO = 1300
NAME_OF_THE_OPERATOR = "model_of_a_person"
NAMES_OF_THE_TOOLS_THAT_LOOK_AT_THE_RECORDS = ("check_the_recorded_attempts.py", "replay_the_recorded_attempts.py")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="길잡이를 켠 조종 창을 읽어 설명이 들어간 영상을 만든다.")
    parser.add_argument("--folder", type=Path, required=True, help="시도의 기록을 남길 새 폴더")
    parser.add_argument("--output", type=Path, required=True, help="영상 파일(.mp4)")
    return parser.parse_args()


def picture_of_the_window(collection: CollectionInTheWindow, window: WindowOfTheTeleoperation) -> numpy.ndarray:
    """창을 다시 그리게 하고, 그려진 것을 그대로 읽어 돌려준다(위가 첫 줄인 그림)."""
    for _ in range(DRAWINGS_BEFORE_READING):
        # 그린 지 오래된 것으로 해 두면 이번 스텝의 시간이 지났어도 건너뛰지 않고 그린다.
        collection.time_of_the_last_drawing = 0.0
        collection.draw_if_there_is_time()
    width, height = glfw.get_framebuffer_size(window.window)
    pixels = numpy.zeros((height, width, NUMBER_OF_COLORS), dtype=numpy.uint8)
    glfw.swap_buffers(window.window)
    mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0, 0, width, height), window.context)
    return numpy.flipud(pixels)


def moment_of(collection: CollectionInTheWindow, keys_of_the_person: frozenset[str]) -> MomentOfTheCollection:
    """방금 진행한 스텝의 상태를, 띠의 글을 정하는 쪽이 받는 꼴로 옮긴다."""
    attempt = collection.attempt
    information = attempt.last_information
    block_is_in_the_box = (
        bool(information.get("is_between_the_walls", False))
        and bool(information.get("is_below_the_rim", False))
        and bool(information.get("is_released_by_the_arm", False))
    )
    return MomentOfTheCollection(
        number_of_the_place=attempt.number_of_the_place,
        is_showing_the_result=collection.stage == STAGE_SHOWING_THE_RESULT,
        outcome=attempt.outcome,
        attempt_has_started=attempt.has_started,
        block_is_in_the_box=block_is_in_the_box,
        advice=collection.advice_to_show(),
        keys_of_the_person=keys_of_the_person,
    )


class FramesOfTheVideo:
    """창에서 읽은 그림 아래에 띠를 붙여 영상의 한 장을 만든다. 글꼴은 한 번만 읽어 둔다."""

    def __init__(self) -> None:
        self.font_of_the_state = bold_font(SIZE_OF_THE_STATE)
        self.font_of_the_keys = regular_font(SIZE_OF_THE_KEYS)

    def frame_of(self, picture_from_the_window: numpy.ndarray, words: WordsOnTheBand) -> numpy.ndarray:
        frame = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
        size_on_the_video = (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_WINDOW_ON_THE_VIDEO)
        window_on_the_video = Image.fromarray(picture_from_the_window).resize(size_on_the_video, Image.LANCZOS)
        frame.paste(window_on_the_video, (0, 0))
        pen = ImageDraw.Draw(frame)
        box_of_the_state = (
            EDGE_OF_THE_BAND,
            TOP_OF_THE_STATE,
            WIDTH_OF_THE_VIDEO - EDGE_OF_THE_BAND,
            TOP_OF_THE_STATE + HEIGHT_OF_THE_STATE,
        )
        draw_a_filled_label(pen, box_of_the_state, words.state, words.color, self.font_of_the_state)
        pen.text((LEFT_EDGE_OF_THE_KEYS, TOP_OF_THE_KEYS), words.keys, fill=WHITE, font=self.font_of_the_keys)
        return numpy.asarray(frame)


def film_the_collection(
    collection: CollectionInTheWindow, window: WindowOfTheTeleoperation, video: ExplainedVideo, most_steps: int
) -> None:
    """세션이 끝날 때까지 한 스텝씩 진행하며, 스텝마다 창을 읽어 영상에 한 장을 더한다."""
    frames = FramesOfTheVideo()
    person = PersonWhoFollowsTheGuide()
    for _ in range(most_steps):
        keys_of_the_person: frozenset[str] = frozenset()
        presses: list[str] = []
        if collection.stage == STAGE_RUNNING:
            advice = collection.advice_to_show()
            keys_of_the_person = keys_the_person_holds_for(advice)
            presses = person.presses_for(advice)
        window.keys_held = set(keys_of_the_person)
        collection.advance(presses)
        if collection.stage == STAGE_FINISHED:
            return
        if KEY_SPACE in presses:
            keys_of_the_person = keys_of_the_person | frozenset({KEY_SPACE})
        words = words_on_the_band(moment_of(collection, keys_of_the_person))
        video.add(frames.frame_of(picture_of_the_window(collection, window), words))
    print(f"[영상] {most_steps}스텝이 지나도 세션이 끝나지 않아 멈춥니다.", flush=True)


def records_pass_the_check_and_the_replay(folder: Path) -> bool:
    """남긴 시도들을 검사하고 다시 돌린다. 두 도구의 글은 화면에 그대로 찍힌다. 둘 다 통과했는지를 돌려준다."""
    folder_of_this_file = Path(__file__).resolve().parent
    both_passed = True
    for name_of_the_tool in NAMES_OF_THE_TOOLS_THAT_LOOK_AT_THE_RECORDS:
        sys.stdout.flush()
        command = [sys.executable, str(folder_of_this_file / name_of_the_tool), "--folder", str(folder)]
        finished = subprocess.run(command, check=False)
        if finished.returncode != 0:
            both_passed = False
    return both_passed


def print_what_the_guide_did(folder: Path) -> None:
    """시도마다 길잡이가 키를 대신 누른 스텝의 수를 찍는다(기록의 facts에서 읽는다)."""
    for file in files_of_the_attempts(folder):
        facts = load_the_attempt(file).facts
        print(
            f"[길잡이] 시도 {facts['number_of_the_attempt']}(자리 {facts['number_of_the_place']}, {facts['outcome']}): "
            f"턱을 돌린 스텝 {len(facts['steps_where_the_guide_turned_the_jaws'])}개, "
            f"손을 옮긴 스텝 {len(facts['steps_where_the_guide_moved_the_hand'])}개",
            flush=True,
        )


def main() -> None:
    arguments = parsed_arguments()
    arguments.folder.mkdir(parents=True, exist_ok=False)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    number_of_successes_wanted = len(places_of_the_block())
    most_attempts = number_of_successes_wanted * ATTEMPTS_ALLOWED_FOR_ONE_SUCCESS

    model = build_the_model_of_the_environment()
    session = SessionOfAttempts(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        arguments.folder,
        name_of_the_operator=NAME_OF_THE_OPERATOR,
        number_of_successes_wanted=number_of_successes_wanted,
        most_attempts=most_attempts,
    )
    window = WindowOfTheTeleoperation(model, width=WIDTH_OF_THE_WINDOW, height=HEIGHT_OF_THE_WINDOW)
    # 영상은 본인 데스크톱(WSL)의 창과 같은 모습으로 남긴다. 그 창은 GPU 없이 그려져 그림자를 끈다.
    window.turn_the_shadows(shadows_are_on=False)
    print(
        f"[영상] 창 {WIDTH_OF_THE_WINDOW}×{HEIGHT_OF_THE_WINDOW}, 그리는 장치: {window.name_of_the_renderer()}",
        flush=True,
    )
    collection = CollectionInTheWindow(
        session, window, keys_come_from_the_script=False, starts_with_practice=False, guide_is_on=True
    )

    video = ExplainedVideo(arguments.output)
    video.add(card(HEADING_OF_THE_VIDEO, rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    film_the_collection(collection, window, video, most_attempts * MOST_STEPS_OF_ONE_ATTEMPT_ON_THE_VIDEO)
    window.close()

    print_what_the_guide_did(arguments.folder)
    records_are_sound = records_pass_the_check_and_the_replay(arguments.folder)
    attempts = [load_the_attempt(file) for file in files_of_the_attempts(arguments.folder)]
    last_rows = rows_of_the_last_card(
        summary_of(attempts), number_of_successes_wanted=number_of_successes_wanted, records_are_sound=records_are_sound
    )
    video.add(card(HEADING_OF_THE_RESULT, last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
