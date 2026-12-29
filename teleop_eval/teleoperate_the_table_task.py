"""과제 환경(블록을 집어 상자에 넣기)에서 시범을 모은다. 키보드로 조종하거나, 정해 둔 동작의 조종자에게 맡긴다.

사용
  python teleoperate_the_table_task.py --operator keys --output-folder <새 폴더> --successes 25
  python teleoperate_the_table_task.py --operator script --output-folder <새 폴더> --successes 5
  python teleoperate_the_table_task.py --operator script --window --output-folder <새 폴더> --successes 5

--operator keys     창을 띄우고 사람이 키보드로 조종한다. 처음은 연습이다(남기지 않는다).
                    Enter를 누르면 모으기를 시작한다.
--operator script   정해 둔 동작의 조종자가 키를 누른다. 창 없이, 계산이 되는 만큼 빨리 돈다.
                    --window를 주면 창을 띄워 실제 시간에 맞춰 보여 준다(키보드로 조종하기 전에 한 번 보는 용도다).

창의 키
  화살표: 손을 앞, 뒤, 왼쪽, 오른쪽으로    W, S: 위, 아래    A, D: 그리퍼 돌리기    Space: 그리퍼 열기/닫기
  Enter: 연습을 끝내고 모으기 시작(결과가 떠 있을 때는 바로 다음 시도로)
  Backspace: 이 시도를 버리고 다시    Esc: 끝내기

사람이 조종할 때는 길잡이가 켜진다(--no-guide로 끈다). 길잡이는 일곱 단계 가운데 지금 단계, 누를 키, 손이 갈 자리까지
남은 거리를 창의 왼쪽 아래에 찍고, 손이 갈 자리를 노란 공으로 그린다. 어느 방향으로 1.5cm 안까지 가서 그 방향의 키를
놓으면 길잡이가 마저 맞춘다. 그리퍼의 방향(A, D)도 길잡이가 맞춘다. 그리퍼를 여닫는 Space는 사람이 누른다.
키가 60초 동안 오지 않으면 터미널에 알리고, 300초 동안 오지 않으면 끝낸다.

한 시도는 처음 키를 누른 때부터 40초다. 블록이 상자 안에 1초 동안 있으면 성공으로 끝난다.
한 스텝이라도 진행한 시도는 결과와 상관없이 모두 --output-folder에 남는다(recorded_attempts.py).
"""

import argparse
import json
import time
from pathlib import Path

from recorded_attempts import NAME_OF_THE_TABLE_OF_ATTEMPTS
from scripted_operator_of_the_table_task import ScriptedOperator, what_the_operator_sees
from session_of_attempts import WORDS_OF_THE_OUTCOMES_IN_KOREAN, SessionOfAttempts, line_of_the_result_of
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from watch_for_an_absent_operator import SECONDS_WITHOUT_A_KEY_BEFORE_ENDING, SECONDS_WITHOUT_A_KEY_BEFORE_TELLING

OPERATOR_KEYS = "keys"
OPERATOR_SCRIPT = "script"
NAME_OF_THE_FACTS_OF_THE_SESSION = "session.json"

SUCCESSES_WANTED_BY_DEFAULT = 25
# 시도의 수의 상한은 바라는 성공 수의 몇 배로 둔다. 성공하지 못하는 시도가 이어져도 세션이 끝나게 한다.
ATTEMPTS_ALLOWED_FOR_ONE_SUCCESS = 4
WIDTH_OF_THE_WINDOW_BY_DEFAULT = 1440
HEIGHT_OF_THE_WINDOW_BY_DEFAULT = 720
SECONDS_PER_HOUR = 3600.0


def word_for_on_or_off(*, is_on: bool) -> str:
    if is_on:
        return "켬"
    return "끔"


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="과제 환경에서 시범을 모은다(키보드 조종 또는 정해 둔 동작).")
    parser.add_argument("--operator", choices=(OPERATOR_KEYS, OPERATOR_SCRIPT), required=True)
    parser.add_argument("--output-folder", type=Path, required=True, help="시도의 기록을 남길 새 폴더")
    parser.add_argument("--successes", type=int, default=SUCCESSES_WANTED_BY_DEFAULT, help="모을 성공한 시도의 수")
    parser.add_argument("--window", action="store_true", help="--operator script일 때에도 창을 띄운다")
    parser.add_argument("--no-practice", action="store_true", help="--operator keys일 때 연습 없이 바로 모은다")
    parser.add_argument(
        "--no-guide", action="store_true", help="--operator keys일 때 길잡이(누를 키와 남은 거리, 마저 맞추기)를 끈다"
    )
    parser.add_argument(
        "--seconds-without-a-key-before-telling",
        type=float,
        default=SECONDS_WITHOUT_A_KEY_BEFORE_TELLING,
        help="--operator keys일 때 키가 이만큼 오지 않으면 터미널에 알린다",
    )
    parser.add_argument(
        "--seconds-without-a-key-before-ending",
        type=float,
        default=SECONDS_WITHOUT_A_KEY_BEFORE_ENDING,
        help="--operator keys일 때 키가 이만큼 오지 않으면 세션을 끝낸다",
    )
    parser.add_argument("--window-width", type=int, default=WIDTH_OF_THE_WINDOW_BY_DEFAULT)
    parser.add_argument("--window-height", type=int, default=HEIGHT_OF_THE_WINDOW_BY_DEFAULT)
    return parser.parse_args()


def collect_without_a_window(session: SessionOfAttempts) -> None:
    """정해 둔 동작의 조종자로 창 없이 시도를 이어서 돌린다. 기다리지 않고 계산이 되는 만큼 빨리 돈다."""
    started = time.perf_counter()
    while not session.is_complete():
        attempt = session.begin_the_next_attempt()
        operator = ScriptedOperator(attempt.number_of_the_place, session.follower.settings)
        while not attempt.is_over():
            keys = operator.keys_for(what_the_operator_sees(attempt))
            attempt.step_with(
                keys.keys_held,
                space_was_pressed=keys.space_was_pressed,
                seconds_on_the_clock=time.perf_counter() - started,
            )
        session.close_the_attempt(attempt)
        print(line_of_the_result_of(attempt, session), flush=True)


def collect_in_a_window(
    session: SessionOfAttempts, arguments: argparse.Namespace, *, operator_is_the_script: bool
) -> dict[str, object]:
    """창을 띄워 시도를 이어서 돌리고, 창에서 잰 것(스텝의 수, 늦은 스텝의 수, 그리는 장치)을 돌려준다."""
    # 창의 모듈(GLFW, OpenGL)은 창을 띄울 때만 불러온다. 화면이 없는 곳에서도 --operator script는 돌아야 한다.
    from collection_in_the_window import CollectionInTheWindow
    from window_of_the_teleoperation import WindowOfTheTeleoperation

    window = WindowOfTheTeleoperation(
        session.environment.model, width=arguments.window_width, height=arguments.window_height
    )
    window.measure_the_drawing_and_choose_the_shadows(session.environment.data)
    name_of_the_renderer = window.name_of_the_renderer()
    starts_with_practice = not operator_is_the_script and not arguments.no_practice
    collection = CollectionInTheWindow(
        session,
        window,
        keys_come_from_the_script=operator_is_the_script,
        starts_with_practice=starts_with_practice,
        guide_is_on=not arguments.no_guide,
        seconds_without_a_key_before_telling=arguments.seconds_without_a_key_before_telling,
        seconds_without_a_key_before_ending=arguments.seconds_without_a_key_before_ending,
    )
    try:
        collection.run()
    finally:
        window.close()
    facts: dict[str, object] = {
        "number_of_steps_of_the_window": collection.pace.number_of_steps,
        "number_of_late_steps_of_the_window": collection.pace.number_of_late_steps,
        "renderer_of_the_window": name_of_the_renderer,
    }
    if not operator_is_the_script:
        facts.update(collection.facts_of_the_person())
    return facts


def write_the_facts_of_the_session(
    session: SessionOfAttempts,
    arguments: argparse.Namespace,
    seconds_on_the_clock: float,
    facts_of_the_window: dict[str, object],
) -> None:
    """세션의 사실들을 session.json에 쓰고 화면에 요약을 찍는다. 창 없이 돌았으면 facts_of_the_window는 비어 있다."""
    ran_in_a_window = len(facts_of_the_window) > 0
    facts: dict[str, object] = {
        "operator": arguments.operator,
        "with_a_window": ran_in_a_window,
        "number_of_successes_wanted": session.number_of_successes_wanted,
        "number_of_attempts": session.number_of_attempts_saved,
        "number_of_successes": session.number_of_successes,
        "seconds_on_the_clock": round(seconds_on_the_clock, 3),
    }
    facts.update(facts_of_the_window)
    file = arguments.output_folder / NAME_OF_THE_FACTS_OF_THE_SESSION
    file.write_text(json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[세션] 시도 {session.number_of_attempts_saved}개, 그 가운데 성공 {session.number_of_successes}개", flush=True
    )
    for outcome, word in WORDS_OF_THE_OUTCOMES_IN_KOREAN.items():
        print(f"  {word}: {session.outcomes_so_far.count(outcome)}개")
    if ran_in_a_window and seconds_on_the_clock > 0.0:
        successes_in_an_hour = session.number_of_successes * SECONDS_PER_HOUR / seconds_on_the_clock
        print(f"  걸린 시간 {seconds_on_the_clock:.0f}초(연습 포함), 1시간에 성공 {successes_in_an_hour:.0f}개의 속도")
        print(
            f"  창의 스텝 {facts_of_the_window['number_of_steps_of_the_window']}개 가운데 "
            f"한 스텝 넘게 늦은 것 {facts_of_the_window['number_of_late_steps_of_the_window']}개"
        )
    if "number_of_key_presses_in_practice" in facts_of_the_window:
        print(
            f"  사람이 누른 키: 연습 동안 {facts_of_the_window['number_of_key_presses_in_practice']}번, "
            f"모으는 동안 {facts_of_the_window['number_of_key_presses_while_collecting']}번 "
            f"(연습에서 놓인 시도 {facts_of_the_window['number_of_practice_attempts']}개, "
            f"길잡이 {word_for_on_or_off(is_on=bool(facts_of_the_window['guide_was_on']))})"
        )
        if facts_of_the_window["ended_because_no_key_came"]:
            print("  키가 오지 않아 끝난 세션입니다.")
    print(f"  남긴 곳: {arguments.output_folder}")


def main() -> None:
    arguments = parsed_arguments()
    if (arguments.output_folder / NAME_OF_THE_TABLE_OF_ATTEMPTS).exists():
        message = f"{arguments.output_folder}에 이미 시도의 기록이 있습니다. 세션마다 새 폴더를 쓰십시오."
        raise SystemExit(message)
    arguments.output_folder.mkdir(parents=True, exist_ok=True)

    model = build_the_model_of_the_environment()
    session = SessionOfAttempts(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        arguments.output_folder,
        name_of_the_operator=arguments.operator,
        number_of_successes_wanted=arguments.successes,
        most_attempts=arguments.successes * ATTEMPTS_ALLOWED_FOR_ONE_SUCCESS,
    )

    started = time.perf_counter()
    operator_is_the_script = arguments.operator == OPERATOR_SCRIPT
    facts_of_the_window: dict[str, object] = {}
    if operator_is_the_script and not arguments.window:
        collect_without_a_window(session)
    else:
        facts_of_the_window = collect_in_a_window(session, arguments, operator_is_the_script=operator_is_the_script)
    write_the_facts_of_the_session(session, arguments, time.perf_counter() - started, facts_of_the_window)


if __name__ == "__main__":
    main()
