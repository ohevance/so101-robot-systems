"""창을 띄워 시도를 이어서 돌린다. 1초에 30번, 키를 읽고 한 스텝을 진행하고 그린다.

키는 사람(창의 키보드)에게서 받거나, 정해 둔 동작의 조종자에게서 받는다(사람이 하기 전에 창에서 한 번 보는 용도다).
사람이 조종할 때는 연습으로 시작한다. 연습은 남기지 않고, 시간이 다 되거나 성공하면 다음 자리에서 다시 시작한다.

사람이 조종할 때는 길잡이(guide_of_the_operator.py)를 켤 수 있다. 길잡이는 다음에 누를 키와 남은 거리를 창에 찍고,
가까이 온 방향은 마저 맞춘다. 길잡이가 키를 대신 누른 스텝의 번호는 턱을 돌린 것과 손을 옮긴 것으로 나눠
시도의 기록(facts)에 남긴다. 사람이 한 것과 길잡이가 한 것을 뒤에 가를 수 있게 하려는 것이다.
키가 오래 오지 않으면 터미널에 알리고, 더 오래 오지 않으면 세션을 끝낸다(watch_for_an_absent_operator.py).

이 파일은 창의 모듈(GLFW, OpenGL)을 불러오지 않는다. 창에 바라는 것은 what_the_window_shows.py에 적은 여섯 가지뿐이다.
그래서 화면이 없는 곳의 테스트는 창을 대신하는 것을 넣어 이 파일을 그대로 돌린다.
"""

import math
import time

from guide_of_the_operator import (
    KEYS_THAT_TURN_THE_GRIPPER,
    AdviceOfTheGuide,
    GuideOfTheOperator,
    text_of_the_advice,
)
from hand_command_from_keys import KEY_BACKSPACE, KEY_ENTER, KEY_ESCAPE, KEY_SPACE
from recorded_attempts import OUTCOME_GIVEN_UP, OUTCOME_STOPPED, OUTCOME_SUCCESS, OUTCOME_TIME_OVER
from scripted_operator_of_the_table_task import KeysOfOneStep, ScriptedOperator, what_the_operator_sees
from session_of_attempts import SessionOfAttempts, line_of_the_result_of
from so101_table_environment import (
    CONTROL_STEPS_PER_SECOND,
    CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX,
    SECONDS_OF_ONE_TRIAL,
)
from so101_table_scene import places_of_the_block
from teleoperation_of_the_table_task import SECONDS_OF_ONE_CONTROL_STEP, AttemptOfTheTableTask
from watch_for_an_absent_operator import (
    END_THE_SESSION,
    SECONDS_WITHOUT_A_KEY_BEFORE_ENDING,
    SECONDS_WITHOUT_A_KEY_BEFORE_TELLING,
    TELL_THE_OPERATOR,
    WatchForAnAbsentOperator,
)
from what_the_window_shows import MarkOfTheGuide, TextsOnTheWindow, WindowOfTheCollection

SECONDS_TO_SHOW_A_RESULT = 1.5
# 계산이 늦어 그리기를 건너뛸 때에도 이 시간에 한 번은 그린다.
LONGEST_SECONDS_WITHOUT_A_DRAWING = 0.1
NUMBER_OF_THE_PRACTICE_ATTEMPT = 0
MILLIMETERS_PER_METER = 1000.0

STAGE_RUNNING = "running"
STAGE_SHOWING_THE_RESULT = "showing_the_result"
STAGE_FINISHED = "finished"

WORDS_OF_THE_OUTCOMES_ON_THE_WINDOW = {
    OUTCOME_SUCCESS: "SUCCESS",
    OUTCOME_TIME_OVER: "TIME OVER",
    OUTCOME_GIVEN_UP: "GIVEN UP",
    OUTCOME_STOPPED: "STOPPED",
}
KEYS_SHOWN_ON_THE_WINDOW = (
    "arrows: move    W / S: up / down    A / D: turn the gripper    Space: open / close\n"
    "Enter: start / next    Backspace: try again    Esc: quit"
)
# 길잡이를 켰을 때는 손을 옮기는 키를 길잡이가 알려 주므로, 진행을 바꾸는 키만 한 줄로 찍는다.
KEYS_SHOWN_BESIDE_THE_GUIDE = "Enter: next   Backspace: again   Esc: quit"
KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON = "guide_was_on"
KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS = "steps_where_the_guide_turned_the_jaws"
KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND = "steps_where_the_guide_moved_the_hand"


def yes_or_no(*, value: bool) -> str:
    if value:
        return "yes"
    return "no"


class PaceOfTheSteps:
    """한 스텝이 1/30초가 되게 기다린다. 한 스텝 넘게 늦으면 따라잡으려 하지 않고 그때부터 다시 센다."""

    def __init__(self, seconds_of_one_step: float) -> None:
        self.seconds_of_one_step = seconds_of_one_step
        self.end_of_this_step = time.perf_counter() + seconds_of_one_step
        self.number_of_steps = 0
        self.number_of_late_steps = 0

    def is_behind(self) -> bool:
        """이번 스텝에 쓸 시간이 이미 지났는가."""
        return time.perf_counter() > self.end_of_this_step

    def wait_until_the_step_ends(self) -> None:
        self.number_of_steps += 1
        seconds_left = self.end_of_this_step - time.perf_counter()
        if seconds_left > 0.0:
            time.sleep(seconds_left)
            self.end_of_this_step += self.seconds_of_one_step
            return
        if -seconds_left > self.seconds_of_one_step:
            self.number_of_late_steps += 1
            self.end_of_this_step = time.perf_counter() + self.seconds_of_one_step
            return
        self.end_of_this_step += self.seconds_of_one_step


class CollectionInTheWindow:
    """창을 띄워 시도를 이어서 돌린다. 키는 사람(창)에게서 받거나 정해 둔 동작의 조종자에게서 받는다."""

    def __init__(
        self,
        session: SessionOfAttempts,
        window: WindowOfTheCollection,
        *,
        keys_come_from_the_script: bool,
        starts_with_practice: bool,
        guide_is_on: bool = False,
        seconds_without_a_key_before_telling: float = SECONDS_WITHOUT_A_KEY_BEFORE_TELLING,
        seconds_without_a_key_before_ending: float = SECONDS_WITHOUT_A_KEY_BEFORE_ENDING,
    ) -> None:
        self.session = session
        self.window = window
        self.keys_come_from_the_script = keys_come_from_the_script
        self.is_practice = starts_with_practice
        # 길잡이는 사람이 조종할 때만 쓴다.
        self.guide_is_on = guide_is_on and not keys_come_from_the_script
        self.guide: GuideOfTheOperator | None = None
        self.advice: AdviceOfTheGuide | None = None
        self.steps_where_the_guide_turned_the_jaws: list[int] = []
        self.steps_where_the_guide_moved_the_hand: list[int] = []
        self.number_of_key_presses_in_practice = 0
        self.number_of_key_presses_while_collecting = 0
        self.ended_because_no_key_came = False
        self.number_of_practice_attempts = 0
        self.stage = STAGE_RUNNING
        self.steps_left_to_show_the_result = 0
        self.started = time.perf_counter()
        self.time_of_the_last_drawing = 0.0
        self.pace = PaceOfTheSteps(SECONDS_OF_ONE_CONTROL_STEP)
        self.scripted_operator: ScriptedOperator | None = None
        self.watch = WatchForAnAbsentOperator(
            time.perf_counter(),
            seconds_before_telling=seconds_without_a_key_before_telling,
            seconds_before_ending=seconds_without_a_key_before_ending,
        )
        self.attempt = self.next_attempt()

    def seconds_on_the_clock(self) -> float:
        return time.perf_counter() - self.started

    def next_attempt(self) -> AttemptOfTheTableTask:
        """다음 시도를 시작 자세에 놓는다. 연습이면 남기지 않는 시도를 자리를 바꿔 가며 만든다."""
        if self.is_practice:
            numbers_of_the_places = sorted(places_of_the_block())
            place = numbers_of_the_places[self.number_of_practice_attempts % len(numbers_of_the_places)]
            self.number_of_practice_attempts += 1
            attempt = AttemptOfTheTableTask(
                self.session.environment,
                self.session.follower,
                number_of_the_attempt=NUMBER_OF_THE_PRACTICE_ATTEMPT,
                number_of_the_place=place,
                name_of_the_operator=self.session.name_of_the_operator,
            )
            attempt.begin()
        else:
            attempt = self.session.begin_the_next_attempt()
        if self.keys_come_from_the_script:
            self.scripted_operator = ScriptedOperator(attempt.number_of_the_place, self.session.follower.settings)
        if self.guide_is_on:
            self.guide = GuideOfTheOperator(attempt.number_of_the_place, self.session.follower.settings)
        self.advice = None
        self.steps_where_the_guide_turned_the_jaws = []
        self.steps_where_the_guide_moved_the_hand = []
        return attempt

    def write_the_guide_into_the_record(self) -> None:
        """사람이 조종한 시도의 기록에, 길잡이를 켰는지와 길잡이가 키를 대신 누른 스텝의 번호를 적는다."""
        if self.keys_come_from_the_script:
            return
        facts = self.attempt.record.facts
        facts[KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON] = self.guide_is_on
        facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS] = list(self.steps_where_the_guide_turned_the_jaws)
        facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND] = list(self.steps_where_the_guide_moved_the_hand)

    def close_the_attempt(self) -> None:
        """끝난 시도를 남기고(연습은 남기지 않는다) 결과를 잠깐 보여 주는 단계로 간다."""
        if not self.is_practice:
            self.write_the_guide_into_the_record()
            file = self.session.close_the_attempt(self.attempt)
            if file is not None:
                print(line_of_the_result_of(self.attempt, self.session), flush=True)
        self.stage = STAGE_SHOWING_THE_RESULT
        self.steps_left_to_show_the_result = round(SECONDS_TO_SHOW_A_RESULT * CONTROL_STEPS_PER_SECOND)

    def finish(self) -> None:
        """세션을 끝낸다. 돌고 있던 시도는 '도중에 멈춤'으로 남긴다."""
        if self.stage == STAGE_RUNNING and not self.is_practice and self.attempt.has_started:
            self.attempt.stop()
            self.write_the_guide_into_the_record()
            file = self.session.close_the_attempt(self.attempt)
            if file is not None:
                print(line_of_the_result_of(self.attempt, self.session), flush=True)
        self.stage = STAGE_FINISHED

    def when_enter_is_pressed(self) -> None:
        if self.is_practice:
            self.is_practice = False
            self.stage = STAGE_RUNNING
            self.attempt = self.next_attempt()
            print("연습을 끝내고 모으기를 시작합니다.", flush=True)
        elif self.stage == STAGE_SHOWING_THE_RESULT:
            self.steps_left_to_show_the_result = 0

    def when_backspace_is_pressed(self) -> None:
        if self.stage != STAGE_RUNNING:
            return
        if self.is_practice:
            self.attempt.begin()
        elif self.attempt.has_started:
            self.attempt.give_up()
            self.close_the_attempt()

    def handle_the_presses(self, presses: list[str]) -> None:
        """진행을 바꾸는 키(Esc, Enter, Backspace)를 처리한다."""
        if KEY_ESCAPE in presses or self.window.wants_to_close():
            self.finish()
            return
        if KEY_ENTER in presses:
            self.when_enter_is_pressed()
        if KEY_BACKSPACE in presses:
            self.when_backspace_is_pressed()

    def keys_of_this_step(self, presses: list[str]) -> KeysOfOneStep:
        """이번 스텝의 키. 길잡이를 켰으면 사람의 키에 길잡이가 대신 누르는 키를 더한다."""
        if self.scripted_operator is not None:
            return self.scripted_operator.keys_for(what_the_operator_sees(self.attempt))
        keys_of_the_person = frozenset(self.window.keys_held)
        space_was_pressed = KEY_SPACE in presses
        if self.guide is None:
            return KeysOfOneStep(keys_held=keys_of_the_person, space_was_pressed=space_was_pressed)
        self.advice = self.guide.advice_for(
            what_the_operator_sees(self.attempt), keys_of_the_person, attempt_has_started=self.attempt.has_started
        )
        # 이번 스텝의 번호는 지금까지 남긴 스텝의 수와 같다(0부터 센다).
        number_of_this_step = self.attempt.record.number_of_steps()
        keys_from_the_guide = self.advice.keys_from_the_guide
        if len(keys_from_the_guide & KEYS_THAT_TURN_THE_GRIPPER) > 0:
            self.steps_where_the_guide_turned_the_jaws.append(number_of_this_step)
        if len(keys_from_the_guide - KEYS_THAT_TURN_THE_GRIPPER) > 0:
            self.steps_where_the_guide_moved_the_hand.append(number_of_this_step)
        return KeysOfOneStep(
            keys_held=keys_of_the_person | self.advice.keys_from_the_guide, space_was_pressed=space_was_pressed
        )

    def count_the_presses(self, presses: list[str]) -> None:
        """사람이 누른 키의 수를 연습과 모으기로 나눠 센다. 키가 왔는지를 세션의 기록으로 알 수 있게 한다."""
        if self.keys_come_from_the_script:
            return
        if self.is_practice:
            self.number_of_key_presses_in_practice += len(presses)
        else:
            self.number_of_key_presses_while_collecting += len(presses)

    def end_if_the_operator_is_absent(self, presses: list[str]) -> None:
        """사람이 조종하는 세션에서 키가 오래 오지 않으면 터미널에 알리고, 더 오래 오지 않으면 세션을 끝낸다."""
        if self.keys_come_from_the_script:
            return
        seconds_now = time.perf_counter()
        if len(presses) > 0 or len(self.window.keys_held) > 0:
            self.watch.a_key_came(seconds_now)
            return
        what_to_do = self.watch.what_to_do(seconds_now)
        if what_to_do == TELL_THE_OPERATOR:
            print(
                f"키가 {self.watch.seconds_before_telling:.0f}초 동안 오지 않았습니다. 창을 한 번 눌러(클릭해) 키가 "
                f"창으로 가게 하십시오. {self.watch.seconds_before_ending:.0f}초 동안 오지 않으면 끝냅니다.",
                flush=True,
            )
        elif what_to_do == END_THE_SESSION:
            print(f"키가 {self.watch.seconds_before_ending:.0f}초 동안 오지 않아 끝냅니다.", flush=True)
            self.ended_because_no_key_came = True
            self.finish()

    def advance(self, presses: list[str]) -> None:
        """한 스텝을 진행한다. 시도가 돌고 있으면 환경을 한 스텝 돌리고, 결과를 보여 주는 중이면 남은 시간을 줄인다."""
        if self.stage == STAGE_RUNNING:
            keys = self.keys_of_this_step(presses)
            self.attempt.step_with(
                keys.keys_held,
                space_was_pressed=keys.space_was_pressed,
                seconds_on_the_clock=self.seconds_on_the_clock(),
            )
            if self.attempt.is_over():
                self.close_the_attempt()
        elif self.stage == STAGE_SHOWING_THE_RESULT:
            self.steps_left_to_show_the_result -= 1
            if self.steps_left_to_show_the_result <= 0:
                self.after_showing_the_result()

    def after_showing_the_result(self) -> None:
        if not self.is_practice and self.session.is_complete():
            self.stage = STAGE_FINISHED
            return
        self.stage = STAGE_RUNNING
        self.attempt = self.next_attempt()

    def text_of_the_hand(self) -> str:
        """손의 목표를 숫자로 적은 글: 그리퍼 끝의 자리(mm), 턱이 맞물리는 방향(도), 그리퍼가 가려는 쪽."""
        follower = self.session.follower
        forward, left, height = MILLIMETERS_PER_METER * follower.target_of_the_hand
        direction_of_the_jaws = math.degrees(follower.wanted_direction_of_the_jaws)
        return (
            f"hand x {forward:.1f} y {left:.1f} z {height:.1f} mm | jaws {direction_of_the_jaws:.1f} deg | "
            f"gripper {self.attempt.gripper_switch.direction:+d}"
        )

    def text_of_the_title(self) -> str:
        """창의 제목 줄에 보이는 글: 손의 목표와 진행. 화면을 읽는 프로그램도 이 글로 지금의 상태를 안다."""
        seconds_of_the_trial = self.attempt.record.number_of_steps() / CONTROL_STEPS_PER_SECOND
        return (
            f"{self.text_of_the_hand()} | {self.stage} | practice {yes_or_no(value=self.is_practice)} | "
            f"attempt {self.attempt.number_of_the_attempt} | place {self.attempt.number_of_the_place} | "
            f"t {seconds_of_the_trial:.2f} | operator {self.session.name_of_the_operator}"
        )

    def text_of_the_progress(self) -> str:
        """큰 칸의 왼쪽 위에 찍는 글: 몇 번째 시도인지, 어느 자리인지, 지금 무엇을 기다리는지, 손의 목표."""
        if self.is_practice:
            first_line = f"PRACTICE (not saved)    place {self.attempt.number_of_the_place}"
        else:
            first_line = (
                f"attempt {self.attempt.number_of_the_attempt}    place {self.attempt.number_of_the_place}    "
                f"saved {self.session.number_of_successes} of {self.session.number_of_successes_wanted}"
            )
        if self.stage == STAGE_SHOWING_THE_RESULT:
            second_line = WORDS_OF_THE_OUTCOMES_ON_THE_WINDOW.get(self.attempt.outcome, "")
        elif not self.attempt.has_started:
            second_line = f"READY: press a key to start ({SECONDS_OF_ONE_TRIAL} s)"
        else:
            seconds_of_the_trial = self.attempt.record.number_of_steps() / CONTROL_STEPS_PER_SECOND
            second_line = f"{seconds_of_the_trial:4.1f} s of {SECONDS_OF_ONE_TRIAL} s"
        if self.is_practice:
            second_line = second_line + "\nEnter: start collecting"
        return first_line + "\n" + second_line + "\n" + self.text_of_the_hand()

    def text_of_the_judgment(self) -> str:
        """큰 칸의 오른쪽 위에 찍는 글: 판정의 세 조건과, 상자 안에 이어서 있은 시간."""
        information = self.attempt.last_information
        steps_in_the_box = self.session.environment.number_of_control_steps_in_the_box
        seconds_in_the_box = steps_in_the_box / CONTROL_STEPS_PER_SECOND
        seconds_needed = CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX / CONTROL_STEPS_PER_SECOND
        return (
            f"between the walls: {yes_or_no(value=bool(information.get('is_between_the_walls', False)))}\n"
            f"below the rim: {yes_or_no(value=bool(information.get('is_below_the_rim', False)))}\n"
            f"released by the arm: {yes_or_no(value=bool(information.get('is_released_by_the_arm', False)))}\n"
            f"in the box: {seconds_in_the_box:.1f} s of {seconds_needed:.0f} s"
        )

    def draw_if_there_is_time(self) -> None:
        """그린다. 이번 스텝의 시간이 이미 지났으면 건너뛰되, 너무 오래 그리지 않은 채로 두지는 않는다."""
        seconds_since_the_last_drawing = time.perf_counter() - self.time_of_the_last_drawing
        if self.pace.is_behind() and seconds_since_the_last_drawing < LONGEST_SECONDS_WITHOUT_A_DRAWING:
            return
        texts = TextsOnTheWindow(
            progress=self.text_of_the_progress(), judgment=self.text_of_the_judgment(), keys=KEYS_SHOWN_ON_THE_WINDOW
        )
        mark = None
        if self.guide is not None and self.stage == STAGE_RUNNING:
            texts = TextsOnTheWindow(
                progress=self.text_of_the_progress(),
                judgment=self.text_of_the_judgment(),
                keys=KEYS_SHOWN_BESIDE_THE_GUIDE,
                guide=self.text_of_the_guide(),
            )
            mark = self.mark_of_the_guide()
        self.window.draw(self.session.environment.data, texts, mark)
        self.time_of_the_last_drawing = time.perf_counter()

    def advice_to_show(self) -> AdviceOfTheGuide:
        """창에 보일 조언. 시도가 아직 시작되지 않아 조언을 만든 적이 없으면 지금의 상태로 하나 만든다."""
        if self.advice is None and self.guide is not None:
            self.advice = self.guide.advice_for(
                what_the_operator_sees(self.attempt), frozenset(), attempt_has_started=self.attempt.has_started
            )
        return self.advice

    def text_of_the_guide(self) -> str:
        """큰 칸의 왼쪽 아래에 찍는 길잡이의 글: 단계, 누를 키, 남은 거리."""
        return text_of_the_advice(self.advice_to_show(), self.guide.operator.tolerance_of_the_place)

    def mark_of_the_guide(self) -> MarkOfTheGuide:
        """장면에 그릴 길잡이의 표시: 손이 갈 자리와, 손의 목표가 그 위에 와 있는지."""
        advice = self.advice_to_show()
        return MarkOfTheGuide(place_to_go=advice.place_to_go, is_above_the_place=advice.is_above_the_place)

    def facts_of_the_person(self) -> dict[str, object]:
        """사람이 조종한 세션에서 센 것. 세션의 기록(session.json)에 들어간다."""
        return {
            "guide_was_on": self.guide_is_on,
            "number_of_key_presses_in_practice": self.number_of_key_presses_in_practice,
            "number_of_key_presses_while_collecting": self.number_of_key_presses_while_collecting,
            "number_of_practice_attempts": self.number_of_practice_attempts,
            "ended_because_no_key_came": self.ended_because_no_key_came,
        }

    def run(self) -> None:
        """끝날 때까지 1초에 30번 돈다: 키를 읽고, 한 스텝을 진행하고, 그리고, 남은 시간을 기다린다."""
        while self.stage != STAGE_FINISHED:
            self.window.read_the_keys()
            presses = self.window.take_the_presses()
            self.count_the_presses(presses)
            self.handle_the_presses(presses)
            self.end_if_the_operator_is_absent(presses)
            if self.stage == STAGE_FINISHED:
                break
            self.advance(presses)
            self.window.show_in_the_title(self.text_of_the_title())
            self.draw_if_there_is_time()
            self.pace.wait_until_the_step_ends()
