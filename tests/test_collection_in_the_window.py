"""창에서 시도를 이어 돌리는 코드의 테스트. 창은 아무것도 그리지 않는 것으로 대신한다(화면이 없는 곳에서도 돈다)."""

from pathlib import Path

import mujoco
import numpy
import pytest
from collection_in_the_window import (
    KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON,
    KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND,
    KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS,
    KEYS_SHOWN_BESIDE_THE_GUIDE,
    KEYS_SHOWN_ON_THE_WINDOW,
    STAGE_FINISHED,
    STAGE_RUNNING,
    CollectionInTheWindow,
)
from guide_of_the_operator import KEYS_OF_THE_THREE_DIRECTIONS, AdviceOfTheGuide
from hand_command_from_keys import KEY_ENTER, KEY_ESCAPE, KEY_SPACE, KEY_W
from recorded_attempts import (
    OUTCOME_STOPPED,
    OUTCOME_SUCCESS,
    load_the_attempt,
    name_of_the_file_of_attempt,
)
from session_of_attempts import SessionOfAttempts
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from what_the_window_shows import MarkOfTheGuide, TextsOnTheWindow

DISTANCE_AT_WHICH_THE_PERSON_LETS_GO = 0.01
MOST_STEPS_OF_ONE_ATTEMPT = 1300
INDEX_OF_THE_TURN_IN_A_COMMAND = 3
A_LONG_TIME = 1000.0
NO_TIME = 0.0
STEPS_OF_A_SHORT_TRY = 5


class WindowThatDrawsNothing:
    """창을 대신하는 것. 키는 테스트가 넣고, 그리라고 받은 것은 기억만 한다."""

    def __init__(self) -> None:
        self.keys_held: set[str] = set()
        self.presses_waiting: list[str] = []
        self.texts_drawn: list[TextsOnTheWindow] = []
        self.marks_drawn: list[MarkOfTheGuide | None] = []
        self.titles_shown: list[str] = []

    def read_the_keys(self) -> None:
        return

    def take_the_presses(self) -> list[str]:
        presses = self.presses_waiting
        self.presses_waiting = []
        return presses

    def wants_to_close(self) -> bool:
        return False

    def show_in_the_title(self, text: str) -> None:
        self.titles_shown.append(text)

    def draw(self, data: mujoco.MjData, texts: TextsOnTheWindow, mark: MarkOfTheGuide | None = None) -> None:
        assert data is not None
        self.texts_drawn.append(texts)
        self.marks_drawn.append(mark)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def new_session(model: mujoco.MjModel, folder: Path, name_of_the_operator: str) -> SessionOfAttempts:
    folder.mkdir()
    return SessionOfAttempts(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        folder,
        name_of_the_operator=name_of_the_operator,
        number_of_successes_wanted=1,
        most_attempts=1,
    )


def new_collection_of_a_person(
    model: mujoco.MjModel,
    folder: Path,
    *,
    guide_is_on: bool,
    starts_with_practice: bool = False,
    seconds_before_telling: float = A_LONG_TIME,
    seconds_before_ending: float = A_LONG_TIME,
) -> CollectionInTheWindow:
    return CollectionInTheWindow(
        new_session(model, folder, "keys"),
        WindowThatDrawsNothing(),
        keys_come_from_the_script=False,
        starts_with_practice=starts_with_practice,
        guide_is_on=guide_is_on,
        seconds_without_a_key_before_telling=seconds_before_telling,
        seconds_without_a_key_before_ending=seconds_before_ending,
    )


def keys_of_a_person_who_lets_go_early(advice: AdviceOfTheGuide) -> set[str]:
    """남은 거리가 1cm보다 먼 방향의 키만 누르는 사람. 턱을 돌리는 키는 누르지 않는다."""
    keys = set()
    for (key_of_the_positive_side, key_of_the_negative_side), distance in zip(
        KEYS_OF_THE_THREE_DIRECTIONS, advice.distance_still_to_go, strict=True
    ):
        if distance > DISTANCE_AT_WHICH_THE_PERSON_LETS_GO:
            keys.add(key_of_the_positive_side)
        elif distance < -DISTANCE_AT_WHICH_THE_PERSON_LETS_GO:
            keys.add(key_of_the_negative_side)
    return keys


def run_one_attempt_as_a_person_who_follows_the_guide(collection: CollectionInTheWindow) -> None:
    pressed_space_in_the_last_step = False
    for _ in range(MOST_STEPS_OF_ONE_ATTEMPT):
        if collection.stage != STAGE_RUNNING:
            return
        advice = collection.advice_to_show()
        collection.window.keys_held = keys_of_a_person_who_lets_go_early(advice)
        presses = []
        if advice.space_is_to_be_pressed and not pressed_space_in_the_last_step:
            presses.append(KEY_SPACE)
        pressed_space_in_the_last_step = len(presses) > 0
        collection.advance(presses)


def test_a_person_who_follows_the_guide_succeeds_and_the_work_of_the_guide_is_written(
    model: mujoco.MjModel, tmp_path: Path
) -> None:
    collection = new_collection_of_a_person(model, tmp_path / "session", guide_is_on=True)

    run_one_attempt_as_a_person_who_follows_the_guide(collection)

    attempt = load_the_attempt(tmp_path / "session" / name_of_the_file_of_attempt(1))
    steps_turned_by_the_guide = attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS]
    steps_with_a_turn = numpy.flatnonzero(attempt.arrays["commands"][:, INDEX_OF_THE_TURN_IN_A_COMMAND]).tolist()
    assert attempt.facts["outcome"] == OUTCOME_SUCCESS
    assert attempt.facts[KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON] is True
    assert len(attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND]) > 0
    # 사람이 턱을 돌리는 키를 누르지 않았으므로, 턱이 돈 스텝은 모두 길잡이가 돌린 스텝이다.
    assert steps_turned_by_the_guide == steps_with_a_turn
    assert len(steps_turned_by_the_guide) > 0


def test_without_the_guide_the_record_says_so_and_no_key_is_added(model: mujoco.MjModel, tmp_path: Path) -> None:
    collection = new_collection_of_a_person(model, tmp_path / "session", guide_is_on=False)
    collection.window.keys_held = {KEY_W}

    for _ in range(STEPS_OF_A_SHORT_TRY):
        collection.advance([])
    collection.finish()

    attempt = load_the_attempt(tmp_path / "session" / name_of_the_file_of_attempt(1))
    assert attempt.facts["outcome"] == OUTCOME_STOPPED
    assert attempt.facts[KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON] is False
    assert attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS] == []
    assert attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND] == []
    assert numpy.count_nonzero(attempt.arrays["commands"][:, INDEX_OF_THE_TURN_IN_A_COMMAND]) == 0


def test_the_scripted_operator_in_the_window_leaves_no_word_about_the_guide(
    model: mujoco.MjModel, tmp_path: Path
) -> None:
    collection = CollectionInTheWindow(
        new_session(model, tmp_path / "session", "script"),
        WindowThatDrawsNothing(),
        keys_come_from_the_script=True,
        starts_with_practice=False,
        guide_is_on=True,
    )

    for _ in range(MOST_STEPS_OF_ONE_ATTEMPT):
        if collection.stage != STAGE_RUNNING:
            break
        collection.advance([])

    attempt = load_the_attempt(tmp_path / "session" / name_of_the_file_of_attempt(1))
    assert attempt.facts["outcome"] == OUTCOME_SUCCESS
    assert KEY_OF_THE_FACT_THAT_THE_GUIDE_WAS_ON not in attempt.facts
    assert KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS not in attempt.facts
    assert collection.guide is None


def test_the_guide_is_drawn_for_a_person_and_not_for_the_script(model: mujoco.MjModel, tmp_path: Path) -> None:
    with_the_guide = new_collection_of_a_person(model, tmp_path / "with", guide_is_on=True)
    without_the_guide = new_collection_of_a_person(model, tmp_path / "without", guide_is_on=False)

    with_the_guide.draw_if_there_is_time()
    without_the_guide.draw_if_there_is_time()

    texts_with_the_guide = with_the_guide.window.texts_drawn[0]
    texts_without_the_guide = without_the_guide.window.texts_drawn[0]
    assert texts_with_the_guide.guide.startswith("GUIDE  step 1 of 7: go above the block\npress: ")
    assert texts_with_the_guide.keys == KEYS_SHOWN_BESIDE_THE_GUIDE
    assert isinstance(with_the_guide.window.marks_drawn[0], MarkOfTheGuide)
    assert texts_without_the_guide.guide == ""
    assert texts_without_the_guide.keys == KEYS_SHOWN_ON_THE_WINDOW
    assert without_the_guide.window.marks_drawn[0] is None


def test_the_presses_are_counted_apart_for_practice_and_for_collecting(model: mujoco.MjModel, tmp_path: Path) -> None:
    collection = new_collection_of_a_person(model, tmp_path / "session", guide_is_on=True, starts_with_practice=True)

    collection.count_the_presses([KEY_W, KEY_ENTER])
    collection.handle_the_presses([KEY_ENTER])
    collection.count_the_presses([KEY_SPACE])

    facts = collection.facts_of_the_person()
    assert facts["number_of_key_presses_in_practice"] == len([KEY_W, KEY_ENTER])
    assert facts["number_of_key_presses_while_collecting"] == 1
    assert facts["guide_was_on"] is True
    assert facts["ended_because_no_key_came"] is False


def test_an_absent_person_is_told_first(model: mujoco.MjModel, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    collection = new_collection_of_a_person(
        model, tmp_path / "session", guide_is_on=True, seconds_before_telling=NO_TIME
    )

    collection.end_if_the_operator_is_absent([])

    assert "키가 0초 동안 오지 않았습니다" in capsys.readouterr().out
    assert collection.stage == STAGE_RUNNING
    assert collection.ended_because_no_key_came is False


def test_the_session_ends_when_the_person_stays_away(model: mujoco.MjModel, tmp_path: Path) -> None:
    collection = new_collection_of_a_person(
        model, tmp_path / "session", guide_is_on=True, seconds_before_telling=NO_TIME, seconds_before_ending=NO_TIME
    )

    collection.end_if_the_operator_is_absent([])

    assert collection.stage == STAGE_FINISHED
    assert collection.facts_of_the_person()["ended_because_no_key_came"] is True


def test_a_key_keeps_the_session_going(model: mujoco.MjModel, tmp_path: Path) -> None:
    collection = new_collection_of_a_person(
        model, tmp_path / "session", guide_is_on=True, seconds_before_telling=NO_TIME, seconds_before_ending=NO_TIME
    )

    collection.end_if_the_operator_is_absent([KEY_W])
    collection.window.keys_held = {KEY_W}
    collection.end_if_the_operator_is_absent([])

    assert collection.stage == STAGE_RUNNING


def test_escape_ends_the_session(model: mujoco.MjModel, tmp_path: Path) -> None:
    collection = new_collection_of_a_person(model, tmp_path / "session", guide_is_on=True)

    collection.handle_the_presses([KEY_ESCAPE])

    assert collection.stage == STAGE_FINISHED
    assert collection.facts_of_the_person()["ended_because_no_key_came"] is False
