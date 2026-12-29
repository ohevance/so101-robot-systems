"""길잡이를 켠 조종 창의 영상에 넣는 설명(띠의 글과 색, 설명 화면의 줄)의 테스트."""

import dataclasses
from pathlib import Path

import numpy
from explained_video import BLUE, GREEN, RED
from explanation_of_the_guide_in_the_window import (
    WORDS_BEFORE_THE_FIRST_KEY,
    WORDS_OF_THE_STAGES_IN_KOREAN,
    WORDS_WHEN_ALL_STAGES_ARE_DONE,
    WORDS_WHEN_NO_KEY_IS_PRESSED,
    WORDS_WHEN_THE_ATTEMPT_SUCCEEDED,
    WORDS_WHEN_THE_ATTEMPT_WAS_CUT_SHORT,
    WORDS_WHEN_THE_BLOCK_IS_IN_THE_BOX,
    WORDS_WHEN_THE_GUIDE_FINISHES_ALONE,
    WORDS_WHEN_THE_TIME_IS_OVER,
    MomentOfTheCollection,
    rows_of_the_first_card,
    rows_of_the_last_card,
    state_and_color_of,
    summary_of,
    words_of_a_range_of_counts,
    words_of_a_range_of_seconds,
    words_of_the_keys,
    words_on_the_band,
)
from guide_of_the_operator import AdviceOfTheGuide
from hand_command_from_keys import KEY_A, KEY_ARROW_LEFT, KEY_ARROW_UP, KEY_D, KEY_SPACE, KEY_W
from recorded_attempts import (
    OUTCOME_GIVEN_UP,
    OUTCOME_SUCCESS,
    OUTCOME_TIME_OVER,
    AttemptReadFromAFile,
)
from scripted_operator_of_the_table_task import stages_for_the_place

PLACE_OF_THE_TEST = 2
NO_OUTCOME_YET = ""
STEPS_PER_SECOND = 30

ADVICE_ON_THE_WAY = AdviceOfTheGuide(
    number_of_the_stage=1,
    number_of_stages=7,
    name_of_the_stage="go above the block",
    place_to_go=(0.2, 0.0, 0.1),
    distance_still_to_go=(0.03, 0.02, 0.05),
    turn_still_to_make=-0.5,
    keys_toward_the_place=frozenset({KEY_ARROW_UP, KEY_ARROW_LEFT, KEY_W, KEY_D}),
    keys_from_the_guide=frozenset({KEY_D}),
    space_is_to_be_pressed=False,
    is_above_the_place=False,
    has_finished=False,
)
MOMENT_ON_THE_WAY = MomentOfTheCollection(
    number_of_the_place=PLACE_OF_THE_TEST,
    is_showing_the_result=False,
    outcome=NO_OUTCOME_YET,
    attempt_has_started=True,
    block_is_in_the_box=False,
    advice=ADVICE_ON_THE_WAY,
    keys_of_the_person=frozenset({KEY_ARROW_UP, KEY_ARROW_LEFT, KEY_W}),
)


def attempt_with(
    outcome: str, number_of_steps: int, steps_of_the_turn: int, steps_of_the_hand: int
) -> AttemptReadFromAFile:
    facts = {
        "outcome": outcome,
        "control_steps_per_second": STEPS_PER_SECOND,
        "steps_where_the_guide_turned_the_jaws": list(range(steps_of_the_turn)),
        "steps_where_the_guide_moved_the_hand": list(range(steps_of_the_hand)),
    }
    arrays = {"seconds_of_the_simulation": numpy.zeros(number_of_steps)}
    return AttemptReadFromAFile(file=Path("attempt_0001.npz"), facts=facts, arrays=arrays)


def test_every_stage_of_the_scripted_operator_has_its_korean_words() -> None:
    for stage in stages_for_the_place(PLACE_OF_THE_TEST):
        assert stage.name in WORDS_OF_THE_STAGES_IN_KOREAN, stage.name


def test_the_keys_are_written_in_one_fixed_order() -> None:
    assert words_of_the_keys(frozenset({KEY_W, KEY_SPACE, KEY_ARROW_LEFT, KEY_A})) == "Space ← W A"


def test_no_key_is_written_as_none() -> None:
    assert words_of_the_keys(frozenset()) == WORDS_WHEN_NO_KEY_IS_PRESSED


def test_a_moment_on_the_way_is_blue_and_names_the_stage() -> None:
    words, color = state_and_color_of(MOMENT_ON_THE_WAY)

    assert color == BLUE
    assert words == "하는 중(1/7단계): 블록 위로 가기"


def test_the_band_says_so_when_the_person_let_go_and_the_guide_moves_the_hand() -> None:
    advice = dataclasses.replace(ADVICE_ON_THE_WAY, keys_from_the_guide=frozenset({KEY_ARROW_UP, KEY_D}))
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, advice=advice, keys_of_the_person=frozenset())

    words, color = state_and_color_of(moment)

    assert color == BLUE
    assert words.endswith(WORDS_WHEN_THE_GUIDE_FINISHES_ALONE)


def test_turning_the_jaws_alone_does_not_count_as_finishing_for_the_person() -> None:
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, keys_of_the_person=frozenset())

    words, _ = state_and_color_of(moment)

    assert not words.endswith(WORDS_WHEN_THE_GUIDE_FINISHES_ALONE)


def test_before_the_first_key_the_band_waits_in_blue() -> None:
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, attempt_has_started=False)

    assert state_and_color_of(moment) == (WORDS_BEFORE_THE_FIRST_KEY, BLUE)


def test_the_block_in_the_box_is_green_before_the_attempt_ends() -> None:
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, block_is_in_the_box=True)

    assert state_and_color_of(moment) == (WORDS_WHEN_THE_BLOCK_IS_IN_THE_BOX, GREEN)


def test_all_stages_done_without_the_block_in_the_box_stays_blue() -> None:
    advice = dataclasses.replace(ADVICE_ON_THE_WAY, has_finished=True, name_of_the_stage="finished")
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, advice=advice)

    assert state_and_color_of(moment) == (WORDS_WHEN_ALL_STAGES_ARE_DONE, BLUE)


def test_a_success_is_green_and_the_other_results_are_red() -> None:
    success = dataclasses.replace(MOMENT_ON_THE_WAY, is_showing_the_result=True, outcome=OUTCOME_SUCCESS)
    time_over = dataclasses.replace(MOMENT_ON_THE_WAY, is_showing_the_result=True, outcome=OUTCOME_TIME_OVER)
    given_up = dataclasses.replace(MOMENT_ON_THE_WAY, is_showing_the_result=True, outcome=OUTCOME_GIVEN_UP)

    assert state_and_color_of(success) == (WORDS_WHEN_THE_ATTEMPT_SUCCEEDED, GREEN)
    assert state_and_color_of(time_over) == (WORDS_WHEN_THE_TIME_IS_OVER, RED)
    assert state_and_color_of(given_up) == (WORDS_WHEN_THE_ATTEMPT_WAS_CUT_SHORT, RED)


def test_the_band_tells_the_keys_of_the_person_and_of_the_guide_apart() -> None:
    words = words_on_the_band(MOMENT_ON_THE_WAY)

    assert "블록 자리 2번" in words.keys
    assert "사람의 모형이 누르는 키: ↑ ← W" in words.keys
    assert "길잡이가 대신 누르는 키: D" in words.keys


def test_while_the_result_is_shown_no_keys_are_written() -> None:
    moment = dataclasses.replace(MOMENT_ON_THE_WAY, is_showing_the_result=True, outcome=OUTCOME_SUCCESS)

    words = words_on_the_band(moment)

    assert words.keys.count(WORDS_WHEN_NO_KEY_IS_PRESSED) == 2


def test_a_range_of_equal_values_is_written_once() -> None:
    assert words_of_a_range_of_counts(48, 48) == "48"
    assert words_of_a_range_of_counts(14, 20) == "14~20"
    assert words_of_a_range_of_seconds(8.53, 8.54) == "8.5"
    assert words_of_a_range_of_seconds(8.53, 11.1) == "8.5~11.1"


def test_the_summary_counts_the_successes_and_the_steps_of_the_guide() -> None:
    attempts = [
        attempt_with(OUTCOME_SUCCESS, 255, 48, 19),
        attempt_with(OUTCOME_TIME_OVER, 1200, 40, 3),
        attempt_with(OUTCOME_SUCCESS, 333, 48, 20),
    ]

    summary = summary_of(attempts)

    assert summary.number_of_attempts == 3
    assert summary.number_of_successes == 2
    assert summary.shortest_seconds_of_a_success == 8.5
    assert summary.longest_seconds_of_a_success == 11.1
    assert (summary.fewest_steps_the_guide_turned_the_jaws, summary.most_steps_the_guide_turned_the_jaws) == (40, 48)
    assert (summary.fewest_steps_the_guide_moved_the_hand, summary.most_steps_the_guide_moved_the_hand) == (3, 20)


def test_the_summary_of_no_attempts_holds_zeros() -> None:
    summary = summary_of([])

    assert summary.number_of_attempts == 0
    assert summary.number_of_successes == 0
    assert summary.longest_seconds_of_a_success == 0.0


def test_the_last_card_is_green_when_every_place_succeeded_and_the_records_are_sound() -> None:
    summary = summary_of([attempt_with(OUTCOME_SUCCESS, 255, 48, 19), attempt_with(OUTCOME_SUCCESS, 333, 48, 20)])

    rows = rows_of_the_last_card(summary, number_of_successes_wanted=2, records_are_sound=True)

    assert rows[0].label == "정상"
    assert rows[0].color == GREEN
    assert "시도 2번 가운데 2번" in rows[0].text
    assert "8.5~11.1초" in rows[0].text
    assert "턱 돌리기 48개, 손 옮기기 19~20개" in rows[1].text
    assert rows[2].color == GREEN


def test_the_last_card_is_red_when_a_place_is_missing_or_a_record_fails() -> None:
    summary = summary_of([attempt_with(OUTCOME_SUCCESS, 255, 48, 19), attempt_with(OUTCOME_TIME_OVER, 1200, 48, 3)])

    rows = rows_of_the_last_card(summary, number_of_successes_wanted=2, records_are_sound=False)

    assert rows[0].label == "문제"
    assert rows[0].color == RED
    assert rows[2].color == RED


def test_the_first_card_tells_what_is_normal_and_what_is_a_problem() -> None:
    labels = [row.label for row in rows_of_the_first_card()]

    assert labels == ["무엇", "길잡이", "정상이면", "문제이면", "볼 곳"]
