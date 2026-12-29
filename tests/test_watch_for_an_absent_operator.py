"""조종하는 사람이 자리에 없는지를 보는 코드의 테스트."""

from watch_for_an_absent_operator import (
    END_THE_SESSION,
    NOTHING_TO_DO,
    SECONDS_WITHOUT_A_KEY_BEFORE_ENDING,
    SECONDS_WITHOUT_A_KEY_BEFORE_TELLING,
    TELL_THE_OPERATOR,
    WatchForAnAbsentOperator,
)

START = 100.0
A_MOMENT = 1.0


def test_nothing_is_done_while_the_keys_keep_coming() -> None:
    watch = WatchForAnAbsentOperator(START)

    assert watch.what_to_do(START + SECONDS_WITHOUT_A_KEY_BEFORE_TELLING - A_MOMENT) == NOTHING_TO_DO


def test_the_operator_is_told_once_after_the_first_wait() -> None:
    watch = WatchForAnAbsentOperator(START)
    time_to_tell = START + SECONDS_WITHOUT_A_KEY_BEFORE_TELLING

    assert watch.what_to_do(time_to_tell) == TELL_THE_OPERATOR
    assert watch.what_to_do(time_to_tell + A_MOMENT) == NOTHING_TO_DO


def test_the_session_ends_after_the_long_wait() -> None:
    watch = WatchForAnAbsentOperator(START)

    assert watch.what_to_do(START + SECONDS_WITHOUT_A_KEY_BEFORE_ENDING) == END_THE_SESSION


def test_a_key_starts_the_wait_again_and_the_operator_can_be_told_again() -> None:
    watch = WatchForAnAbsentOperator(START)
    time_of_the_key = START + SECONDS_WITHOUT_A_KEY_BEFORE_TELLING + A_MOMENT
    watch.what_to_do(time_of_the_key - A_MOMENT)

    watch.a_key_came(time_of_the_key)

    assert watch.seconds_without_a_key(time_of_the_key + A_MOMENT) == A_MOMENT
    assert watch.what_to_do(time_of_the_key + A_MOMENT) == NOTHING_TO_DO
    assert watch.what_to_do(time_of_the_key + SECONDS_WITHOUT_A_KEY_BEFORE_TELLING) == TELL_THE_OPERATOR


def test_the_waits_can_be_set_shorter() -> None:
    watch = WatchForAnAbsentOperator(START, seconds_before_telling=2.0, seconds_before_ending=5.0)

    assert watch.what_to_do(START + 2.0) == TELL_THE_OPERATOR
    assert watch.what_to_do(START + 5.0) == END_THE_SESSION
