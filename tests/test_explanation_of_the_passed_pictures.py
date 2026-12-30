"""장면을 넘기는 영상의 글과 색: 섞인 장면은 빨강, 온전한 장면은 초록이고 숫자는 기록에서 온다."""

import numpy
import pytest
from explained_video import GREEN, RED
from explanation_of_the_passed_pictures import (
    ResultsOnTheLastCard,
    StripOfAPicture,
    rows_of_the_first_card,
    rows_of_the_last_card,
    strips_of,
    verdict_of_a_handover,
    verdict_of_a_picture,
    verdict_of_the_camera,
)
from read_pictures_with_and_without_borrowing import PicturesSeen
from summary_of_the_passing_of_pictures import EffectOfASlowReceiver, Latency

NANOSECONDS_IN_A_MILLISECOND = 1_000_000


def latency_with(way: str, late_ms: float) -> Latency:
    return Latency(
        way=way,
        height=1080,
        pictures_sent=1000,
        pictures_received=1000,
        until_it_may_read_p50_ms=late_ms / 2,
        until_it_may_read_p99_ms=late_ms,
        until_it_may_read_longest_ms=late_ms * 2,
        until_it_has_read_p50_ms=late_ms,
        until_it_has_read_p99_ms=late_ms,
        until_it_has_read_longest_ms=late_ms,
        processor_time_for_a_picture_ms=1.0,
        torn_pictures=0,
        pictures_out_of_order=0,
    )


def slow_receiver_with(way: str, late_pictures: int) -> EffectOfASlowReceiver:
    return EffectOfASlowReceiver(
        way=way,
        height=720,
        pictures_sent=300,
        pictures_received=100,
        pictures_a_period_late_or_more=late_pictures,
        latest_picture_ms=0.0,
        longest_handover_ms=0.0,
    )


def pictures_with_the_numbers(numbers_of_the_rows: list[list[int]]) -> PicturesSeen:
    numbers = numpy.array(numbers_of_the_rows, dtype=numpy.int64)
    pictures = numpy.zeros((len(numbers), numbers.shape[1], 2, 3), dtype=numpy.uint8)
    return PicturesSeen(pictures, numbers)


def results_with(late_ms_when_borrowed: float) -> ResultsOnTheLastCard:
    return ResultsOnTheLastCard(
        without_protection=pictures_with_the_numbers([[4, 4, 5], [7, 8, 8], [9, 9, 9]]),
        borrowing=pictures_with_the_numbers([[4, 4, 4], [7, 7, 7]]),
        latencies={
            "borrowing": latency_with("borrowing", late_ms_when_borrowed),
            "copying": latency_with("copying", 1.5),
            "socket": latency_with("socket", 1.75),
        },
        slow_receivers={
            "borrowing": slow_receiver_with("borrowing", 0),
            "copying": slow_receiver_with("copying", 0),
            "socket": slow_receiver_with("socket", 296),
        },
        where_it_was_measured="시험한 PC",
    )


def test_a_whole_picture_is_one_strip() -> None:
    assert strips_of(numpy.array([6, 6, 6, 6])) == [StripOfAPicture(0, 4, 6)]


def test_a_picture_is_cut_where_the_number_changes() -> None:
    strips = strips_of(numpy.array([6, 6, 7, 9, 9]))
    assert strips == [StripOfAPicture(0, 2, 6), StripOfAPicture(2, 3, 7), StripOfAPicture(3, 5, 9)]


def test_a_mixed_picture_is_a_problem_and_a_whole_one_is_normal() -> None:
    mixed = verdict_of_a_picture(numpy.array([6, 6, 7]))
    whole = verdict_of_a_picture(numpy.array([6, 6, 6]))
    assert (mixed.words, mixed.color) == ("문제: 6, 7번째 장면이 섞임", RED)
    assert (whole.words, whole.color) == ("정상: 6번째 장면 하나뿐", GREEN)


@pytest.mark.parametrize(("late_ms", "color"), [(0.333, GREEN), (0.334, RED)])
def test_a_handover_is_judged_by_one_percent_of_a_period(late_ms: float, color: tuple[int, int, int]) -> None:
    assert verdict_of_a_handover(latency_with("borrowing", late_ms)).color == color


@pytest.mark.parametrize(("late_ms", "color"), [(33, GREEN), (34, RED)])
def test_a_camera_is_late_after_a_whole_period(late_ms: int, color: tuple[int, int, int]) -> None:
    lateness_ns = numpy.array([0, late_ms * NANOSECONDS_IN_A_MILLISECOND])
    assert verdict_of_the_camera(lateness_ns, "링").color == color


def test_the_last_card_takes_its_numbers_from_the_records() -> None:
    torn, handover, camera, _, place = rows_of_the_last_card(results_with(late_ms_when_borrowed=0.25))
    assert "지키지 않으면 3장 가운데 2장, 빌려 읽으면 2장 가운데 0장" in torn.text
    assert "빌려 쓰기 0.25ms, 복사하기 1.50ms, 소켓 1.75ms" in handover.text
    assert "링은 300장 가운데 0장, 소켓은 300장 가운데 296장" in camera.text
    assert [torn.color, handover.color, camera.color] == [GREEN, GREEN, GREEN]
    assert place.text == "시험한 PC"


def test_the_last_card_shows_a_missed_limit_in_red() -> None:
    handover = rows_of_the_last_card(results_with(late_ms_when_borrowed=0.5))[1]
    assert handover.color == RED


def test_the_first_card_says_what_is_normal_and_what_is_a_problem() -> None:
    labels = [row.label for row in rows_of_the_first_card()]
    assert labels == ["무엇", "정상이면", "문제이면", "볼 곳", "차례"]
