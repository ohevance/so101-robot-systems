"""장면을 다른 프로세스로 넘기는 영상에 넣을 글과 색을 정한다: 그림 아래의 판정, 앞뒤 설명 화면의 줄.

초록은 정상, 빨강은 문제다. 숫자는 모두 잰 기록(summary_of_the_passing_of_pictures.py)과 본 장면의 기록
(read_pictures_with_and_without_borrowing.py)에서 읽는다. 이 파일은 그림을 그리지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy
from explained_video import BLUE, GREEN, LESS_DARK, RED, RowOfACard
from numpy.typing import NDArray
from read_pictures_with_and_without_borrowing import PicturesSeen, number_of_torn_pictures
from summary_of_the_passing_of_pictures import (
    LONGEST_HANDOVER_MS,
    NANOSECONDS_IN_A_MILLISECOND,
    TIME_BETWEEN_PICTURES_MS,
    EffectOfASlowReceiver,
    Latency,
)

HEADING_OF_THE_VIDEO = "카메라 장면을 복사하지 않고 다른 프로그램에 넘기기"
HEADING_OF_THE_RESULT = "결과: 카메라 장면을 복사하지 않고 넘기기"
NAMES_OF_THE_WAYS = {"borrowing": "빌려 쓰기", "copying": "복사하기", "socket": "소켓"}
COPIES_OF_THE_WAYS = {"borrowing": "복사 0번", "copying": "복사 2번", "socket": "복사 2번, 커널을 거침"}
MILLISECONDS_IN_A_SECOND = 1000.0


@dataclass(frozen=True)
class Verdict:
    """색을 채운 상자 하나에 적는 글과 그 색."""

    words: str
    color: tuple[int, int, int]


@dataclass(frozen=True)
class StripOfAPicture:
    """본 그림에서 같은 장면의 줄이 이어지는 띠. end_row는 띠의 바로 다음 줄이다."""

    first_row: int
    end_row: int
    number_of_the_picture: int


@dataclass(frozen=True)
class ResultsOnTheLastCard:
    without_protection: PicturesSeen
    borrowing: PicturesSeen
    latencies: dict[str, Latency]
    slow_receivers: dict[str, EffectOfASlowReceiver]
    where_it_was_measured: str


def strips_of(numbers_of_the_rows: NDArray[numpy.int64]) -> list[StripOfAPicture]:
    """장면의 번호가 바뀌는 줄에서 나눈 띠들. 온전한 그림은 띠가 하나다."""
    starts = [0, *(numpy.flatnonzero(numpy.diff(numbers_of_the_rows)) + 1).tolist()]
    ends = [*starts[1:], len(numbers_of_the_rows)]
    strips = []
    for first_row, end_row in zip(starts, ends, strict=True):
        strips.append(StripOfAPicture(first_row, end_row, int(numbers_of_the_rows[first_row])))
    return strips


def verdict_of_a_picture(numbers_of_the_rows: NDArray[numpy.int64]) -> Verdict:
    numbers = numpy.unique(numbers_of_the_rows).tolist()
    if len(numbers) == 1:
        return Verdict(f"정상: {numbers[0]}번째 장면 하나뿐", GREEN)
    listed = ", ".join(str(number) for number in numbers)
    return Verdict(f"문제: {listed}번째 장면이 섞임", RED)


def verdict_of_a_handover(latency: Latency) -> Verdict:
    """넘기는 시간(p99)이 한 주기의 1% 안인가."""
    late_ms = latency.until_it_may_read_p99_ms
    if late_ms <= LONGEST_HANDOVER_MS:
        return Verdict(f"정상: {late_ms:.2f}ms, 기준 안", GREEN)
    return Verdict(f"문제: {late_ms:.2f}ms, 기준을 넘음", RED)


def verdict_of_the_camera(lateness_ns: NDArray[numpy.int64], name_of_the_way: str) -> Verdict:
    """읽는 쪽이 느린 동안 카메라가 가장 많이 밀린 시간."""
    latest_ms = float(lateness_ns.max()) / NANOSECONDS_IN_A_MILLISECOND
    if latest_ms < TIME_BETWEEN_PICTURES_MS:
        return Verdict(f"정상: {name_of_the_way}, 카메라가 제때 냄", GREEN)
    latest_seconds = latest_ms / MILLISECONDS_IN_A_SECOND
    return Verdict(f"문제: {name_of_the_way}, 카메라가 {latest_seconds:.1f}초 밀림", RED)


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard(
            "무엇", BLUE, "카메라 프로그램이 쓴 장면을, 추론을 하는 다른 프로그램이 같은 메모리에서 바로 읽는다."
        ),
        RowOfACard("정상이면", GREEN, "팔이 이어져 보인다. 그림 하나에 한 순간만 있다."),
        RowOfACard("문제이면", RED, "팔이 조각으로 어긋난다. 읽는 도중에 다음 장면이 덮은 것이다."),
        RowOfACard("볼 곳", LESS_DARK, "상자의 색과 글. 초록은 정상, 빨강은 문제다."),
        RowOfACard(
            "차례", LESS_DARK, "1 그림이 깨지는가, 2 얼마나 빨리 넘기는가, 3 느린 프로그램이 카메라를 멈추는가."
        ),
    ]


def rows_of_the_last_card(results: ResultsOnTheLastCard) -> list[RowOfACard]:
    return [
        row_of_the_torn_pictures(results),
        row_of_the_handover(results),
        row_of_the_camera(results),
        RowOfACard("뜻", BLUE, "장면이 커져도 넘기는 시간이 늘지 않고, 느린 프로그램이 카메라를 멈추지 못한다."),
        RowOfACard("잰 곳", LESS_DARK, results.where_it_was_measured),
    ]


def row_of_the_torn_pictures(results: ResultsOnTheLastCard) -> RowOfACard:
    torn_without_protection = number_of_torn_pictures(results.without_protection)
    torn_when_borrowed = number_of_torn_pictures(results.borrowing)
    words = (
        f"깨진 그림: 지키지 않으면 {len(results.without_protection.pictures)}장 가운데 {torn_without_protection}장, "
        f"빌려 읽으면 {len(results.borrowing.pictures)}장 가운데 {torn_when_borrowed}장."
    )
    return RowOfACard("깨짐", color_of_a_row(is_normal=torn_when_borrowed == 0), words)


def row_of_the_handover(results: ResultsOnTheLastCard) -> RowOfACard:
    parts = []
    for way, latency in results.latencies.items():
        parts.append(f"{NAMES_OF_THE_WAYS[way]} {latency.until_it_may_read_p99_ms:.2f}ms")
    is_within_the_limit = results.latencies["borrowing"].until_it_may_read_p99_ms <= LONGEST_HANDOVER_MS
    words = f"1920x1080 한 장을 넘기는 시간(100장 가운데 99장이 이 안): {', '.join(parts)}."
    return RowOfACard("시간", color_of_a_row(is_normal=is_within_the_limit), words)


def row_of_the_camera(results: ResultsOnTheLastCard) -> RowOfACard:
    ring = results.slow_receivers["borrowing"]
    socket = results.slow_receivers["socket"]
    words = (
        f"읽는 쪽이 한 장에 0.1초를 쓸 때 카메라가 밀린 장면: 링은 {ring.pictures_sent}장 가운데 "
        f"{ring.pictures_a_period_late_or_more}장, 소켓은 {socket.pictures_sent}장 가운데 "
        f"{socket.pictures_a_period_late_or_more}장."
    )
    return RowOfACard("카메라", color_of_a_row(is_normal=ring.pictures_a_period_late_or_more == 0), words)


def color_of_a_row(*, is_normal: bool) -> tuple[int, int, int]:
    if is_normal:
        return GREEN
    return RED
