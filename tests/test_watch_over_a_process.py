"""프로세스를 지켜보는 판단의 테스트. 시계 대신 시각을 준다."""

import socket

import pytest
from tell_the_watcher import TellTheWatcher
from watch_over_a_process import LimitsOfTheWatch, WatchOverAProcess, WhatToDo

LIMITS = LimitsOfTheWatch()


def watch_that_started_at(now: float) -> WatchOverAProcess:
    watch = WatchOverAProcess(LIMITS)
    assert watch.what_to_do(now) == WhatToDo.START
    watch.has_started(now)
    return watch


@pytest.mark.parametrize(("now", "expected"), [(12.0, WhatToDo.WAIT), (12.1, WhatToDo.KILL)])
def test_a_process_that_falls_silent_is_killed(now: float, expected: WhatToDo) -> None:
    watch = watch_that_started_at(5.0)
    watch.has_said("WATCHDOG=1", 10.0)
    assert watch.what_to_do(now) == expected


@pytest.mark.parametrize(("now", "expected"), [(65.0, WhatToDo.WAIT), (65.1, WhatToDo.KILL)])
def test_a_start_may_take_longer(now: float, expected: WhatToDo) -> None:
    assert watch_that_started_at(5.0).what_to_do(now) == expected


def test_a_process_may_ask_for_a_longer_silence() -> None:
    """정책을 읽는 동안에는 30초까지 기다려 달라고 한다. 다 읽으면 2초로 되돌린다."""
    watch = watch_that_started_at(0.0)
    watch.has_said("WATCHDOG_USEC=30000000", 1.0)
    assert watch.what_to_do(31.0) == WhatToDo.WAIT
    watch.has_said("WATCHDOG_USEC=2000000\nWATCHDOG=1", 31.0)
    assert watch.what_to_do(33.0) == WhatToDo.WAIT
    assert watch.what_to_do(33.1) == WhatToDo.KILL


def test_the_longer_silence_is_forgotten_by_the_next_process() -> None:
    watch = watch_that_started_at(0.0)
    watch.has_said("WATCHDOG_USEC=30000000", 1.0)
    watch.has_ended(20.0)
    watch.has_started(21.0)
    watch.has_said("READY=1", 22.0)
    assert watch.what_to_do(24.1) == WhatToDo.KILL


def test_a_dead_process_is_started_again_after_a_rest() -> None:
    watch = watch_that_started_at(0.0)
    watch.has_ended(20.0)
    assert watch.what_to_do(20.4) == WhatToDo.WAIT
    assert watch.what_to_do(20.5) == WhatToDo.START


def test_the_rest_grows_while_the_process_keeps_dying() -> None:
    watch = watch_that_started_at(0.0)
    rests = []
    now = 0.0
    for _ in range(4):
        now += 1.0
        watch.has_ended(now)
        rest = 0.0
        while watch.what_to_do(now + rest) == WhatToDo.WAIT:
            rest += 0.5
        rests.append(rest)
        now += rest
        watch.has_started(now)
    assert rests == [0.5, 1.0, 2.0, 4.0]


def test_too_many_deaths_in_a_minute_end_the_watch() -> None:
    watch = watch_that_started_at(0.0)
    for number in range(LIMITS.most_deaths):
        watch.has_ended(10.0 * number)
        assert watch.what_to_do(10.0 * number + 9.9) == WhatToDo.START
    watch.has_ended(10.0 * LIMITS.most_deaths)
    assert watch.what_to_do(10.0 * LIMITS.most_deaths) == WhatToDo.GIVE_UP


def test_words_that_are_not_known_do_not_count() -> None:
    watch = watch_that_started_at(0.0)
    watch.has_said("READY=1", 1.0)
    watch.has_said("STATUS=아직 살아 있다", 3.0)
    assert watch.what_to_do(3.1) == WhatToDo.KILL


def test_the_words_reach_the_one_who_watches(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as ear:
        ear.bind("\0so101-test-of-the-watcher")
        ear.settimeout(1.0)
        monkeypatch.setenv("NOTIFY_SOCKET", "@so101-test-of-the-watcher")
        teller = TellTheWatcher()
        teller.i_am_alive()
        teller.let_me_be_silent_for(30.0)
        assert ear.recv(100) == b"WATCHDOG=1"
        assert ear.recv(100) == b"WATCHDOG_USEC=30000000"
    # 듣는 쪽이 없어져도 하던 일은 이어서 한다.
    teller.i_am_alive()


def test_without_a_watcher_nothing_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    TellTheWatcher().i_am_alive()
