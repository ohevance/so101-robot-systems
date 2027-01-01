"""프로세스 하나를 지켜보며 언제 죽이고 언제 다시 켤지 정한다. 정하기만 하고 하지는 않는다. 시각은 밖에서 준다.

지켜보는 약속은 systemd의 것(sd_notify)이다. 지켜보이는 쪽은 살아 있다는 글(WATCHDOG=1)을 되풀이해 보낸다. 그래서 같은
프로그램을 고치지 않고 systemd의 서비스(Type=notify, WatchdogSec=)로도 돌릴 수 있다.

  READY=1            다 켜졌다
  WATCHDOG=1         살아 있다
  WATCHDOG_USEC=N    이제부터 N마이크로초까지는 소식이 없어도 된다(정책을 읽는 것처럼 오래 걸리는 일을 하기 전에 보낸다)

죽은 프로세스는 운영체제가 알려 준다. 굳은 프로세스(끝나지 않는 계산, 풀리지 않는 잠금)는 소식이 끊긴 것으로만 안다.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum

MICROSECONDS_IN_A_SECOND = 1_000_000
START_OF_A_NEW_LIMIT = "WATCHDOG_USEC="
WORDS_OF_A_LIVING_PROCESS = ("READY=1", "WATCHDOG=1")


class WhatToDo(Enum):
    WAIT = "wait"
    START = "start"
    KILL = "kill"
    GIVE_UP = "give up"


@dataclass(frozen=True)
class LimitsOfTheWatch:
    """단위는 모두 초다."""

    longest_start: float = 60.0
    longest_silence: float = 2.0
    # 죽은 뒤 다시 켜기까지. 켜자마자 또 죽으면 두 배씩 늘린다. 이만큼 넘게 살았으면 처음으로 되돌린다.
    first_rest: float = 0.5
    longest_rest: float = 10.0
    life_that_counts_as_good: float = 10.0
    # 이 시간 안에 이보다 많이 죽으면 그만둔다. 되풀이해 켜도 되지 않는 것은 사람이 봐야 한다.
    most_deaths: int = 5
    within: float = 60.0


class WatchOverAProcess:
    def __init__(self, limits: LimitsOfTheWatch) -> None:
        self.why = ""
        self._limits = limits
        self._longest_silence = limits.longest_silence
        self._rest = limits.first_rest
        self._time_to_start: float | None = 0.0
        self._started_at = 0.0
        self._last_word_at: float | None = None
        self._deaths: deque[float] = deque()

    def has_started(self, now: float) -> None:
        self._time_to_start = None
        self._started_at = now
        self._last_word_at = None
        self._longest_silence = self._limits.longest_silence

    def has_said(self, words: str, now: float) -> None:
        """한 번에 여러 줄이 올 수 있다. 모르는 줄은 지나친다."""
        for line in words.splitlines():
            if line.startswith(START_OF_A_NEW_LIMIT):
                self._longest_silence = int(line.removeprefix(START_OF_A_NEW_LIMIT)) / MICROSECONDS_IN_A_SECOND
                self._last_word_at = now
            elif line in WORDS_OF_A_LIVING_PROCESS:
                self._last_word_at = now

    def has_ended(self, now: float) -> None:
        if now - self._started_at >= self._limits.life_that_counts_as_good:
            self._rest = self._limits.first_rest
        self._time_to_start = now + self._rest
        self._rest = min(2.0 * self._rest, self._limits.longest_rest)
        self._deaths.append(now)
        while now - self._deaths[0] > self._limits.within:
            self._deaths.popleft()

    def what_to_do(self, now: float) -> WhatToDo:
        if self._time_to_start is not None:
            return self._what_to_do_without_a_process(now, self._time_to_start)
        if self._last_word_at is None:
            silence = now - self._started_at
            longest_silence = self._limits.longest_start
        else:
            silence = now - self._last_word_at
            longest_silence = self._longest_silence
        if silence <= longest_silence:
            return WhatToDo.WAIT
        self.why = f"{silence:.1f}초 동안 소식이 없다"
        return WhatToDo.KILL

    def _what_to_do_without_a_process(self, now: float, time_to_start: float) -> WhatToDo:
        if len(self._deaths) > self._limits.most_deaths:
            self.why = f"{self._limits.within:.0f}초 안에 {len(self._deaths)}번 죽었다"
            return WhatToDo.GIVE_UP
        if now < time_to_start:
            return WhatToDo.WAIT
        return WhatToDo.START
