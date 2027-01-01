#!/usr/bin/env python3
"""노드 하나를 켜고 지켜본다. 죽으면 다시 켜고, 굳으면(소식이 끊기면) 죽이고 다시 켠다.

실행: keep_the_node_alive.py [--longest-silence 2.0] -- <켤 명령...>

launch 파일은 노드의 prefix로 이것을 앞에 붙인다. Ctrl+C와 종료 신호는 노드에 전하고, 노드가 끝나면 함께 끝난다.
약속은 systemd의 것과 같다(teleop_eval/watch_over_a_process.py).
"""

import argparse
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
from types import FrameType

from watch_over_a_process import LimitsOfTheWatch, WatchOverAProcess, WhatToDo

SECONDS_BETWEEN_TWO_LOOKS = 0.05
SECONDS_TO_END_BY_ITSELF = 5.0
LONGEST_WORDS_IN_BYTES = 4096
# prctl의 PR_SET_PDEATHSIG. 부모가 죽으면 자식도 이 신호를 받는다.
SIGNAL_WHEN_THE_PARENT_DIES = 1


def die_with_the_parent() -> None:
    """지켜보던 쪽이 죽었는데 노드만 남아 팔을 움직이는 일이 없게 한다."""
    ctypes.CDLL(None).prctl(SIGNAL_WHEN_THE_PARENT_DIES, signal.SIGKILL)


class KeeperOfANode:
    def __init__(self, command: list[str], limits: LimitsOfTheWatch) -> None:
        self._command = command
        self._watch = WatchOverAProcess(limits)
        self._node: subprocess.Popen[bytes] | None = None
        self._should_end = False
        name = f"so101-{os.getpid()}"
        self._ear = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC | socket.SOCK_NONBLOCK)
        self._ear.bind("\0" + name)
        self._environment = os.environ | {"NOTIFY_SOCKET": "@" + name}

    def end(self, _number: int, _frame: FrameType | None) -> None:
        self._should_end = True

    def keep(self) -> int:
        """끝내라고 할 때까지 지켜본다. 노드가 되풀이해 죽어 그만두면 1을 돌려준다."""
        while not self._should_end:
            now = time.monotonic()
            self._listen(now)
            if self._node is not None and self._node.poll() is not None:
                self._tell(f"노드가 끝났다(종료 코드 {self._node.returncode})")
                self._node = None
                self._watch.has_ended(now)
            what_to_do = self._watch.what_to_do(now)
            if what_to_do == WhatToDo.START:
                self._start(now)
            elif what_to_do == WhatToDo.KILL:
                self._tell(f"노드를 죽인다: {self._watch.why}")
                self._node.kill()
                self._node.wait()
            elif what_to_do == WhatToDo.GIVE_UP:
                self._tell(f"그만둔다: {self._watch.why}")
                return 1
            time.sleep(SECONDS_BETWEEN_TWO_LOOKS)
        self._let_the_node_end()
        return 0

    def _start(self, now: float) -> None:
        # 새 묶음(session)에서 켠다. 터미널의 Ctrl+C를 노드가 따로 받지 않고, 여기서 한 번만 전한다.
        self._node = subprocess.Popen(
            self._command, env=self._environment, start_new_session=True, preexec_fn=die_with_the_parent
        )
        self._watch.has_started(now)

    def _listen(self, now: float) -> None:
        while True:
            try:
                words = self._ear.recv(LONGEST_WORDS_IN_BYTES)
            except BlockingIOError:
                return
            self._watch.has_said(words.decode(errors="replace"), now)

    def _let_the_node_end(self) -> None:
        if self._node is None:
            return
        self._node.send_signal(signal.SIGINT)
        try:
            self._node.wait(timeout=SECONDS_TO_END_BY_ITSELF)
        except subprocess.TimeoutExpired:
            self._node.kill()
            self._node.wait()

    def _tell(self, what: str) -> None:
        print(f"[지켜봄] {what}", file=sys.stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="노드를 켜고, 죽거나 굳으면 다시 켠다")
    parser.add_argument("--longest-silence", type=float, default=LimitsOfTheWatch.longest_silence)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command
    if command[:1] == ["--"]:
        command = command[1:]
    if len(command) == 0:
        parser.error("켤 명령이 없습니다")
    keeper = KeeperOfANode(command, LimitsOfTheWatch(longest_silence=arguments.longest_silence))
    signal.signal(signal.SIGINT, keeper.end)
    signal.signal(signal.SIGTERM, keeper.end)
    return keeper.keep()


if __name__ == "__main__":
    sys.exit(main())
