"""지켜보는 쪽(systemd나 keep_the_node_alive.py)에 살아 있다고 알린다. 지켜보는 쪽이 없으면 아무것도 하지 않는다.

지켜보는 쪽은 받을 소켓의 이름을 환경 변수 NOTIFY_SOCKET에 적어 준다. 약속은 watch_over_a_process.py에 적었다.
"""

import os
import socket

from watch_over_a_process import MICROSECONDS_IN_A_SECOND, START_OF_A_NEW_LIMIT

VARIABLE_WITH_THE_SOCKET = "NOTIFY_SOCKET"
WORDS_OF_LIFE = "WATCHDOG=1"
# 이름이 @로 시작하면 파일이 아니라 리눅스의 이름 없는 공간에 있는 소켓이다.
MARK_OF_AN_ABSTRACT_SOCKET = "@"


class TellTheWatcher:
    def __init__(self) -> None:
        self._address = address_in(os.environ.get(VARIABLE_WITH_THE_SOCKET, ""))
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC | socket.SOCK_NONBLOCK)

    def i_am_alive(self) -> None:
        self._say(WORDS_OF_LIFE)

    def let_me_be_silent_for(self, seconds: float) -> None:
        """이제부터 이만큼은 소식이 없어도 죽이지 말라고 한다."""
        self._say(f"{START_OF_A_NEW_LIMIT}{round(seconds * MICROSECONDS_IN_A_SECOND)}")

    def _say(self, words: str) -> None:
        if self._address == "":
            return
        try:
            self._socket.sendto(words.encode(), self._address)
        except (BlockingIOError, ConnectionRefusedError, FileNotFoundError):
            # 지켜보는 쪽이 밀려 있거나 없어졌다. 알리지 못한 것 때문에 하던 일을 멈추지는 않는다.
            return


def address_in(name_of_the_socket: str) -> str:
    if name_of_the_socket.startswith(MARK_OF_AN_ABSTRACT_SOCKET):
        return "\0" + name_of_the_socket.removeprefix(MARK_OF_AN_ABSTRACT_SOCKET)
    return name_of_the_socket
