"""드라이버와 모터 사이에 끼어, 오가는 바이트를 그대로 넘기며 시각과 함께 적는다.

    드라이버 <──> 새 가짜 포트(--link) <──> 이 프로그램 <──> 모터의 포트(--port)

드라이버에게는 --link를 포트로 준다. 선에서 바이트가 깨지는 일도 흉내 낼 수 있다. --spoil-the-answers-of 4
--one-in 150을 주면 4번 모터의 답 150개마다 하나에서 비트 하나를 뒤집는다.

실행: python teleop_eval/write_down_the_bytes_of_the_motors.py --port <모터의 포트> --link <새 포트>
          --output <적을 파일.npz>
Ctrl+C로 끝내면 파일을 쓴다.
"""

import argparse
import os
import select
import signal
import termios
import time
import tty
from pathlib import Path
from types import FrameType

from bytes_of_the_motors import HEADER, PLACE_OF_THE_FIRST_VALUE, BytesKeptInOrder, write_the_bytes

MOST_BYTES_AT_ONCE = 4096
SECONDS_BETWEEN_TWO_LOOKS_AT_THE_SIGNAL = 0.2


class AnswersToSpoil:
    """정한 모터의 답을 세어, 몇 개마다 하나에서 첫 값의 맨 아래 비트를 뒤집는다."""

    def __init__(self, motor: int, one_in: int) -> None:
        self._start_of_the_answer = HEADER + bytes([motor])
        self._one_in = one_in
        self._number_of_answers = 0

    def passed_on(self, chunk: bytes) -> bytes:
        start = chunk.find(self._start_of_the_answer)
        place = start + PLACE_OF_THE_FIRST_VALUE
        if self._one_in == 0 or start < 0 or place >= len(chunk):
            return chunk
        self._number_of_answers += 1
        if self._number_of_answers % self._one_in != 0:
            return chunk
        spoiled = bytearray(chunk)
        spoiled[place] ^= 1
        return bytes(spoiled)


class PortInBetween:
    def __init__(self, port_of_the_motors: Path, link_for_the_driver: Path) -> None:
        self._motors = os.open(port_of_the_motors, os.O_RDWR | os.O_NOCTTY)
        make_it_raw(self._motors)
        # 드라이버 쪽 끝도 하나 열어 둔다. 드라이버가 닫았다가 다시 열어도 포트가 없어지지 않는다.
        self._driver, self._other_end = os.openpty()
        make_it_raw(self._other_end)
        self._link = link_for_the_driver
        self._link.unlink(missing_ok=True)
        self._link.symlink_to(os.ttyname(self._other_end))

    def wait_for_bytes(self) -> list[int]:
        readable, _, _ = select.select([self._motors, self._driver], [], [], SECONDS_BETWEEN_TWO_LOOKS_AT_THE_SIGNAL)
        return readable

    def comes_from_a_motor(self, descriptor: int) -> bool:
        return descriptor == self._motors

    def pass_on(self, chunk: bytes, *, comes_from_a_motor: bool) -> None:
        if comes_from_a_motor:
            os.write(self._driver, chunk)
        else:
            os.write(self._motors, chunk)

    def close(self) -> None:
        self._link.unlink(missing_ok=True)
        for descriptor in (self._motors, self._driver, self._other_end):
            os.close(descriptor)


def make_it_raw(descriptor: int) -> None:
    """보낸 바이트가 되돌아오거나 줄바꿈으로 바뀌지 않게 한다. 빠르기는 실제 모터의 1Mbps다."""
    tty.setraw(descriptor)
    settings = termios.tcgetattr(descriptor)
    settings[tty.ISPEED] = settings[tty.OSPEED] = termios.B1000000
    termios.tcsetattr(descriptor, termios.TCSANOW, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description="드라이버와 모터 사이를 지나는 바이트를 적는다")
    parser.add_argument("--port", type=Path, required=True)
    parser.add_argument("--link", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spoil-the-answers-of", type=int, default=0)
    parser.add_argument("--one-in", type=int, default=0)
    arguments = parser.parse_args()
    signals = []

    def remember(number: int, _frame: FrameType | None) -> None:
        signals.append(number)

    signal.signal(signal.SIGINT, remember)
    signal.signal(signal.SIGTERM, remember)
    port = PortInBetween(arguments.port, arguments.link)
    print(f"드라이버의 포트: {arguments.link}", flush=True)
    answers = AnswersToSpoil(arguments.spoil_the_answers_of, arguments.one_in)
    kept = BytesKeptInOrder()
    while len(signals) == 0:
        for descriptor in port.wait_for_bytes():
            chunk = os.read(descriptor, MOST_BYTES_AT_ONCE)
            comes_from_a_motor = port.comes_from_a_motor(descriptor)
            if comes_from_a_motor:
                chunk = answers.passed_on(chunk)
            port.pass_on(chunk, comes_from_a_motor=comes_from_a_motor)
            kept.keep(time.time_ns(), chunk, comes_from_a_motor=comes_from_a_motor)
    port.close()
    passed = kept.bytes_that_passed()
    write_the_bytes(arguments.output, passed)
    print(f"덩어리 {len(passed.lengths)}개, {len(passed.contents)}바이트를 {arguments.output}에 썼다")


if __name__ == "__main__":
    main()
