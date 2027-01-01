"""드라이버와 모터 사이에 지나간 바이트의 기록. 패킷으로 자르고, 제어 주기마다 묶는다.

패킷의 모양은 묻는 쪽이나 답하는 쪽이나 같다.

  FF FF | 번호 | 길이 | 명령(답에서는 경보) | 값들 | 검사합

길이는 그 뒤에 오는 바이트의 수다. 검사합은 번호부터 마지막 값까지 더한 것을 뒤집은 수의 아래 한 바이트다.
"""

from bisect import bisect_right
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy
from numpy.typing import NDArray

HEADER = b"\xff\xff"
PLACE_OF_THE_ID = 2
PLACE_OF_THE_LENGTH = 3
PLACE_OF_THE_INSTRUCTION = 4
PLACE_OF_THE_FIRST_VALUE = 5
BYTES_BEFORE_THE_COUNTED_ONES = 4
LARGEST_BYTE = 0xFF
# 번호의 자리에 이것이 있으면 모든 모터가 듣는다.
EVERY_MOTOR = 0xFE
READ_TOGETHER = 0x82
WRITE_TOGETHER = 0x83


@dataclass(frozen=True)
class BytesThatPassed:
    """한 번에 지나간 덩어리마다의 때와 방향과 길이, 그리고 모두 이어 붙인 바이트."""

    times_ns: NDArray[numpy.int64]
    come_from_a_motor: NDArray[numpy.bool_]
    lengths: NDArray[numpy.int64]
    contents: NDArray[numpy.uint8]


@dataclass(frozen=True)
class Packet:
    """time_ns는 마지막 바이트가 지나간 때다."""

    time_ns: int
    contents: bytes

    def id_of_the_motor(self) -> int:
        return self.contents[PLACE_OF_THE_ID]

    def instruction(self) -> int:
        return self.contents[PLACE_OF_THE_INSTRUCTION]

    def values(self) -> bytes:
        return self.contents[PLACE_OF_THE_FIRST_VALUE:-1]

    def has_the_right_checksum(self) -> bool:
        return self.contents[-1] == checksum_of(self.contents[PLACE_OF_THE_ID:-1])


@dataclass
class CycleOfTheBus:
    """제어 주기 하나에 지나간 것: 물음 하나, 모터마다의 답, 목표 하나. 오지 않은 답은 answers에 없다."""

    question: Packet
    answers: dict[int, Packet] = field(default_factory=dict)
    goals: Packet | None = None

    def motors_without_a_right_answer(self, ids: tuple[int, ...]) -> list[int]:
        missing = []
        for motor in ids:
            answer = self.answers.get(motor)
            if answer is None or not answer.has_the_right_checksum():
                missing.append(motor)
        return missing


class BytesKeptInOrder:
    """지나가는 바이트를 모은다."""

    def __init__(self) -> None:
        self._times_ns: list[int] = []
        self._come_from_a_motor: list[bool] = []
        self._chunks: list[bytes] = []

    def keep(self, time_ns: int, chunk: bytes, *, comes_from_a_motor: bool) -> None:
        self._times_ns.append(time_ns)
        self._come_from_a_motor.append(comes_from_a_motor)
        self._chunks.append(chunk)

    def bytes_that_passed(self) -> BytesThatPassed:
        return BytesThatPassed(
            times_ns=numpy.array(self._times_ns, dtype=numpy.int64),
            come_from_a_motor=numpy.array(self._come_from_a_motor, dtype=bool),
            lengths=numpy.array([len(chunk) for chunk in self._chunks], dtype=numpy.int64),
            contents=numpy.frombuffer(b"".join(self._chunks), dtype=numpy.uint8),
        )


def checksum_of(counted: bytes) -> int:
    return ~sum(counted) & LARGEST_BYTE


def packets_in(passed: BytesThatPassed, *, come_from_a_motor: bool) -> list[Packet]:
    """한 방향으로 지나간 패킷들. 검사합이 틀린 것도 넣는다. 패킷이 아닌 바이트는 건너뛴다."""
    packets = []
    waiting = b""
    ends = numpy.cumsum(passed.lengths)
    for number in numpy.flatnonzero(passed.come_from_a_motor == come_from_a_motor):
        start = ends[number] - passed.lengths[number]
        waiting += passed.contents[start : ends[number]].tobytes()
        whole_ones, waiting = packets_cut_from(waiting)
        for contents in whole_ones:
            packets.append(Packet(int(passed.times_ns[number]), contents))
    return packets


def packets_cut_from(stream: bytes) -> tuple[list[bytes], bytes]:
    """이어진 바이트에서 다 온 패킷들과, 아직 다 오지 않은 나머지."""
    packets = []
    while True:
        start = stream.find(HEADER)
        if start < 0 or len(stream) < start + BYTES_BEFORE_THE_COUNTED_ONES:
            return packets, stream[max(start, 0) :]
        end = start + BYTES_BEFORE_THE_COUNTED_ONES + stream[start + PLACE_OF_THE_LENGTH]
        if len(stream) < end:
            return packets, stream[start:]
        packets.append(stream[start:end])
        stream = stream[end:]


def cycles_in(passed: BytesThatPassed) -> list[CycleOfTheBus]:
    """여섯 대에게 한꺼번에 묻는 것이 한 주기의 처음이다. 켤 때 한 대씩 묻는 것은 들지 않는다.

    드라이버가 그다음 것을 보낸 뒤에 온 답은 넣지 않는다. 드라이버도 그 답을 쓰지 않는다.
    """
    from_the_driver = packets_in(passed, come_from_a_motor=False)
    answers = packets_in(passed, come_from_a_motor=True)
    times_of_the_answers = [answer.time_ns for answer in answers]
    cycles: list[CycleOfTheBus] = []
    for place, packet in enumerate(from_the_driver):
        if packet.id_of_the_motor() != EVERY_MOTOR:
            continue
        if packet.instruction() == READ_TOGETHER:
            cycle = CycleOfTheBus(packet)
            first = bisect_right(times_of_the_answers, packet.time_ns)
            last = len(answers)
            if place + 1 < len(from_the_driver):
                last = bisect_right(times_of_the_answers, from_the_driver[place + 1].time_ns)
            for answer in answers[first:last]:
                cycle.answers[answer.id_of_the_motor()] = answer
            cycles.append(cycle)
        elif packet.instruction() == WRITE_TOGETHER and len(cycles) > 0:
            cycles[-1].goals = packet
    return cycles


def write_the_bytes(path: Path, passed: BytesThatPassed) -> None:
    numpy.savez_compressed(path, **{item.name: getattr(passed, item.name) for item in fields(passed)})


def load_the_bytes(path: Path) -> BytesThatPassed:
    with numpy.load(path) as contents:
        return BytesThatPassed(**{item.name: contents[item.name] for item in fields(BytesThatPassed)})
