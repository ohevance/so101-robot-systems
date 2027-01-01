from pathlib import Path

import numpy
import pytest
from bytes_of_the_motors import (
    EVERY_MOTOR,
    HEADER,
    READ_TOGETHER,
    WRITE_TOGETHER,
    BytesKeptInOrder,
    BytesThatPassed,
    checksum_of,
    cycles_in,
    load_the_bytes,
    packets_in,
    write_the_bytes,
)
from write_down_the_bytes_of_the_motors import AnswersToSpoil

IDS = (1, 2, 3)
FIRST_ADDRESS_OF_THE_STATE = 56
ADDRESS_OF_THE_GOAL = 42


def packet(id_of_the_motor: int, instruction_or_alarms: int, values: bytes = b"") -> bytes:
    counted = bytes([id_of_the_motor, len(values) + 2, instruction_or_alarms]) + values
    return HEADER + counted + bytes([checksum_of(counted)])


def question() -> bytes:
    return packet(EVERY_MOTOR, READ_TOGETHER, bytes([FIRST_ADDRESS_OF_THE_STATE, 2, *IDS]))


def goals() -> bytes:
    return packet(EVERY_MOTOR, WRITE_TOGETHER, bytes([ADDRESS_OF_THE_GOAL, 2, 1, 0, 8, 2, 0, 8, 3, 0, 8]))


def answer_of(motor: int) -> bytes:
    return packet(motor, 0, bytes([10 * motor, 8]))


def passed_in_order(chunks: list[tuple[int, bytes, bool]]) -> BytesThatPassed:
    kept = BytesKeptInOrder()
    for time_ns, chunk, comes_from_a_motor in chunks:
        kept.keep(time_ns, chunk, comes_from_a_motor=comes_from_a_motor)
    return kept.bytes_that_passed()


def test_an_example_from_the_real_motors_has_the_right_checksum() -> None:
    # results/2026-12-12/01_state_and_bus_reads.txt에 적힌, 실제 모터 1번의 답이다.
    from_a_real_motor = bytes.fromhex("ffff010400bf0734")
    packets = packets_in(passed_in_order([(5, from_a_real_motor, True)]), come_from_a_motor=True)
    assert len(packets) == 1
    assert packets[0].id_of_the_motor() == 1
    assert packets[0].has_the_right_checksum()
    assert packets[0].values() == bytes([0xBF, 0x07])


def test_a_packet_that_came_in_two_chunks_is_one_packet_with_the_time_of_the_second() -> None:
    whole = answer_of(2)
    passed = passed_in_order([(10, whole[:3], True), (20, whole[3:], True)])
    packets = packets_in(passed, come_from_a_motor=True)
    assert [packet.contents for packet in packets] == [whole]
    assert packets[0].time_ns == 20


def test_bytes_that_belong_to_no_packet_are_skipped() -> None:
    passed = passed_in_order([(10, b"\x01\x02" + answer_of(1) + b"\x07" + answer_of(2), True)])
    packets = packets_in(passed, come_from_a_motor=True)
    assert [packet.id_of_the_motor() for packet in packets] == [1, 2]


def test_a_cycle_has_the_question_the_answers_and_the_goals() -> None:
    passed = passed_in_order(
        [
            (10, question(), False),
            (20, answer_of(1) + answer_of(2), True),
            (30, answer_of(3), True),
            (40, goals(), False),
            (110, question(), False),
            (120, answer_of(1), True),
            (140, goals(), False),
            (150, answer_of(2), True),
        ]
    )
    first, second = cycles_in(passed)
    assert first.motors_without_a_right_answer(IDS) == []
    assert first.goals is not None
    # 목표를 보낸 뒤에 온 답은 늦은 것이다.
    assert second.motors_without_a_right_answer(IDS) == [2, 3]


def test_a_broken_answer_is_not_a_right_answer() -> None:
    broken = bytearray(answer_of(2))
    broken[5] ^= 1
    passed = passed_in_order([(10, question(), False), (20, answer_of(1) + bytes(broken) + answer_of(3), True)])
    (cycle,) = cycles_in(passed)
    assert sorted(cycle.answers) == [1, 2, 3]
    assert cycle.motors_without_a_right_answer(IDS) == [2]
    assert cycle.goals is None


def test_the_written_bytes_are_read_back(tmp_path: Path) -> None:
    passed = passed_in_order([(10, question(), False), (20, answer_of(1), True)])
    write_the_bytes(tmp_path / "bytes.npz", passed)
    again = load_the_bytes(tmp_path / "bytes.npz")
    assert numpy.array_equal(again.contents, passed.contents)
    assert again.times_ns.tolist() == [10, 20]


@pytest.mark.parametrize("one_in", [2, 3])
def test_one_answer_in_so_many_is_spoiled(one_in: int) -> None:
    answers = AnswersToSpoil(motor=2, one_in=one_in)
    chunk = answer_of(1) + answer_of(2)
    spoiled = [answers.passed_on(chunk) != chunk for _ in range(6)]
    assert spoiled == [number % one_in == 0 for number in range(1, 7)]


def test_only_the_answers_of_that_motor_are_spoiled() -> None:
    answers = AnswersToSpoil(motor=2, one_in=1)
    assert answers.passed_on(answer_of(1)) == answer_of(1)
    passed = passed_in_order([(10, answers.passed_on(answer_of(1) + answer_of(2)), True)])
    assert [packet.has_the_right_checksum() for packet in packets_in(passed, come_from_a_motor=True)] == [True, False]


def test_nothing_is_spoiled_unless_asked() -> None:
    answers = AnswersToSpoil(motor=0, one_in=0)
    assert answers.passed_on(answer_of(2)) == answer_of(2)
