"""가짜 모터 버스를 Python에서 쓰는 부분의 테스트. 포트의 반대쪽에서는 실제 모터에 묻는 바이트를 그대로 보낸다."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from itertools import count
from pathlib import Path

import numpy
import pytest
from stand_in_motors import StandInMotorError, StandInMotors
from the_motor_bus_was_built import REASON_TO_SKIP, may_skip_the_motor_bus

pytestmark = pytest.mark.skipif(may_skip_the_motor_bus(), reason=REASON_TO_SKIP)

IDS = (1, 2, 3, 4, 5, 6)
PLACES = (1983, 592, 3041, 2755, 2012, 2052)
# 2026-12-12에 실제 팔로워가 주고받은 바이트: 여섯 대의 자리를 한 번에 묻고, 1번부터 차례로 답한다.
QUESTION_ABOUT_THE_PLACES = bytes.fromhex("ff ff fe 0a 82 38 02 01 02 03 04 05 06 26")
ANSWER_OF_THE_REAL_MOTORS = bytes.fromhex(
    "ff ff 01 04 00 bf 07 34 ff ff 02 04 00 50 02 a7 ff ff 03 04 00 e1 0b 0c"
    "ff ff 04 04 00 c3 0a 2a ff ff 05 04 00 dc 07 13 ff ff 06 04 00 04 08 e9"
)
# 여섯 대에 목표(주소 42)를 한 번에 쓴다: 1번에 2000(07d0), 나머지에 2048(0800).
GOALS_FOR_EVERY_MOTOR = bytes.fromhex("ff ff fe 16 83 2a 02 01 d0 07 02 00 08 03 00 08 04 00 08 05 00 08 06 00 08 28")
# 3번에 힘을 주라고 쓴다(주소 40에 1).
FORCE_FOR_THE_THIRD = bytes.fromhex("ff ff 03 04 03 28 01 cc")
numbers_for_names = count()


@pytest.fixture
def path_of_the_port() -> Iterator[str]:
    yield f"/tmp/so101_test_{os.getpid()}_{next(numbers_for_names)}"


def show_the_places(motors: StandInMotors) -> None:
    nothing = numpy.zeros(len(IDS), dtype=numpy.int64)
    motors.show(numpy.array(PLACES), nothing, nothing)


def answer_to(question: bytes, path: str, number_of_bytes: int) -> bytes:
    descriptor = os.open(path, os.O_RDWR | os.O_NOCTTY)
    try:
        os.write(descriptor, question)
        answer = b""
        while len(answer) < number_of_bytes:
            answer += os.read(descriptor, number_of_bytes)
        return answer
    finally:
        os.close(descriptor)


def test_the_answer_is_the_one_of_the_real_motors(path_of_the_port: str) -> None:
    with StandInMotors(path_of_the_port, IDS) as motors:
        show_the_places(motors)
        answer = answer_to(QUESTION_ABOUT_THE_PLACES, path_of_the_port, len(ANSWER_OF_THE_REAL_MOTORS))
    assert answer == ANSWER_OF_THE_REAL_MOTORS


def test_the_goals_that_were_sent_are_seen_as_orders(path_of_the_port: str) -> None:
    with StandInMotors(path_of_the_port, IDS) as motors:
        show_the_places(motors)
        assert not motors.orders().holds_its_place.any()
        # 여럿에게 쓰는 요청에는 답이 없다. 뒤에 3번에게 쓴 것의 답(6바이트)이 오면 앞의 것도 닿은 것이다.
        answer_to(GOALS_FOR_EVERY_MOTOR + FORCE_FOR_THE_THIRD, path_of_the_port, 6)
        orders = motors.orders()
    assert orders.goals_in_ticks.tolist() == [2000, 2048, 2048, 2048, 2048, 2048]
    assert orders.holds_its_place.tolist() == [False, False, True, False, False, False]


def test_the_port_is_gone_when_it_is_closed(path_of_the_port: str) -> None:
    with StandInMotors(path_of_the_port, IDS):
        assert Path(path_of_the_port).exists()
    assert not Path(path_of_the_port).exists()


def test_an_unplugged_port_comes_back(path_of_the_port: str) -> None:
    with StandInMotors(path_of_the_port, IDS) as motors:
        motors.unplug()
        assert not Path(path_of_the_port).exists()
        motors.plug_in()
        assert Path(path_of_the_port).exists()


def test_a_silent_motor_leaves_a_hole_in_the_answers(path_of_the_port: str) -> None:
    length_of_one_answer = len(ANSWER_OF_THE_REAL_MOTORS) // len(IDS)
    with StandInMotors(path_of_the_port, IDS) as motors:
        show_the_places(motors)
        motors.silence(2)
        answer = answer_to(QUESTION_ABOUT_THE_PLACES, path_of_the_port, 5 * length_of_one_answer)
        motors.let_it_answer_again(2)
        time.sleep(0.05)
        whole_answer = answer_to(QUESTION_ABOUT_THE_PLACES, path_of_the_port, len(ANSWER_OF_THE_REAL_MOTORS))
    assert answer[:length_of_one_answer] == ANSWER_OF_THE_REAL_MOTORS[:length_of_one_answer]
    assert answer[length_of_one_answer:] == ANSWER_OF_THE_REAL_MOTORS[2 * length_of_one_answer :]
    assert whole_answer == ANSWER_OF_THE_REAL_MOTORS


def test_the_reason_of_a_failure_is_told() -> None:
    with pytest.raises(StandInMotorError, match="/there/is/no/such/folder"):
        StandInMotors("/there/is/no/such/folder/port", IDS)


def test_a_motor_that_is_not_there_cannot_be_silenced(path_of_the_port: str) -> None:
    with StandInMotors(path_of_the_port, IDS) as motors, pytest.raises(StandInMotorError):
        motors.silence(9)
