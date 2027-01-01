"""메시지를 옮기는 부분의 테스트. 메시지의 형 대신 필드의 이름만 같은 것을 쓴다."""

from types import SimpleNamespace

import numpy
from what_the_messages_say import nanoseconds_of, picture_from, place_to_stand_in


def test_a_time_in_two_parts_becomes_one_number() -> None:
    assert nanoseconds_of(SimpleNamespace(sec=2, nanosec=5)) == 2_000_000_005


def test_a_picture_is_read_row_by_row() -> None:
    message = SimpleNamespace(height=2, width=1, data=bytes([1, 2, 3, 4, 5, 6]))
    assert picture_from(message).tolist() == [[[1, 2, 3]], [[4, 5, 6]]]


def test_the_arm_stands_where_it_is_and_the_gripper_keeps_its_grip() -> None:
    """집게는 -0.17까지 다물라는 목표를 받고 블록에 걸려 0.3에 있다. 잰 자리를 목표로 주면 무는 힘이 없어진다."""
    positions = numpy.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.3])
    report = SimpleNamespace(positions=positions, targets=numpy.array([0.15, 0.25, 0.35, 0.45, 0.55, -0.17]))
    assert place_to_stand_in(report).tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, -0.17]
    assert positions[5] == 0.3
