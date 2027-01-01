"""기록에서 판단을 되살리는 부분의 테스트. 메시지 대신 필드의 이름만 같은 것을 쓴다."""

from types import SimpleNamespace

import numpy
import pytest
from decisions_of_a_recording import (
    DECISIONS,
    MOST_DECISIONS_THAT_WAIT,
    POLICY,
    REPORTS,
    TARGETS,
    TOP_PICTURES,
    WRIST_PICTURES,
    DecisionsOfARecording,
    LastMessages,
    RecordedDecision,
    targets_when_decided_again,
)
from motion_of_the_arm_ahead import ArmAtAMoment
from policy_that_looks_ahead import PicturesOfAMoment, SentTargets

SESSION = 7
DELAY_NS = 20_000_000
NANOSECONDS_IN_A_SECOND = 1_000_000_000
TIME_BETWEEN_PICTURES_NS = 33_333_333


def stamp(time_ns: int) -> SimpleNamespace:
    seconds, nanoseconds = divmod(time_ns, NANOSECONDS_IN_A_SECOND)
    return SimpleNamespace(sec=seconds, nanosec=nanoseconds)


def time_of(number: int) -> int:
    """number번째 판단이 본 그림의 시각."""
    return NANOSECONDS_IN_A_SECOND + number * TIME_BETWEEN_PICTURES_NS


def picture(number: int) -> SimpleNamespace:
    """모든 화소가 그 번호인 2x2 그림."""
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp(time_of(number))), height=2, width=2, data=bytes([number] * 12)
    )


def report(number: int, received: int) -> SimpleNamespace:
    """number번째 그림과 같은 때의 보고. received번 목표까지 받았다."""
    zeros = numpy.zeros(6)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp(time_of(number))),
        session=SESSION,
        sequence=received,
        positions=zeros,
        velocities=zeros,
        targets=zeros,
        destination=zeros,
    )


def targets(number: int) -> SimpleNamespace:
    return SimpleNamespace(
        session=SESSION,
        sequence=number,
        time_of_the_observation=stamp(time_of(number)),
        positions=numpy.full(6, float(number)),
    )


def decision(number: int) -> SimpleNamespace:
    return SimpleNamespace(
        session=SESSION,
        sequence=number,
        only_told_the_arm_to_stay=False,
        stamp_of_the_top_picture=stamp(time_of(number)),
        stamp_of_the_wrist_picture=stamp(time_of(number)),
        stamp_of_the_report=stamp(time_of(number)),
        expected_delay_ns=DELAY_NS,
    )


def messages_of(number: int) -> list[tuple[str, SimpleNamespace]]:
    return [
        (TOP_PICTURES, picture(number)),
        (WRIST_PICTURES, picture(number)),
        (REPORTS, report(number, received=max(0, number - 2))),
        (TARGETS, targets(number)),
        (DECISIONS, decision(number)),
    ]


def decisions_in(messages: list[tuple[str, SimpleNamespace]]) -> tuple[list[RecordedDecision], int]:
    recording = DecisionsOfARecording()
    found = []
    for topic, message in messages:
        found.extend(recording.look_at(topic, message))
    found.extend(recording.finish())
    return found, recording.number_that_cannot_be_redone


def test_a_decision_comes_back_with_everything_it_saw() -> None:
    found, missing = decisions_in([*messages_of(1), *messages_of(2), *messages_of(3)])
    assert missing == 0
    assert [each.number for each in found] == [1, 2, 3]
    third = found[2]
    assert third.pictures.time_ns == time_of(3)
    assert third.pictures.top.shape == (2, 2, 3)
    assert numpy.all(third.pictures.top == 3)
    assert third.delay_ns == DELAY_NS
    assert third.targets == pytest.approx(numpy.full(6, 3.0))
    # 팔은 1번까지 받았다. 가고 있던 것은 2번 하나이고, 2번 그림의 시각에 예상한 지연을 더한 때에 닿는다.
    assert third.arm.number_of_the_last_targets == 1
    assert [(sent.number, sent.time_of_the_arrival_ns) for sent in third.sent_before] == [(2, time_of(2) + DELAY_NS)]


def test_the_order_in_the_recording_does_not_matter() -> None:
    """기록하는 쪽에는 판단이 그 판단이 본 그림보다 먼저 올 수도 있다."""
    in_order, _ = decisions_in([*messages_of(1), *messages_of(2)])
    backward, missing = decisions_in([*reversed(messages_of(1)), *reversed(messages_of(2))])
    assert missing == 0
    assert [each.number for each in backward] == [each.number for each in in_order]


@pytest.mark.parametrize("lost", [TOP_PICTURES, WRIST_PICTURES, REPORTS, TARGETS])
def test_a_decision_whose_input_was_lost_is_counted_and_not_guessed(lost: str) -> None:
    first = [(topic, message) for topic, message in messages_of(1) if topic != lost]
    found, missing = decisions_in([*first, *messages_of(3)])
    assert missing >= 1
    assert 1 not in [each.number for each in found]


def test_a_decision_needs_the_targets_that_were_on_their_way() -> None:
    """2번 목표가 기록에 없으면, 2번이 아직 가고 있을 때 한 3번 판단은 다시 할 수 없다."""
    without_the_second_targets = [entry for entry in messages_of(2) if entry[0] != TARGETS]
    found, missing = decisions_in([*messages_of(1), *without_the_second_targets, *messages_of(3), *messages_of(5)])
    # 5번의 보고는 3번까지 받았다고 한다. 4번은 기록에 없으므로 5번도 다시 할 수 없다.
    assert [each.number for each in found] == [1]
    assert missing == 3


def test_a_target_that_only_said_stay_is_known_to_the_next_decision() -> None:
    """2번은 위쪽 카메라가 끊겨 서라고만 한 것이다. 다시 할 판단은 아니지만 3번 판단은 그 목표를 알고 있었다."""
    told_to_stay = decision(2)
    told_to_stay.only_told_the_arm_to_stay = True
    second = [(REPORTS, report(2, received=0)), (TARGETS, targets(2)), (DECISIONS, told_to_stay)]
    found, missing = decisions_in([*messages_of(1), *second, *messages_of(3)])
    assert missing == 0
    assert [each.number for each in found] == [1, 3]
    assert [sent.number for sent in found[1].sent_before] == [2]


def test_a_lost_input_does_not_hold_the_rest_back_for_ever() -> None:
    without_a_picture = [entry for entry in messages_of(1) if entry[0] != TOP_PICTURES]
    recording = DecisionsOfARecording()
    found = []
    last_number = MOST_DECISIONS_THAT_WAIT + 1
    for topic, message in without_a_picture:
        found.extend(recording.look_at(topic, message))
    for number in range(2, last_number + 1):
        for topic, message in messages_of(number):
            found.extend(recording.look_at(topic, message))
    assert recording.number_that_cannot_be_redone == 1
    assert [each.number for each in found] == list(range(2, last_number + 1))


def test_the_policy_that_was_in_use_is_remembered() -> None:
    recording = DecisionsOfARecording()
    policy_in_use = SimpleNamespace(name="both_seed_1")
    assert list(recording.look_at(POLICY, policy_in_use)) == []
    assert recording.policy_in_use is policy_in_use


def test_only_the_last_messages_are_kept() -> None:
    messages = LastMessages(2)
    for number in range(3):
        messages.keep(number, f"message {number}")
    assert messages.get(0) is None
    assert messages.get(1) == "message 1"
    assert messages.get(2) == "message 2"


class PolicyThatAnswersFromMemory:
    """가고 있는 목표의 수를 여섯 관절의 답으로 낸다. 되살린 기억이 정책에 닿는지 본다."""

    def __init__(self) -> None:
        self._number_on_their_way = -1

    def start_again(self, sent_so_far: tuple[SentTargets, ...] = ()) -> None:
        self._number_on_their_way = len(sent_so_far)

    def new_targets(self, pictures: PicturesOfAMoment, arm: ArmAtAMoment, delay_ns: int) -> numpy.ndarray:
        return numpy.full(6, float(self._number_on_their_way))


def test_the_largest_difference_is_what_is_told() -> None:
    found, _ = decisions_in([*messages_of(1), *messages_of(2), *messages_of(3)])
    third = found[2]
    # 정책은 가고 있던 목표가 하나라서 1을 내고, 그때의 목표는 3이었다.
    targets_again = targets_when_decided_again(PolicyThatAnswersFromMemory(), third)
    assert numpy.max(numpy.abs(targets_again - third.targets)) == pytest.approx(2.0)
