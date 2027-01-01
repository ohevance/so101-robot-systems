"""기록을 살피는 부분의 테스트. 규칙마다 바로 안쪽과 바로 바깥쪽을 하나씩 본다."""

from types import SimpleNamespace

import numpy
import pytest
from check_of_a_recording import (
    FOLLOWING,
    HOLDING,
    Finding,
    LimitsOfTheControl,
    RulesTheControlKept,
    WholenessOfARecording,
    distance_to_the_nearest,
    text_of,
)
from decisions_of_a_recording import REPORTS, TARGETS, TOP_PICTURES, WRIST_PICTURES

MILLISECOND = 1_000_000
START_NS = 5_000 * MILLISECOND
LIMITS = LimitsOfTheControl(
    largest_steps_of_a_cycle=numpy.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.05]),
    longest_age_of_the_observation_ns=100 * MILLISECOND,
    longest_silence_ns=100 * MILLISECOND,
)


def stamp(time_ns: float) -> SimpleNamespace:
    seconds, nanoseconds = divmod(round(time_ns), 1_000_000_000)
    return SimpleNamespace(sec=seconds, nanosec=nanoseconds)


def with_a_stamp(milliseconds: float) -> SimpleNamespace:
    return SimpleNamespace(header=SimpleNamespace(stamp=stamp(START_NS + milliseconds * MILLISECOND)))


def targets(sequence: int, shoulder: float = 0.0, *, should_stay: bool = False) -> SimpleNamespace:
    positions = numpy.array([shoulder, 0, 0, 0, 0, 0])
    return SimpleNamespace(session=1, sequence=sequence, positions=positions, stay_where_you_are=should_stay)


def report(
    cycle: int,
    *,
    sequence: int = 1,
    shoulder: float = 0.0,
    measured: float = 0.0,
    state: int = FOLLOWING,
    seen_ms: float = 0.0,
) -> SimpleNamespace:
    """cycle번째 주기의 보고. 주기는 10ms다. shoulder는 어깨에 보낸 목표이자 향해 가는 곳이고, measured는 잰 자리다."""
    time = stamp(START_NS + cycle * 10 * MILLISECOND)
    angles = numpy.array([shoulder, 0, 0, 0, 0, 0])
    return SimpleNamespace(
        header=SimpleNamespace(stamp=time),
        cycle=cycle,
        state=state,
        session=1,
        sequence=sequence,
        positions=numpy.array([measured, 0, 0, 0, 0, 0]),
        targets=angles,
        destination=angles,
        time_the_targets_were_sent=time,
        time_of_the_observation=stamp(START_NS + seen_ms * MILLISECOND),
    )


def wholeness_of(messages: list[tuple[str, SimpleNamespace]]) -> dict[str, Finding]:
    wholeness = WholenessOfARecording()
    for topic, message in messages:
        wholeness.look_at(topic, message)
    return {finding.what: finding for finding in wholeness.findings()}


def rules_kept_in(messages: list[tuple[str, SimpleNamespace]]) -> dict[str, Finding]:
    rules = RulesTheControlKept(LIMITS)
    for topic, message in messages:
        rules.look_at(topic, message)
    return {finding.what: finding for finding in rules.findings()}


def test_pictures_that_are_late_are_not_lost() -> None:
    """간격이 45ms면 늦은 것이고, 67ms면 그사이의 한 장이 빠진 것이다."""
    times_ms = [0.0, 33.3, 78.3, 145.0]
    found = wholeness_of([(TOP_PICTURES, with_a_stamp(time_ms)) for time_ms in times_ms])
    assert found["위쪽 카메라의 빠진 장면"].number_seen == 3
    assert found["위쪽 카메라의 빠진 장면"].number_wrong == 1


@pytest.mark.parametrize(("difference_ms", "number_wrong"), [(20.0, 0), (20.1, 1)])
def test_a_picture_has_a_partner_within_half_a_picture(difference_ms: float, number_wrong: int) -> None:
    found = wholeness_of([(TOP_PICTURES, with_a_stamp(0.0)), (WRIST_PICTURES, with_a_stamp(difference_ms))])
    assert found["짝이 없는 장면"].number_wrong == number_wrong


def test_missed_reports_and_targets_are_counted_by_their_numbers() -> None:
    messages = [(REPORTS, report(cycle)) for cycle in (1, 2, 5)]
    messages += [(TARGETS, targets(sequence)) for sequence in (10, 11, 13)]
    found = wholeness_of(messages)
    assert found["빠진 보고"].number_wrong == 2
    assert found["빠진 목표"].number_wrong == 1


def test_a_controller_that_was_started_again_counts_from_one() -> None:
    late = report(100)
    after_the_start = report(1)
    after_the_start.header.stamp = stamp(START_NS + 2_000 * MILLISECOND)
    assert wholeness_of([(REPORTS, late), (REPORTS, after_the_start)])["빠진 보고"].number_wrong == 0


def test_a_time_that_goes_back_is_found() -> None:
    found = wholeness_of([(TOP_PICTURES, with_a_stamp(10.0)), (TOP_PICTURES, with_a_stamp(9.0))])
    assert not found["거꾸로 간 시각"].is_kept()


@pytest.mark.parametrize(("followed", "is_kept"), [(0.01, True), (0.0101, False)])
def test_what_was_followed_is_what_was_sent(followed: float, *, is_kept: bool) -> None:
    messages = [(REPORTS, report(1)), (REPORTS, report(2, sequence=2, shoulder=followed)), (TARGETS, targets(2, 0.01))]
    finding = rules_kept_in(messages)["따른 목표가 보낸 목표와 같다"]
    assert finding.number_seen == 1
    assert finding.is_kept() == is_kept


@pytest.mark.parametrize(("shoulder", "is_kept"), [(0.02, True), (0.0201, False)])
def test_a_step_is_not_longer_than_the_limit(shoulder: float, *, is_kept: bool) -> None:
    messages = [(REPORTS, report(1)), (REPORTS, report(2, shoulder=shoulder))]
    assert rules_kept_in(messages)["한 주기에 정한 폭까지만 옮긴다"].is_kept() == is_kept


@pytest.mark.parametrize(("measured", "is_kept"), [(-0.07, True), (-0.0699, False)])
def test_an_arm_that_stops_may_step_to_where_it_is(measured: float, *, is_kept: bool) -> None:
    """팔은 보내던 목표보다 0.07rad 뒤에 있었다. 서면서 목표가 그 자리로 한 번에 돌아온다."""
    messages = [(REPORTS, report(1)), (REPORTS, report(2, shoulder=-0.07, measured=measured, state=HOLDING))]
    assert rules_kept_in(messages)["한 주기에 정한 폭까지만 옮긴다"].is_kept() == is_kept


def test_an_order_to_stay_is_followed_by_standing() -> None:
    standing = report(2, sequence=2, shoulder=0.01)
    still_going = report(2, sequence=2, shoulder=0.01)
    still_going.destination = still_going.targets + 0.5
    order = targets(2, 0.3, should_stay=True)
    name = "따른 목표가 보낸 목표와 같다"
    assert rules_kept_in([(REPORTS, report(1)), (TARGETS, order), (REPORTS, standing)])[name].is_kept()
    assert not rules_kept_in([(REPORTS, report(1)), (TARGETS, order), (REPORTS, still_going)])[name].is_kept()


def test_steps_are_compared_only_between_neighbors() -> None:
    """사이의 보고가 빠졌으면 두 주기의 폭이 합쳐져 있다. 어긴 것으로 세지 않는다."""
    messages = [(REPORTS, report(1)), (REPORTS, report(3, shoulder=0.04))]
    assert rules_kept_in(messages)["한 주기에 정한 폭까지만 옮긴다"].number_seen == 0


@pytest.mark.parametrize(("seen_ms", "is_kept"), [(99.0, True), (98.9, False)])
def test_targets_from_an_old_picture_are_found(seen_ms: float, *, is_kept: bool) -> None:
    """200ms에 받아들인 목표다. 100ms와 판단하는 시간 1ms까지는 지킨 것이다."""
    messages = [(REPORTS, report(19)), (REPORTS, report(20, sequence=2, seen_ms=seen_ms))]
    assert rules_kept_in(messages)["오래된 장면을 본 목표는 따르지 않는다"].is_kept() == is_kept


@pytest.mark.parametrize(("last_cycle", "is_kept"), [(12, True), (13, False)])
def test_following_without_new_targets_has_an_end(last_cycle: int, *, is_kept: bool) -> None:
    """2번 주기에 새 목표를 받았다. 12번 주기까지가 0.1초다."""
    messages = [(REPORTS, report(1)), (REPORTS, report(2, sequence=2)), (REPORTS, report(last_cycle, sequence=2))]
    assert rules_kept_in(messages)["목표가 끊기면 멈춘다"].is_kept() == is_kept


def test_an_arm_that_holds_does_not_move_at_all() -> None:
    still = [(REPORTS, report(1, state=HOLDING)), (REPORTS, report(2, state=HOLDING))]
    moving = [(REPORTS, report(1, state=HOLDING)), (REPORTS, report(2, state=HOLDING, shoulder=1e-6))]
    assert rules_kept_in(still)["멈춘 뒤에는 가만히 있다"].is_kept()
    assert not rules_kept_in(moving)["멈춘 뒤에는 가만히 있다"].is_kept()


def test_the_nearest_time_is_looked_for_on_both_sides() -> None:
    times_ns = numpy.array([10, 20, 40])
    assert distance_to_the_nearest(times_ns, 0) == 10
    assert distance_to_the_nearest(times_ns, 28) == 8
    assert distance_to_the_nearest(times_ns, 45) == 5
    assert distance_to_the_nearest(numpy.array([], dtype=numpy.int64), 45) == numpy.inf


def test_the_text_tells_the_first_that_was_wrong() -> None:
    finding = Finding("빠진 보고", largest_share_allowed=0.01, number_seen=200, number_wrong=3, first_wrong="5번 다음")
    text = text_of([finding, Finding("거꾸로 간 시각", number_seen=9)])
    assert "빠진 보고: 200개 가운데 어긋난 것 3개(기준 1%까지) [못 지킴] 처음 것: 5번 다음" in text
    assert "거꾸로 간 시각: 9개 가운데 어긋난 것 0개 [지킴]" in text
