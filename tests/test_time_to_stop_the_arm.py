"""멈추기까지 걸린 시간을 셈하는 부분의 테스트. 제어 주기는 10ms다."""

import pytest
from time_to_stop_the_arm import MomentOfTheArm, line_about_the_stops, longest_time_it_took_to_stop_ms


def moment_at(time_ms: int, targets_followed: int, *, is_holding: bool) -> MomentOfTheArm:
    return MomentOfTheArm(time_ms * 1_000_000, targets_followed, is_holding)


def moments(targets_followed_in_every_cycle: list[int], first_cycle_of_the_hold: int) -> list[MomentOfTheArm]:
    found = []
    for cycle, targets_followed in enumerate(targets_followed_in_every_cycle):
        found.append(moment_at(cycle * 10, targets_followed, is_holding=cycle >= first_cycle_of_the_hold))
    return found


def test_the_time_starts_before_the_last_target() -> None:
    """목표 3이 5번째 주기에 왔고 16번째 주기에 멈췄다. 4번째 주기부터 재면 120ms다."""
    targets = [1, 1, 2, 2, 2] + [3] * 13
    assert longest_time_it_took_to_stop_ms(moments(targets, 16)) == pytest.approx(120.0)


def test_a_missing_report_makes_the_time_longer_and_never_shorter() -> None:
    targets = [1, 1, 2, 2, 2] + [3] * 13
    every_moment = moments(targets, 16)
    without_the_one_before = every_moment[:4] + every_moment[5:]
    assert longest_time_it_took_to_stop_ms(without_the_one_before) == pytest.approx(130.0)


def test_an_earlier_hold_is_not_the_stop_that_is_asked_for() -> None:
    """앞의 시도에서 지키고 있던 것은 넘어가고, 마지막 목표 뒤의 멈춤만 본다."""
    before = [moment_at(0, 1, is_holding=False), moment_at(10, 1, is_holding=True)]
    after = [
        moment_at(20, 2, is_holding=False),
        moment_at(30, 2, is_holding=False),
        moment_at(120, 2, is_holding=True),
    ]
    assert longest_time_it_took_to_stop_ms(before + after) == pytest.approx(110.0)


def test_one_slow_stop_among_many_breaks_the_criterion() -> None:
    assert line_about_the_stops([110.0, 120.0, 150.0]).endswith("최대 150.0ms (3번) [지킴]\n")
    assert line_about_the_stops([110.0, 120.0, 150.1]).endswith("최대 150.1ms (3번) [못 지킴]\n")


def test_an_arm_that_never_stopped_is_told() -> None:
    with pytest.raises(ValueError, match="지키기 시작한 때"):
        longest_time_it_took_to_stop_ms(moments([1, 2, 3], 99))
