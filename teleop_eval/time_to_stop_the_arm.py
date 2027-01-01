"""목표가 끊긴 뒤 팔이 멈추기까지 걸린 시간을 팔의 보고에서 셈한다. 메시지에서 필요한 것만 받아 ROS를 모른다."""

from collections.abc import Sequence
from dataclasses import dataclass

from trials_on_the_running_arm import mark_of, summary_of

NANOSECONDS_IN_A_MILLISECOND = 1_000_000
# 제어기는 100ms를 넘게 새 목표가 없으면 멈춘다. 앞뒤로 한 주기(10ms)씩과, 늦은 주기 몇 개를 더한 값이다.
LONGEST_TIME_TO_STOP_MS = 150.0


@dataclass(frozen=True)
class MomentOfTheArm:
    """보고 하나에서 옮긴 것: 시각(ns), 그때까지 따른 목표의 수, 목표가 끊겨 제자리를 지키는 중인가."""

    time_ns: int
    targets_followed: int
    is_holding: bool


def line_about_the_stops(times_ms: Sequence[float]) -> str:
    """여러 번 멈춰 본 것을 한 줄로. 한 번이라도 기준보다 오래 걸리면 지키지 못한 것이다."""
    summary = summary_of(times_ms)
    mark = mark_of(is_kept=summary.longest <= LONGEST_TIME_TO_STOP_MS)
    return (
        f"목표가 끊긴 뒤 멈추기까지: 가운데 {summary.median:.1f}ms, 최대 {summary.longest:.1f}ms"
        f" ({summary.number}번) {mark}\n"
    )


def longest_time_it_took_to_stop_ms(moments: Sequence[MomentOfTheArm]) -> float:
    """마지막 목표를 아직 받지 않은 보고부터, 제자리를 지키기 시작한 보고까지.

    마지막 목표는 그 보고와 다음 보고 사이에 받은 것이라, 실제로는 이보다 한 주기(10ms)까지 짧다.
    """
    before_the_last_target = moments[0]
    for before, after in zip(moments, moments[1:], strict=False):
        if after.targets_followed > before.targets_followed:
            before_the_last_target = before
        has_begun_to_hold = after.is_holding and not before.is_holding
        if has_begun_to_hold and after.targets_followed == moments[-1].targets_followed:
            return (after.time_ns - before_the_last_target.time_ns) / NANOSECONDS_IN_A_MILLISECOND
    raise ValueError("제자리를 지키기 시작한 때가 보고에 없습니다")
