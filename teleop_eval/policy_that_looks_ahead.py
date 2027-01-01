"""지연을 셈에 넣은 정책: 그림은 찍힌 때의 것을 보고, 팔은 목표가 닿을 때의 것을 본다.

정책은 본 그 순간에 목표가 모터에 닿는 세계에서 배웠다. 실제 시간으로 도는 팔에서는 20ms쯤 뒤에 닿는다. 그사이 팔은 벌써
움직여 있는데 정책은 옛 팔을 보고 판단하므로, 손이 블록에 너무 빨리 다가가 밀어 버린다.

  방금 잰 팔 ── 이미 보낸 목표를 따라가면 ──> 새 목표가 닿을 때의 팔(셈한 것) ─┐
  찍힌 그림 ───────────────────────────────────────────────────────────────────┴─> 정책 ─> 새 목표

다시 배우지 않고 고치는 방법이다. 그림은 옛것 그대로라, 블록이 스스로 움직이거나 지연이 길면 다 메우지 못한다.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy
from camera_policy_of_the_arm import WhatTheArmSees
from motion_of_the_arm_ahead import ArmAtAMoment, MotionOfTheArmAhead, TargetsOnTheirWay
from numpy.typing import NDArray

# 찍힌 지 0.1초가 넘은 장면의 목표는 제어기가 받지 않는다. 그 안에 보내는 목표는 네 개쯤이다.
MOST_TARGETS_ON_THEIR_WAY = 16


@dataclass(frozen=True)
class PicturesOfAMoment:
    """같은 순간에 찍힌 두 그림과 그 시각."""

    time_ns: int
    top: NDArray[numpy.uint8]
    wrist: NDArray[numpy.uint8]


@dataclass(frozen=True)
class SentTargets:
    """이 정책이 보낸 목표. 번호는 팔을 넘겨받은 뒤로 1부터 센다."""

    number: int
    time_of_the_arrival_ns: int
    targets: NDArray[numpy.float64]


class PolicyWithoutATime(Protocol):
    """본 것만으로 새 목표를 내는 정책. CameraPolicyOfTheArm이 이 꼴이다."""

    def new_targets(self, seen: WhatTheArmSees) -> NDArray[numpy.float64]: ...


class PolicyOfTheRunningArm(Protocol):
    """실제 시간으로 도는 팔에서 쓰는 정책의 꼴. 팔을 새로 넘겨받으면 start_again을 부른다.

    기록을 도중부터 다시 돌릴 때는 그때까지 보낸 목표들을 함께 준다.
    """

    def start_again(self, sent_so_far: Sequence[SentTargets] = ()) -> None: ...

    def new_targets(self, pictures: PicturesOfAMoment, arm: ArmAtAMoment, delay_ns: int) -> NDArray[numpy.float64]: ...


class PolicyThatSeesTheMoment:
    """지연을 모르는 정책. 그림이 찍힌 순간의 팔을 그대로 본다. 견주는 데 쓴다."""

    def __init__(self, policy: PolicyWithoutATime) -> None:
        self._policy = policy

    def start_again(self, sent_so_far: Sequence[SentTargets] = ()) -> None:
        """기억하는 것이 없다."""

    def new_targets(self, pictures: PicturesOfAMoment, arm: ArmAtAMoment, delay_ns: int) -> NDArray[numpy.float64]:
        return self._policy.new_targets(what_is_seen(pictures, arm))


class PolicyThatLooksAhead:
    """보낸 목표를 기억해, 새 목표가 닿을 때의 팔을 셈해서 보는 정책."""

    def __init__(self, policy: PolicyWithoutATime, arm_ahead: MotionOfTheArmAhead) -> None:
        self._policy = policy
        self._arm_ahead = arm_ahead
        self._sent: deque[SentTargets] = deque(maxlen=MOST_TARGETS_ON_THEIR_WAY)
        self._number_sent = 0

    def start_again(self, sent_so_far: Sequence[SentTargets] = ()) -> None:
        self._sent.clear()
        self._sent.extend(sent_so_far)
        self._number_sent = 0
        if len(sent_so_far) > 0:
            self._number_sent = sent_so_far[-1].number

    def new_targets(self, pictures: PicturesOfAMoment, arm: ArmAtAMoment, delay_ns: int) -> NDArray[numpy.float64]:
        """arm은 가장 새로 잰 팔이고, delay_ns는 그림이 찍힌 때부터 새 목표가 모터로 나갈 때까지의 시간이다."""
        time_of_the_arrival_ns = pictures.time_ns + delay_ns
        arm_then = self._arm_ahead.arm_at(time_of_the_arrival_ns, arm, self._targets_not_received_by(arm))
        new_targets = self._policy.new_targets(what_is_seen(pictures, arm_then))
        self._number_sent += 1
        self._sent.append(SentTargets(self._number_sent, time_of_the_arrival_ns, new_targets))
        return new_targets

    def _targets_not_received_by(self, arm: ArmAtAMoment) -> list[TargetsOnTheirWay]:
        on_their_way = []
        for sent in self._sent:
            if sent.number > arm.number_of_the_last_targets:
                on_their_way.append(TargetsOnTheirWay(sent.time_of_the_arrival_ns, sent.targets))
        return on_their_way


def what_is_seen(pictures: PicturesOfAMoment, arm: ArmAtAMoment) -> WhatTheArmSees:
    """정책이 배울 때의 '지금의 목표'는 제어기가 향해 가는 목표(destination)다."""
    return WhatTheArmSees(
        top_picture=pictures.top,
        wrist_picture=pictures.wrist,
        angles=arm.angles,
        speeds=arm.speeds,
        targets=arm.destination,
    )


class ExpectedDelay:
    """그림이 찍힌 때부터 목표가 모터로 나갈 때까지 걸릴 시간. 지금까지 걸린 시간들의 가운데값이다."""

    def __init__(self, first_guess_ns: int, number_remembered: int) -> None:
        self._first_guess_ns = first_guess_ns
        self._delays_ns: deque[int] = deque(maxlen=number_remembered)

    def remember(self, delay_ns: int) -> None:
        self._delays_ns.append(delay_ns)

    def value_ns(self) -> int:
        if len(self._delays_ns) == 0:
            return self._first_guess_ns
        return int(numpy.median(self._delays_ns))
