"""기록에서 정책의 판단을 하나씩 되살리고, 같은 것을 보여 주며 다시 판단하게 해 그때의 목표와 견준다. ROS를 모른다.

  적어 둔 판단 ── 본 것의 시각 ──> 그림 둘, 팔의 보고, 가고 있던 목표 ──> 같은 코드로 다시 판단 ──> 그때의 목표와 견줌

ros2 bag play로 메시지를 다시 흘려보내면 같은 답이 나오지 않는다. 메시지가 도착하는 차례와 때가 그때와 달라, 무엇을 보고
판단하는지가 돌릴 때마다 바뀐다. 그래서 추론 노드가 적어 둔 것(DecisionOfThePolicy)을 보고 그때 본 것을 그대로 찾는다.

판단마다 따로 견준다. 앞의 판단이 달라졌어도 다음 판단에는 그때 실제로 보낸 목표를 준다.
"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy
from motion_of_the_arm_ahead import ArmAtAMoment
from numpy.typing import NDArray
from policy_that_looks_ahead import (
    MOST_TARGETS_ON_THEIR_WAY,
    PicturesOfAMoment,
    PolicyOfTheRunningArm,
    SentTargets,
)
from what_the_messages_say import arm_in, nanoseconds_of, picture_from

TOP_PICTURES = "/cameras/top/image_raw"
WRIST_PICTURES = "/cameras/wrist/image_raw"
REPORTS = "/arm_controller/report"
TARGETS = "/arm_controller/targets"
DECISIONS = "/inference_of_the_policy/decisions"
POLICY = "/inference_of_the_policy/policy"
TOPICS_OF_THE_DECISIONS = (TOP_PICTURES, WRIST_PICTURES, REPORTS, TARGETS, DECISIONS, POLICY)

# 기록의 줄에서 판단보다 늦게 나오는 것이 있어 기다린다. 뒤의 판단이 이만큼(1초) 쌓일 때까지 없으면 기록에 없는 것이다.
MOST_DECISIONS_THAT_WAIT = 30
# 기다리는 동안 갖고 있을 메시지의 수. 저마다 3초 동안의 것이다.
PICTURES_KEPT = 90
REPORTS_KEPT = 300
TARGETS_KEPT = 90


@dataclass(frozen=True)
class RecordedDecision:
    """판단 하나를 다시 하는 데 드는 것 모두와, 그때 낸 목표."""

    session: int
    number: int
    pictures: PicturesOfAMoment
    arm: ArmAtAMoment
    delay_ns: int
    sent_before: tuple[SentTargets, ...]
    targets: NDArray[numpy.float64]


class LastMessages:
    """열쇠를 붙여 둔 메시지들. 정한 수를 넘으면 먼저 온 것부터 버린다."""

    def __init__(self, most_kept: int) -> None:
        self._most_kept = most_kept
        self._messages: dict[object, object] = {}

    def keep(self, key: object, message: object) -> None:
        self._messages[key] = message
        if len(self._messages) > self._most_kept:
            oldest = next(iter(self._messages))
            del self._messages[oldest]

    def get(self, key: object) -> object | None:
        return self._messages.get(key)


class DecisionsOfARecording:
    """기록의 메시지를 차례로 받아, 판단에 든 것이 모두 모일 때마다 하나씩 낸다. 다 받으면 finish를 부른다."""

    def __init__(self) -> None:
        self.number_that_cannot_be_redone = 0
        # 추론 노드가 마지막으로 알린 정책(PolicyInUse).
        self.policy_in_use: object | None = None
        self._tops = LastMessages(PICTURES_KEPT)
        self._wrists = LastMessages(PICTURES_KEPT)
        self._reports = LastMessages(REPORTS_KEPT)
        self._targets = LastMessages(TARGETS_KEPT)
        self._sent = LastMessages(TARGETS_KEPT)
        self._waiting: deque[object] = deque()

    def look_at(self, topic: str, message: object) -> Iterator[RecordedDecision]:
        if topic == POLICY:
            self.policy_in_use = message
        elif topic == DECISIONS:
            self._waiting.append(message)
        elif topic == TARGETS:
            self._targets.keep((message.session, message.sequence), message)
        elif topic in (TOP_PICTURES, WRIST_PICTURES, REPORTS):
            places = {TOP_PICTURES: self._tops, WRIST_PICTURES: self._wrists, REPORTS: self._reports}
            places[topic].keep(nanoseconds_of(message.header.stamp), message)
        yield from self._decisions_that_are_complete(MOST_DECISIONS_THAT_WAIT)

    def finish(self) -> Iterator[RecordedDecision]:
        yield from self._decisions_that_are_complete(0)

    def _decisions_that_are_complete(self, most_that_wait: int) -> Iterator[RecordedDecision]:
        while len(self._waiting) > 0:
            if self._waiting[0].only_told_the_arm_to_stay and self._targets_of(self._waiting[0]) is not None:
                # 정책이 낸 목표가 아니라 다시 할 것이 없다. 다음 판단이 알고 있어야 할 목표로만 남긴다.
                self._remember_what_was_sent_by(self._waiting.popleft())
                continue
            decision = self._complete(self._waiting[0])
            if decision is None and len(self._waiting) <= most_that_wait:
                return
            self._remember_what_was_sent_by(self._waiting.popleft())
            if decision is None:
                self.number_that_cannot_be_redone += 1
            else:
                yield decision

    def _complete(self, decision: object) -> RecordedDecision | None:
        top = self._tops.get(nanoseconds_of(decision.stamp_of_the_top_picture))
        wrist = self._wrists.get(nanoseconds_of(decision.stamp_of_the_wrist_picture))
        report = self._reports.get(nanoseconds_of(decision.stamp_of_the_report))
        targets = self._targets_of(decision)
        if top is None or wrist is None or report is None or targets is None:
            return None
        arm = arm_in(report, decision.session)
        sent_before = self._targets_on_their_way(decision, arm)
        if sent_before is None:
            return None
        return RecordedDecision(
            session=decision.session,
            number=decision.sequence,
            pictures=PicturesOfAMoment(
                nanoseconds_of(targets.time_of_the_observation), picture_from(top), picture_from(wrist)
            ),
            arm=arm,
            delay_ns=decision.expected_delay_ns,
            sent_before=sent_before,
            targets=numpy.asarray(targets.positions, dtype=numpy.float64),
        )

    def _targets_on_their_way(self, decision: object, arm: ArmAtAMoment) -> tuple[SentTargets, ...] | None:
        """이 판단보다 먼저 보냈고 팔이 아직 받지 않은 목표들. 하나라도 기록에 없으면 None이다."""
        first_number = max(arm.number_of_the_last_targets + 1, decision.sequence - MOST_TARGETS_ON_THEIR_WAY)
        sent_before = []
        for number in range(first_number, decision.sequence):
            sent = self._sent.get((decision.session, number))
            if sent is None:
                return None
            sent_before.append(sent)
        return tuple(sent_before)

    def _targets_of(self, decision: object) -> object | None:
        return self._targets.get((decision.session, decision.sequence))

    def _remember_what_was_sent_by(self, decision: object) -> None:
        targets = self._targets_of(decision)
        if targets is None:
            return
        time_of_the_arrival_ns = nanoseconds_of(targets.time_of_the_observation) + decision.expected_delay_ns
        positions = numpy.asarray(targets.positions, dtype=numpy.float64)
        self._sent.keep(
            (decision.session, decision.sequence), SentTargets(decision.sequence, time_of_the_arrival_ns, positions)
        )


def targets_when_decided_again(policy: PolicyOfTheRunningArm, decision: RecordedDecision) -> NDArray[numpy.float64]:
    """그때 본 것을 그대로 보여 주었을 때 정책이 내는 목표(rad)."""
    policy.start_again(decision.sent_before)
    return numpy.asarray(policy.new_targets(decision.pictures, decision.arm, decision.delay_ns))
