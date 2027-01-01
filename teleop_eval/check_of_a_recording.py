"""기록 하나가 온전한지, 그리고 팔이 도는 동안 제어기가 제 규칙을 지켰는지를 기록만으로 본다. ROS를 모른다.

  온전한가(WholenessOfARecording): 빠진 장면, 짝이 없는 장면, 빠진 보고와 목표, 거꾸로 간 시각
  지켰는가(RulesTheControlKept):   따른 목표가 보낸 목표와 같은가, 한 주기에 옮긴 폭, 오래된 장면의 목표,
                                   목표가 끊기면 멈추기, 멈춘 뒤에 가만히 있기

제어기의 판단은 테스트로 이미 보았다. 여기서는 실제로 돈 것이 그 판단대로였는지를 본다. 실제 팔의 기록에도 그대로 쓴다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from decisions_of_a_recording import REPORTS, TARGETS, TOP_PICTURES, WRIST_PICTURES, LastMessages
from numpy.typing import NDArray
from what_the_messages_say import NANOSECONDS_IN_A_SECOND, nanoseconds_of

NANOSECONDS_IN_A_MILLISECOND = 1_000_000
PICTURES_PER_SECOND = 30
NANOSECONDS_BETWEEN_TWO_PICTURES = NANOSECONDS_IN_A_SECOND / PICTURES_PER_SECOND
# 두 카메라의 장면이 이보다 멀면(반 장면보다 조금 길다) 짝이 아니다.
LARGEST_DIFFERENCE_OF_A_PAIR_NS = 20 * NANOSECONDS_IN_A_MILLISECOND
# 제어기가 검사한 시각과 보고에 적은 시각의 차이까지는 봐준다.
TIME_FOR_ONE_JUDGMENT_NS = NANOSECONDS_IN_A_MILLISECOND
ROUNDING_OF_AN_ANGLE = 1e-9
MESSAGES_KEPT = 300
# ArmReport의 state.
FOLLOWING = 1
HOLDING = 2
# 100개에 하나까지 빠져도 다시 돌려 보고 배우는 데 쓸 수 있다. 규칙은 하나도 어기면 안 된다.
SMALL_SHARE = 0.01
PERCENT_IN_ONE = 100


@dataclass(frozen=True)
class LimitsOfTheControl:
    """제어기에 준 값(so101_bringup/config/controllers.yaml)."""

    largest_steps_of_a_cycle: NDArray[numpy.float64]
    longest_age_of_the_observation_ns: int
    longest_silence_ns: int


@dataclass
class Finding:
    """본 것 하나: 몇 개를 보았고 그 가운데 몇 개가 틀렸는가."""

    what: str
    largest_share_allowed: float = 0.0
    number_seen: int = 0
    number_wrong: int = 0
    first_wrong: str = ""

    def add(self, *, is_right: bool, about: str) -> None:
        self.number_seen += 1
        if not is_right:
            self.add_wrong(1, about)

    def add_wrong(self, number: int, about: str) -> None:
        self.number_wrong += number
        if self.first_wrong == "":
            self.first_wrong = about

    def is_kept(self) -> bool:
        return self.number_wrong <= self.number_seen * self.largest_share_allowed


class WholenessOfARecording:
    """메시지를 온 차례로 받는다. 다 받은 뒤에 findings를 읽는다."""

    def __init__(self) -> None:
        self._lost_pictures = {
            TOP_PICTURES: Finding("위쪽 카메라의 빠진 장면", SMALL_SHARE),
            WRIST_PICTURES: Finding("손목 카메라의 빠진 장면", SMALL_SHARE),
        }
        self._missed_reports = Finding("빠진 보고", SMALL_SHARE)
        self._missed_targets = Finding("빠진 목표", SMALL_SHARE)
        self._times_that_go_back = Finding("거꾸로 간 시각")
        self._stamps: dict[str, list[int]] = {TOP_PICTURES: [], WRIST_PICTURES: [], REPORTS: []}
        self._last_cycle = 0
        self._last_sequences: dict[int, int] = {}

    def look_at(self, topic: str, message: object) -> None:
        if topic == TARGETS:
            self._look_at_the_number_of(message)
            return
        if topic not in self._stamps:
            return
        stamp_ns = nanoseconds_of(message.header.stamp)
        self._look_at_the_time(topic, stamp_ns)
        if topic == REPORTS:
            self._look_at_the_cycle_of(message)
        self._stamps[topic].append(stamp_ns)

    def findings(self) -> list[Finding]:
        return [
            *self._lost_pictures.values(),
            self._pictures_without_a_partner(),
            self._missed_reports,
            self._missed_targets,
            self._times_that_go_back,
        ]

    def _look_at_the_time(self, topic: str, stamp_ns: int) -> None:
        if len(self._stamps[topic]) == 0:
            return
        interval_ns = stamp_ns - self._stamps[topic][-1]
        self._times_that_go_back.add(is_right=interval_ns > 0, about=f"{topic}이 {interval_ns}ns 움직임")
        if topic in self._lost_pictures:
            pictures_between = round(interval_ns / NANOSECONDS_BETWEEN_TWO_PICTURES) - 1
            self._lost_pictures[topic].number_seen += 1
            if pictures_between > 0:
                about = f"간격 {interval_ns / NANOSECONDS_IN_A_MILLISECOND:.1f}ms"
                self._lost_pictures[topic].add_wrong(pictures_between, about)

    def _look_at_the_cycle_of(self, report: object) -> None:
        """번호가 줄었으면 제어기를 새로 켠 것이다. 그때부터 다시 센다."""
        cycles_between = report.cycle - self._last_cycle - 1
        self._missed_reports.number_seen += 1
        if self._last_cycle > 0 and cycles_between > 0:
            self._missed_reports.add_wrong(cycles_between, f"{self._last_cycle}번 다음이 {report.cycle}번")
        self._last_cycle = report.cycle

    def _look_at_the_number_of(self, targets: object) -> None:
        last_sequence = self._last_sequences.get(targets.session, 0)
        numbers_between = targets.sequence - last_sequence - 1
        self._missed_targets.number_seen += 1
        # 기록을 도중에 시작하면 앞의 번호가 없는 것이 맞다.
        if last_sequence > 0 and numbers_between > 0:
            self._missed_targets.add_wrong(numbers_between, f"{last_sequence}번 다음이 {targets.sequence}번")
        self._last_sequences[targets.session] = targets.sequence

    def _pictures_without_a_partner(self) -> Finding:
        finding = Finding("짝이 없는 장면", SMALL_SHARE)
        stamps_of_the_top = numpy.array(sorted(self._stamps[TOP_PICTURES]), dtype=numpy.int64)
        for stamp_ns in self._stamps[WRIST_PICTURES]:
            difference_ns = distance_to_the_nearest(stamps_of_the_top, stamp_ns)
            about = f"가장 가까운 것이 {difference_ns / NANOSECONDS_IN_A_MILLISECOND:.1f}ms 떨어짐"
            finding.add(is_right=difference_ns <= LARGEST_DIFFERENCE_OF_A_PAIR_NS, about=about)
        return finding


class RulesTheControlKept:
    def __init__(self, limits: LimitsOfTheControl) -> None:
        self._limits = limits
        self._same_as_sent = Finding("따른 목표가 보낸 목표와 같다")
        self._small_steps = Finding("한 주기에 정한 폭까지만 옮긴다")
        self._fresh_pictures = Finding("오래된 장면을 본 목표는 따르지 않는다")
        self._stops = Finding("목표가 끊기면 멈춘다")
        self._stays = Finding("멈춘 뒤에는 가만히 있다")
        self._sent = LastMessages(MESSAGES_KEPT)
        self._followed = LastMessages(MESSAGES_KEPT)
        self._last_report: object | None = None
        self._time_of_the_last_acceptance_ns = 0

    def look_at(self, topic: str, message: object) -> None:
        if topic == TARGETS:
            key = (message.session, message.sequence)
            self._sent.keep(key, message)
            self._compare_what_was_sent_and_followed(key)
        elif topic == REPORTS:
            self._look_at_the_report(message)

    def findings(self) -> list[Finding]:
        return [self._same_as_sent, self._small_steps, self._fresh_pictures, self._stops, self._stays]

    def _look_at_the_report(self, report: object) -> None:
        before = self._last_report
        self._last_report = report
        if before is None:
            return
        if report.state == FOLLOWING:
            if (report.session, report.sequence) != (before.session, before.sequence):
                self._look_at_the_new_targets_in(report)
            self._look_at_the_silence_until(report)
        if report.cycle == before.cycle + 1:
            self._look_at_the_step_between(before, report)

    def _look_at_the_new_targets_in(self, report: object) -> None:
        sent_ns = nanoseconds_of(report.time_the_targets_were_sent)
        self._time_of_the_last_acceptance_ns = sent_ns
        age_ns = sent_ns - nanoseconds_of(report.time_of_the_observation)
        self._fresh_pictures.add(
            is_right=age_ns <= self._limits.longest_age_of_the_observation_ns + TIME_FOR_ONE_JUDGMENT_NS,
            about=f"{report.cycle}번 주기에 {age_ns / NANOSECONDS_IN_A_MILLISECOND:.1f}ms 전에 찍힌 장면의 목표를 따름",
        )
        key = (report.session, report.sequence)
        self._followed.keep(key, report)
        self._compare_what_was_sent_and_followed(key)

    def _look_at_the_silence_until(self, report: object) -> None:
        if self._time_of_the_last_acceptance_ns == 0:
            return
        silence_ns = nanoseconds_of(report.time_the_targets_were_sent) - self._time_of_the_last_acceptance_ns
        self._stops.add(
            is_right=silence_ns <= self._limits.longest_silence_ns + TIME_FOR_ONE_JUDGMENT_NS,
            about=f"{report.cycle}번 주기에 {silence_ns / NANOSECONDS_IN_A_MILLISECOND:.1f}ms 동안 새 목표 없이 따름",
        )

    def _look_at_the_step_between(self, before: object, report: object) -> None:
        """설 때는 목표를 잰 자리로 한 번에 옮긴다. 미는 힘이 없어지는 쪽이라 폭을 나누지 않는다."""
        targets = numpy.asarray(report.targets)
        steps = numpy.abs(targets - numpy.asarray(before.targets))
        is_short = steps <= self._limits.largest_steps_of_a_cycle + ROUNDING_OF_AN_ANGLE
        is_where_the_joint_is = targets == numpy.asarray(report.positions)
        self._small_steps.add(
            is_right=bool(numpy.all(is_short | is_where_the_joint_is)),
            about=f"{report.cycle}번 주기에 {numpy.max(steps):.4f}rad 옮김",
        )
        if before.state == HOLDING and report.state == HOLDING:
            self._stays.add(is_right=bool(numpy.max(steps) == 0.0), about=f"{report.cycle}번 주기에 움직임")

    def _compare_what_was_sent_and_followed(self, key: tuple[int, int]) -> None:
        """보낸 목표와 보고는 기록에 어느 것이 먼저 남을지 모른다. 둘째 것이 왔을 때 견준다."""
        sent = self._sent.get(key)
        followed = self._followed.get(key)
        if sent is None or followed is None:
            return
        wanted = sent.positions
        if sent.stay_where_you_are:
            # 어디에 설지는 제어기가 정한다. 섰으면 더 갈 곳이 없다.
            wanted = followed.targets
        self._same_as_sent.add(
            is_right=numpy.array_equal(wanted, followed.destination), about=f"{key[1]}번 목표가 다름"
        )


def distance_to_the_nearest(sorted_times_ns: NDArray[numpy.int64], time_ns: int) -> float:
    """차례로 놓인 시각들 가운데 가장 가까운 것까지의 시간(ns). 하나도 없으면 무한대다."""
    if len(sorted_times_ns) == 0:
        return numpy.inf
    place = int(numpy.searchsorted(sorted_times_ns, time_ns))
    neighbors = sorted_times_ns[max(0, place - 1) : place + 1]
    return float(numpy.min(numpy.abs(neighbors - time_ns)))


def text_of(findings: Sequence[Finding]) -> str:
    lines = []
    for finding in findings:
        mark = "[지킴]"
        if not finding.is_kept():
            mark = "[못 지킴]"
        line = f"{finding.what}: {finding.number_seen}개 가운데 어긋난 것 {finding.number_wrong}개"
        if finding.largest_share_allowed > 0.0:
            line += f"(기준 {finding.largest_share_allowed * PERCENT_IN_ONE:.0f}%까지)"
        line += f" {mark}"
        if finding.first_wrong != "":
            line += f" 처음 것: {finding.first_wrong}"
        lines.append(line)
    return "\n".join(lines) + "\n"
