#!/usr/bin/env python3
"""기록(MCAP)에서 시도 하나의 움직임과 제어기의 보고를 꺼내 파일 하나(npz)로 옮긴다. 영상을 만드는 쪽은 ROS를 모른다.

실행: ros2 run so101_nodes take_the_motion_out.py --recording <기록의 폴더> --trial 3 --output motion.npz

꺼내는 것. 시각은 그 시도의 첫 장면을 0으로 센 초다.
  seconds, positions                       장면마다의 시각과 자세(qpos)
  seconds_in_the_box                       블록이 상자 안에 이어서 있은 시간
  seconds_of_the_reports, states, followed 보고마다의 시각, 제어기의 상태, 그때까지 따른 목표의 수
  seconds_of_the_targets, picture_to_motor_ms  목표마다 모터로 나간 시각과, 장면이 찍힌 때부터 걸린 시간
"""

import argparse
import sys
from pathlib import Path

import numpy
from messages_of_a_recording import messages_in
from so101_interfaces.msg import ArmReport
from what_the_messages_say import NANOSECONDS_IN_A_SECOND, nanoseconds_of

NANOSECONDS_IN_A_MILLISECOND = 1_000_000
STATE = "/simulation/state"
JUDGMENT = "/simulation/judgment"
REPORT = "/arm_controller/report"


class MotionOfATrial:
    """그 시도의 것만 모은다. 시도의 번호는 블록을 놓은 번호와 같다.

    블록을 놓은 때부터, 정책이 팔을 내놓을 때까지다. 그 뒤로는 다른 쪽(session이 다르다)이 팔을 시작 자세로 옮긴다.
    """

    def __init__(self, number: int) -> None:
        self._number = number
        self._is_during_the_trial = False
        self._session_of_the_policy: int | None = None
        self._times_ns: dict[str, list[int]] = {"scenes": [], "reports": [], "targets": []}
        self._values: dict[str, list[object]] = {
            "positions": [],
            "seconds_in_the_box": [],
            "states": [],
            "followed": [],
            "picture_to_motor_ms": [],
        }
        self._last_followed: int | None = None

    def look_at(self, topic: str, message: object) -> None:
        if topic == STATE and self._session_of_the_policy is None:
            self._is_during_the_trial = message.number_of_the_placement == self._number
        if not self._is_during_the_trial:
            return
        if topic == STATE:
            self._times_ns["scenes"].append(nanoseconds_of(message.header.stamp))
            self._values["positions"].append(message.positions.tolist())
        elif topic == JUDGMENT:
            self._values["seconds_in_the_box"].append(message.seconds_in_the_box)
        else:
            self._look_at_the_report(message)

    def _look_at_the_report(self, report: ArmReport) -> None:
        has_followed_more = self._last_followed is not None and report.accepted > self._last_followed
        if has_followed_more and self._session_of_the_policy is None:
            self._session_of_the_policy = report.session
        if self._session_of_the_policy not in (None, report.session):
            self._is_during_the_trial = False
            return
        self._times_ns["reports"].append(nanoseconds_of(report.header.stamp))
        self._values["states"].append(report.state)
        self._values["followed"].append(report.accepted)
        if has_followed_more:
            sent_ns = nanoseconds_of(report.time_the_targets_were_sent)
            time_from_the_picture_ns = sent_ns - nanoseconds_of(report.time_of_the_observation)
            self._times_ns["targets"].append(sent_ns)
            self._values["picture_to_motor_ms"].append(time_from_the_picture_ns / NANOSECONDS_IN_A_MILLISECOND)
        self._last_followed = report.accepted

    def write(self, path: Path) -> int:
        """쓰고, 장면의 수를 돌려준다."""
        number_of_scenes = len(self._times_ns["scenes"])
        if number_of_scenes == 0:
            raise ValueError(f"기록에 {self._number}번째 시도가 없습니다")
        start_ns = self._times_ns["scenes"][0]
        judged = self._values["seconds_in_the_box"][:number_of_scenes]
        numpy.savez_compressed(
            path,
            seconds=seconds_after(start_ns, self._times_ns["scenes"][: len(judged)]),
            positions=numpy.array(self._values["positions"][: len(judged)]),
            seconds_in_the_box=numpy.array(judged),
            seconds_of_the_reports=seconds_after(start_ns, self._times_ns["reports"]),
            states=numpy.array(self._values["states"]),
            followed=numpy.array(self._values["followed"]),
            seconds_of_the_targets=seconds_after(start_ns, self._times_ns["targets"]),
            picture_to_motor_ms=numpy.array(self._values["picture_to_motor_ms"]),
        )
        return number_of_scenes


def seconds_after(start_ns: int, times_ns: list[int]) -> numpy.ndarray:
    return (numpy.array(times_ns, dtype=numpy.int64) - start_ns) / NANOSECONDS_IN_A_SECOND


def main() -> int:
    parser = argparse.ArgumentParser(description="기록에서 시도 하나의 움직임을 꺼낸다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    motion = MotionOfATrial(arguments.trial)
    for topic, message in messages_in(arguments.recording, (STATE, JUDGMENT, REPORT)):
        motion.look_at(topic, message)
    number_of_scenes = motion.write(arguments.output)
    print(f"{arguments.trial}번째 시도의 장면 {number_of_scenes}개를 {arguments.output}에 썼다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
