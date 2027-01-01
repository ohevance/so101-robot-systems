#!/usr/bin/env python3
"""행동 트리로 블록을 넣은 기록(MCAP)에서 블록 하나에 들인 일을 꺼내 파일 하나(npz)로 옮긴다.

영상을 만드는 쪽은 ROS를 모른다.

실행: ros2 run so101_nodes take_the_task_out.py --recording <기록의 폴더> --block 2 --output block_2.npz

꺼내는 것. 시각은 트리가 그 블록의 일을 시작한 때를 0으로 센 초다.
  seconds, positions                      장면마다의 시각과 자세(qpos)
  seconds_in_the_box                      블록이 상자 안에 이어서 있은 시간
  seconds_of_the_states, states, reasons  감독이 알린 상태(SupervisorState의 번호)와 까닭
  seconds_of_the_leaves, leaves, attempts 트리의 잎이 일을 시작한 시각, 잎의 이름, 몇 번째 시도인지
"""

import argparse
import sys
from pathlib import Path

import numpy
from messages_of_a_recording import messages_in
from so101_interfaces.msg import SupervisorState, TaskProgress
from what_the_messages_say import NANOSECONDS_IN_A_SECOND, nanoseconds_of

SCENE = "/simulation/state"
JUDGMENT = "/simulation/judgment"
SUPERVISOR = "/supervisor_of_the_arm/state"
PROGRESS = "/task_of_the_arm/progress"
# 다음 블록의 일이 시작된 뒤에도 이만큼은 더 꺼낸다. 끝난 모습을 보이는 데 쓴다.
SECONDS_AFTER_THE_END = 0.5


class TaskOfOneBlock:
    """그 블록의 일이 시작된 때부터 다음 블록의 일이 시작되고 조금 뒤까지를 모은다."""

    def __init__(self, block: int) -> None:
        self._block = block
        self._start_ns: int | None = None
        self._end_ns: int | None = None
        self._last_state: SupervisorState | None = None
        self._times_ns: dict[str, list[int]] = {"scenes": [], "states": [], "leaves": []}
        self._positions: list[list[float]] = []
        self._seconds_in_the_box: list[float] = []
        self._states: list[SupervisorState] = []
        self._leaves: list[TaskProgress] = []

    def look_at(self, topic: str, message: object) -> None:
        time_ns = nanoseconds_of(message.header.stamp)
        if topic == PROGRESS:
            self._look_at_the_progress(message, time_ns)
        if topic == SUPERVISOR and self._start_ns is None:
            self._last_state = message
        if self._start_ns is None or (self._end_ns is not None and time_ns > self._end_ns):
            return
        if topic == SCENE:
            self._times_ns["scenes"].append(time_ns)
            self._positions.append(message.positions.tolist())
        elif topic == JUDGMENT:
            self._seconds_in_the_box.append(message.seconds_in_the_box)
        elif topic == SUPERVISOR:
            self._keep_the_state(message, time_ns)

    def _look_at_the_progress(self, progress: TaskProgress, time_ns: int) -> None:
        if progress.block == self._block:
            if self._start_ns is None:
                self._start_ns = time_ns
                self._keep_the_state(self._last_state, time_ns)
            self._times_ns["leaves"].append(time_ns)
            self._leaves.append(progress)
        elif self._start_ns is not None and self._end_ns is None:
            self._end_ns = time_ns + round(SECONDS_AFTER_THE_END * NANOSECONDS_IN_A_SECOND)

    def _keep_the_state(self, state: SupervisorState, time_ns: int) -> None:
        """감독은 상태가 바뀌지 않아도 0.5초마다 알린다. 바뀐 것만 남긴다."""
        if len(self._states) > 0 and self._states[-1].state == state.state:
            return
        self._times_ns["states"].append(time_ns)
        self._states.append(state)

    def write(self, path: Path) -> int:
        """쓰고, 장면의 수를 돌려준다."""
        if self._start_ns is None:
            raise ValueError(f"기록에 {self._block}번째 블록이 없습니다")
        number_of_scenes = min(len(self._positions), len(self._seconds_in_the_box))
        numpy.savez_compressed(
            path,
            seconds=self._seconds_of("scenes")[:number_of_scenes],
            positions=numpy.array(self._positions[:number_of_scenes]),
            seconds_in_the_box=numpy.array(self._seconds_in_the_box[:number_of_scenes]),
            seconds_of_the_states=self._seconds_of("states"),
            states=numpy.array([state.state for state in self._states]),
            reasons=numpy.array([state.why for state in self._states]),
            seconds_of_the_leaves=self._seconds_of("leaves"),
            leaves=numpy.array([progress.leaf for progress in self._leaves]),
            attempts=numpy.array([progress.attempt for progress in self._leaves]),
        )
        return number_of_scenes

    def _seconds_of(self, name: str) -> numpy.ndarray:
        return (numpy.array(self._times_ns[name], dtype=numpy.int64) - self._start_ns) / NANOSECONDS_IN_A_SECOND


def main() -> int:
    parser = argparse.ArgumentParser(description="기록에서 블록 하나에 들인 일을 꺼낸다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    task = TaskOfOneBlock(arguments.block)
    for topic, message in messages_in(arguments.recording, (SCENE, JUDGMENT, SUPERVISOR, PROGRESS)):
        task.look_at(topic, message)
    number_of_scenes = task.write(arguments.output)
    print(f"{arguments.block}번째 블록의 장면 {number_of_scenes}개를 {arguments.output}에 썼다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
