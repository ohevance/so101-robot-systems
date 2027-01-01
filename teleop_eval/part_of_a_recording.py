"""기록(MCAP)에서 꺼낸 한 도막. 영상과 그림을 만드는 쪽이 쓴다. ROS를 모른다.

담긴 것: 장면, 팔의 보고, 정책의 목표, 감독의 상태, 나무의 잎, 그리고 기록했으면 카메라의 그림까지.
꺼내는 일은 take_a_part_out.py가 한다. 시각은 모두 도막이 시작한 때를 0으로 센 초다.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy
from numpy.typing import NDArray

# SupervisorState의 state.
STARTING = 0
READY = 1
RUNNING = 2
RECOVERING = 3
STOPPED = 4
SECONDS_TO_COUNT_MESSAGES = 1.0
# 감독이 부분들의 탈을 한 줄에 적을 때 사이에 넣는 글자.
BETWEEN_THE_TROUBLES = "\n"


@dataclass(frozen=True)
class PartOfARecording:
    """토픽마다의 메시지를 시각과 함께 늘어놓은 것. 이름이 seconds_of_로 시작하는 것이 시각이다."""

    # 도막이 시작한 때(ns). 다른 표와 시각을 맞출 때 쓴다.
    time_of_the_start_ns: NDArray[numpy.int64]

    seconds_of_the_scenes: NDArray[numpy.float64]
    positions: NDArray[numpy.float64]
    seconds_in_the_box: NDArray[numpy.float64]

    seconds_of_the_reports: NDArray[numpy.float64]
    angles: NDArray[numpy.float64]
    commands: NDArray[numpy.float64]

    # 목표를 보내는 쪽은 둘이다. 정책과, 팔을 시작 자세로 옮기는 노드.
    seconds_of_the_targets_of_the_policy: NDArray[numpy.float64]
    seconds_of_the_targets_of_the_mover: NDArray[numpy.float64]

    seconds_of_the_states: NDArray[numpy.float64]
    states: NDArray[numpy.int64]
    reasons: NDArray[numpy.str_]
    troubles: NDArray[numpy.str_]

    seconds_of_the_leaves: NDArray[numpy.float64]
    leaves: NDArray[numpy.str_]
    attempts: NDArray[numpy.int64]

    seconds_of_the_top_pictures: NDArray[numpy.float64]
    top_pictures: NDArray[numpy.uint8]
    seconds_of_the_wrist_pictures: NDArray[numpy.float64]
    wrist_pictures: NDArray[numpy.uint8]

    # 일부러 낸 고장의 때. 고장이 없는 도막이면 NaN이다.
    second_of_the_fault: NDArray[numpy.float64]

    def last_second(self) -> float:
        return float(self.seconds_of_the_scenes[-1])

    def positions_at(self, second: float) -> NDArray[numpy.float64]:
        """그 순간의 자세. 이웃한 두 장면 사이를 고르게 잇는다. 느리게 보일 때 끊기지 않게 하려는 것이다."""
        after = int(numpy.searchsorted(self.seconds_of_the_scenes, second, side="right"))
        if after == 0:
            return self.positions[0]
        if after == len(self.seconds_of_the_scenes):
            return self.positions[-1]
        start, end = self.seconds_of_the_scenes[after - 1], self.seconds_of_the_scenes[after]
        share = (second - start) / (end - start)
        return self.positions[after - 1] * (1.0 - share) + self.positions[after] * share

    def state_at(self, second: float) -> int:
        """seconds_of_the_states와 states에서 그 순간의 것의 번호. 첫 소식보다 앞이면 첫 소식이다."""
        return place_at(self.seconds_of_the_states, second)

    def seconds_when_it_became(self, state: int) -> list[float]:
        """다른 상태에서 그 상태로 바뀐 때들."""
        moments = []
        for place in range(1, len(self.states)):
            if self.states[place] == state and self.states[place - 1] != state:
                moments.append(float(self.seconds_of_the_states[place]))
        return moments

    def second_when_the_block_stayed_in_the_box(self) -> float | None:
        """블록이 상자 안에 마지막으로 들어간 때. 끝에 상자 안에 없으면 없다."""
        if self.seconds_in_the_box[-1] == 0.0:
            return None
        outside = numpy.flatnonzero(self.seconds_in_the_box == 0.0)
        if len(outside) == 0:
            return float(self.seconds_of_the_scenes[0])
        return float(self.seconds_of_the_scenes[outside[-1] + 1])


def place_at(seconds: NDArray[numpy.float64], second: float) -> int:
    """그 순간까지 온 것 가운데 마지막 것의 번호. 아직 아무것도 오지 않았으면 첫 번호다."""
    return max(0, int(numpy.searchsorted(seconds, second, side="right")) - 1)


def messages_in_the_last_second(seconds: NDArray[numpy.float64], second: float) -> int:
    """그 순간까지의 1초 동안 온 메시지의 수."""
    after = numpy.searchsorted(seconds, second, side="right")
    before = numpy.searchsorted(seconds, second - SECONDS_TO_COUNT_MESSAGES, side="right")
    return int(after - before)


def write_the_part(path: Path, part: PartOfARecording) -> None:
    numpy.savez_compressed(path, **{field.name: getattr(part, field.name) for field in fields(part)})


def load_the_part(path: Path) -> PartOfARecording:
    with numpy.load(path) as contents:
        return PartOfARecording(**{field.name: contents[field.name] for field in fields(PartOfARecording)})
