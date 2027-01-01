"""행동 트리가 블록 하나에 들인 일(take_the_task_out.py가 쓴 파일)을 읽는다. 영상과 그림을 만드는 쪽이 쓴다."""

from dataclasses import dataclass
from pathlib import Path

import numpy
from numpy.typing import NDArray

# SupervisorState의 state.
READY = 1
RUNNING = 2
RECOVERING = 3
LEAF_THAT_PUTS_THE_BLOCK = "PutANewBlock"
LEAF_THAT_DRIVES = "PolicyPutsTheBlockIntoTheBox"


@dataclass(frozen=True)
class SpanOfAState:
    """시스템이 한 상태로 있던 동안."""

    state: int
    why: str
    first_second: float
    last_second: float


@dataclass(frozen=True)
class WorkOnOneBlock:
    """시각은 트리가 그 블록의 일을 시작한 때를 0으로 센 초다."""

    seconds: NDArray[numpy.float64]
    positions: NDArray[numpy.float64]
    seconds_in_the_box: NDArray[numpy.float64]
    states: tuple[SpanOfAState, ...]
    seconds_of_the_leaves: NDArray[numpy.float64]
    leaves: tuple[str, ...]
    attempts: tuple[int, ...]

    def scene_at(self, second: float) -> int:
        """그 시각에 보이던 장면의 번호. 첫 장면보다 앞이면 첫 장면이다."""
        return max(0, int(numpy.searchsorted(self.seconds, second, side="right")) - 1)

    def state_at(self, second: float) -> SpanOfAState:
        for span in self.states:
            if second < span.last_second:
                return span
        return self.states[-1]

    def leaf_at(self, second: float) -> int:
        """그 시각에 일하던 잎의 차례(leaves의 번호)."""
        return max(0, int(numpy.searchsorted(self.seconds_of_the_leaves, second, side="right")) - 1)

    def first_second_of(self, leaf: str) -> float:
        return float(self.seconds_of_the_leaves[self.leaves.index(leaf)])

    def second_in_the_box(self) -> float | None:
        """블록이 상자 안에 마지막으로 들어간 때. 끝에 상자 안에 없으면 없다."""
        if len(self.seconds) == 0 or self.seconds_in_the_box[-1] == 0.0:
            return None
        last_outside = numpy.flatnonzero(self.seconds_in_the_box == 0.0)[-1]
        return float(self.seconds[last_outside + 1])


def load_the_work(path: Path) -> WorkOnOneBlock:
    with numpy.load(path) as contents:
        seconds = contents["seconds"]
        starts = contents["seconds_of_the_states"]
        ends = [*starts[1:], seconds[-1]]
        states = []
        for state, why, start, end in zip(contents["states"], contents["reasons"], starts, ends, strict=True):
            states.append(SpanOfAState(int(state), str(why), float(start), float(end)))
        return WorkOnOneBlock(
            seconds=seconds,
            positions=contents["positions"],
            seconds_in_the_box=contents["seconds_in_the_box"],
            states=tuple(states),
            seconds_of_the_leaves=contents["seconds_of_the_leaves"],
            leaves=tuple(str(leaf) for leaf in contents["leaves"]),
            attempts=tuple(int(attempt) for attempt in contents["attempts"]),
        )
