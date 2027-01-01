"""행동 트리가 블록 하나에 들인 일을 읽는 부분의 테스트."""

from pathlib import Path

import numpy
import pytest
from work_on_one_block import READY, RECOVERING, RUNNING, WorkOnOneBlock, load_the_work


@pytest.fixture
def work(tmp_path: Path) -> WorkOnOneBlock:
    """10초 동안의 일. 3초에 정책이 움직였고, 4초에 고장이 났고, 6초에 되살아났다. 블록은 9초부터 상자 안에 있다."""
    seconds = numpy.arange(0.0, 10.5, 0.5)
    seconds_in_the_box = numpy.maximum(0.0, seconds - 8.5)
    numpy.savez(
        tmp_path / "block.npz",
        seconds=seconds,
        positions=numpy.zeros((len(seconds), 13)),
        seconds_in_the_box=seconds_in_the_box,
        seconds_of_the_states=numpy.array([0.0, 3.0, 4.0, 6.0, 7.0]),
        states=numpy.array([READY, RUNNING, RECOVERING, READY, RUNNING]),
        reasons=numpy.array(["모두 멀쩡하다", "맡겼다", "케이블이 빠졌다", "모두 멀쩡하다", "맡겼다"]),
        seconds_of_the_leaves=numpy.array([0.0, 1.0, 3.0, 7.0]),
        leaves=numpy.array(["SystemIsReady", "PutANewBlock", "PolicyPutsTheBlockIntoTheBox"] * 2)[[0, 1, 2, 5]],
        attempts=numpy.array([0, 0, 1, 2]),
    )
    return load_the_work(tmp_path / "block.npz")


@pytest.mark.parametrize(
    ("second", "state"), [(2.9, READY), (3.0, RUNNING), (5.9, RECOVERING), (6.0, READY), (99.0, RUNNING)]
)
def test_a_state_lasts_until_the_next_one_begins(work: WorkOnOneBlock, second: float, state: int) -> None:
    assert work.state_at(second).state == state


def test_the_leaf_and_its_attempt(work: WorkOnOneBlock) -> None:
    assert work.leaves[work.leaf_at(2.9)] == "PutANewBlock"
    assert work.attempts[work.leaf_at(3.0)] == 1
    assert work.attempts[work.leaf_at(8.0)] == 2
    assert work.first_second_of("PolicyPutsTheBlockIntoTheBox") == 3.0


def test_the_block_went_in_after_the_last_scene_outside(work: WorkOnOneBlock) -> None:
    assert work.second_in_the_box() == 9.0
    assert work.scene_at(9.2) == 18
    assert work.scene_at(-1.0) == 0


def test_a_block_that_ends_outside_never_went_in(work: WorkOnOneBlock) -> None:
    outside = WorkOnOneBlock(
        work.seconds,
        work.positions,
        numpy.zeros(len(work.seconds)),
        work.states,
        work.seconds_of_the_leaves,
        work.leaves,
        work.attempts,
    )
    assert outside.second_in_the_box() is None
