"""기록에서 꺼낸 한 도막(part_of_a_recording.py)과, 나무의 잎이 되었는지 가리는 셈(panels_of_the_system.py)의 테스트."""

from dataclasses import replace
from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco")

from panels_of_the_system import spans_of_the_leaves  # noqa: E402
from part_of_a_recording import (  # noqa: E402
    READY,
    RECOVERING,
    RUNNING,
    PartOfARecording,
    load_the_part,
    messages_in_the_last_second,
    write_the_part,
)

NOTHING = numpy.zeros(0)
NO_PICTURES = numpy.zeros((0, 2, 2, 3), dtype=numpy.uint8)


@pytest.fixture
def part() -> PartOfARecording:
    """4초짜리 도막. 1초에 정책이 깨어나고, 2초에 고장이 나고, 3초에 되살아난다. 블록은 끝까지 상자 밖에 있다."""
    seconds = numpy.arange(0.0, 4.01, 0.5)
    return PartOfARecording(
        time_of_the_start_ns=numpy.array(0),
        seconds_of_the_scenes=seconds,
        positions=numpy.stack([seconds, seconds * 2.0], axis=1),
        seconds_in_the_box=numpy.zeros(len(seconds)),
        seconds_of_the_reports=seconds,
        angles=numpy.zeros((len(seconds), 6)),
        commands=numpy.zeros((len(seconds), 6)),
        seconds_of_the_targets_of_the_policy=NOTHING,
        seconds_of_the_targets_of_the_mover=NOTHING,
        seconds_of_the_states=numpy.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
        states=numpy.array([READY, READY, RUNNING, RUNNING, RECOVERING, RECOVERING, READY]),
        reasons=numpy.array([""] * 7),
        troubles=numpy.array([""] * 7),
        seconds_of_the_leaves=NOTHING,
        leaves=numpy.array([], dtype=str),
        attempts=numpy.array([], dtype=numpy.int64),
        seconds_of_the_top_pictures=NOTHING,
        top_pictures=NO_PICTURES,
        seconds_of_the_wrist_pictures=NOTHING,
        wrist_pictures=NO_PICTURES,
        second_of_the_fault=numpy.array(2.0),
    )


def test_a_pose_between_two_scenes_is_in_between(part: PartOfARecording) -> None:
    numpy.testing.assert_allclose(part.positions_at(0.75), [0.75, 1.5])


@pytest.mark.parametrize(("second", "expected"), [(-1.0, [0.0, 0.0]), (9.0, [4.0, 8.0])])
def test_outside_the_part_the_nearest_scene_stays(part: PartOfARecording, second: float, expected: list[float]) -> None:
    numpy.testing.assert_allclose(part.positions_at(second), expected)


def test_the_state_that_was_told_again_is_no_change(part: PartOfARecording) -> None:
    assert part.seconds_when_it_became(RUNNING) == [1.0]
    assert part.seconds_when_it_became(RECOVERING) == [2.0]
    assert part.seconds_when_it_became(READY) == [3.0]


def test_only_the_messages_of_the_last_second_count() -> None:
    seconds = numpy.array([0.1, 0.9, 1.0, 1.8])
    assert messages_in_the_last_second(seconds, 1.95) == 2


def test_a_block_that_fell_out_again_is_not_in_the_box(part: PartOfARecording) -> None:
    fell_out = replace(part, seconds_in_the_box=numpy.array([0.0, 0.0, 0.1, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert fell_out.second_when_the_block_stayed_in_the_box() is None


def test_the_block_is_in_the_box_since_it_last_went_in(part: PartOfARecording) -> None:
    went_in = replace(part, seconds_in_the_box=numpy.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.6, 1.1, 1.6]))
    assert went_in.second_when_the_block_stayed_in_the_box() == 2.5


def test_what_was_written_is_read(part: PartOfARecording, tmp_path: Path) -> None:
    write_the_part(tmp_path / "part.npz", part)
    read = load_the_part(tmp_path / "part.npz")
    numpy.testing.assert_array_equal(read.states, part.states)
    assert float(read.second_of_the_fault) == 2.0


def test_the_leaf_before_a_new_start_has_failed(part: PartOfARecording) -> None:
    """첫 시도에서 고장이 나, 준비하기로 돌아갔다가 두 번째에 넣은 기록."""
    of_a_block = replace(
        part,
        seconds_of_the_leaves=numpy.array([0.0, 0.2, 0.6, 0.8, 0.9, 1.0, 2.0, 3.0, 3.2]),
        leaves=numpy.array(
            [
                "SystemIsReady",
                "MoveToTheStartPose",
                "PutANewBlock",
                "SystemIsReady",
                "MoveToTheStartPose",
                "PolicyPutsTheBlockIntoTheBox",
                "SystemIsReady",
                "MoveToTheStartPose",
                "PolicyPutsTheBlockIntoTheBox",
            ]
        ),
        attempts=numpy.array([0, 0, 0, 0, 0, 1, 1, 1, 2]),
        seconds_in_the_box=numpy.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.6]),
    )
    spans = spans_of_the_leaves(of_a_block)
    assert [span.is_success for span in spans] == [True, True, True, True, True, False, True, True, True]
    # 준비하기의 잎은 나무의 두 곳에 있다. 블록을 놓은 뒤의 것은 다른 곳의 것이다.
    assert spans[0].leaf is not spans[3].leaf
    assert spans[3].leaf is spans[6].leaf
    assert spans[-1].last_second == 3.5
