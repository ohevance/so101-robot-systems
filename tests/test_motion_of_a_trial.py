"""시도 하나의 움직임에서 값을 셈하는 부분의 테스트."""

from pathlib import Path

import numpy
import pytest
from motion_of_a_trial import load_the_motion, pushed_distances_cm


def written_motion(folder: Path, seconds_in_the_box: list[float]) -> Path:
    """장면은 0.1초마다 여섯 장이고, 정책의 첫 목표는 0.25초에 나갔다."""
    file = folder / "motion.npz"
    numpy.savez(
        file,
        seconds=numpy.arange(6) * 0.1,
        positions=numpy.arange(6 * 13, dtype=float).reshape(6, 13),
        seconds_in_the_box=numpy.array(seconds_in_the_box),
        seconds_of_the_targets=numpy.array([0.25, 0.35, 0.45]),
        picture_to_motor_ms=numpy.array([20.0, 21.0, 22.0]),
    )
    return file


def test_the_time_starts_with_the_first_target(tmp_path: Path) -> None:
    motion = load_the_motion(written_motion(tmp_path, [0.0] * 6))
    assert motion.seconds == pytest.approx([-0.05, 0.05, 0.15, 0.25])
    assert motion.seconds_of_the_targets[0] == 0.0
    assert motion.positions[0, 0] == 26.0


def test_the_scene_that_was_visible_at_a_time(tmp_path: Path) -> None:
    motion = load_the_motion(written_motion(tmp_path, [0.0] * 6))
    assert motion.scene_at(-1.0) == 0
    assert motion.scene_at(0.04) == 0
    assert motion.scene_at(0.06) == 1
    assert motion.scene_at(9.0) == 3


def test_the_success_comes_after_a_whole_second_in_the_box(tmp_path: Path) -> None:
    almost = load_the_motion(written_motion(tmp_path, [0.0, 0.0, 0.0, 0.0, 0.5, 0.99]))
    done = load_the_motion(written_motion(tmp_path, [0.0, 0.0, 0.0, 0.5, 1.0, 1.1]))
    assert almost.second_of_the_success() is None
    assert done.second_of_the_success() == pytest.approx(0.15)


def test_a_block_that_was_lifted_is_no_longer_pushed() -> None:
    on_the_table = 0.015
    places = numpy.array(
        [
            [0.20, 0.00, on_the_table],
            [0.23, 0.04, on_the_table],
            [0.23, 0.04, on_the_table + 0.02],
            [0.30, 0.10, on_the_table],
        ]
    )
    distances = pushed_distances_cm(places)
    assert distances[:2] == pytest.approx([0.0, 5.0])
    assert numpy.all(numpy.isnan(distances[2:]))
