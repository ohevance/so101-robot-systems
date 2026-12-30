"""계산 간격에 기댄 정책을 가려내는 판정을 확인한다."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reinforcement_learning"))

from try_the_pick_policies_with_finer_physics import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    RowOfTheTable,
    leans_on_the_step_of_the_physics,
)


def rows_with(*shares_of_successes: float) -> list[RowOfTheTable]:
    return [RowOfTheTable("policy", 3.333, 300, share, 0.9) for share in shares_of_successes]


def test_a_policy_that_does_as_well_with_finer_physics_does_not_lean_on_the_step() -> None:
    assert not leans_on_the_step_of_the_physics(rows_with(0.93, 0.96, 0.89))


def test_a_policy_that_fails_with_finer_physics_leans_on_the_step() -> None:
    assert leans_on_the_step_of_the_physics(rows_with(0.93, 0.94, 0.80))
