"""계산 간격에 의존하는 정책을 가려내는 판정을 테스트한다."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reinforcement_learning"))

from evaluate_pick_policies_with_finer_physics import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    TableRow,
    depends_on_physics_step,
)


def make_rows(*success_rates: float) -> list[TableRow]:
    return [TableRow("policy", 3.333, 300, fraction, 0.9) for fraction in success_rates]


def test_policy_that_succeeds_with_finer_physics_does_not_depend_on_step() -> None:
    assert not depends_on_physics_step(make_rows(0.93, 0.96, 0.89))


def test_policy_that_fails_with_finer_physics_depends_on_step() -> None:
    assert depends_on_physics_step(make_rows(0.93, 0.94, 0.80))
