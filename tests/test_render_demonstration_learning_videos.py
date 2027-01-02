"""시범으로 학습한 정책의 영상: 어느 시드를 보여 주고, 마지막 카드에 무엇을 적는지 확인한다."""

import csv
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("PIL")
pytest.importorskip("lerobot")

REPOSITORY_DIRECTORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "reinforcement_learning"))

from explained_video import GREEN, RED  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from render_demonstration_learning_videos import (  # noqa: E402  위와 같은 이유다.
    PAIRS,
    RESIDUAL_PAIR,
    build_last_card_rows,
    find_median_seed,
)

RESIDUAL_SUCCESS_RATES = {1: 0.83, 2: 0.933, 3: 0.907, 4: 0.90, 5: 0.863}
IMITATION_SUCCESS_RATES = {1: 0.533, 2: 0.583, 3: 0.503, 4: 0.65, 5: 0.487}
MIN_SUCCESS_RATE_IN_TEST = 0.85


def write_summary_csv(path: Path) -> None:
    rows = []
    for policy, success_rates in (("imitation", IMITATION_SUCCESS_RATES), ("corrected", RESIDUAL_SUCCESS_RATES)):
        for seed, success_rate in success_rates.items():
            for area in ("near", "wide"):
                rows.append(
                    {
                        "area": area,
                        "policy": policy,
                        "seed": str(seed),
                        "success_rate": str(success_rate),
                        "meets_criteria": str(success_rate >= MIN_SUCCESS_RATE_IN_TEST),
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_median_seed_is_selected(tmp_path: Path) -> None:
    summary_path = tmp_path / "policies_on_the_real_desk.csv"
    write_summary_csv(summary_path)
    # 시드 다섯 개의 성공률은 83.0, 86.3, 90.0, 90.7, 93.3이다. 중앙값은 시드 4의 90.0이다.
    assert find_median_seed(summary_path, "corrected") == 4


def test_last_card_summarizes_all_seeds(tmp_path: Path) -> None:
    summary_path = tmp_path / "policies_on_the_real_desk.csv"
    write_summary_csv(summary_path)
    first_row, second_row, meaning, shown_row = build_last_card_rows(PAIRS[RESIDUAL_PAIR], summary_path, 4)
    assert first_row.color == RED
    assert "중앙값 53.3%(48.7~65.0)" in first_row.text
    assert "0개가 기준을 통과함" in first_row.text
    assert second_row.color == GREEN
    assert "중앙값 90.0%(83.0~93.3)" in second_row.text
    assert "4개가 기준을 통과함" in second_row.text
    assert "못 미칩니다" not in meaning.text
    assert "90.0%" in shown_row.text
