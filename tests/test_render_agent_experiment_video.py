"""에이전트의 실험을 보여 주는 영상: 어느 정책을 보여 주는지와, 마지막 카드에 무엇을 적는지."""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

import render_agent_experiment_video  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
from explained_video import RowOfACard  # noqa: E402  위와 같은 이유다.
from render_agent_experiment_video import (  # noqa: E402  위와 같은 이유다.
    build_last_card,
    find_median_seed,
    get_best_success_rate_after_round,
    load_adaptations,
)

MEDIAN_SEED = 2
BEST_SUCCESS_RATE_OF_SEED_1 = 0.93


def test_last_card_reports_every_adapted_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """영상에는 마지막 성공률이 중앙값인 정책을 보여 주고, 카드에는 다른 팔에 맞춘 모든 정책의 결과를 적는다.

    카드를 이미지로 그리려면 한글 글꼴이 있어야 한다. 글꼴이 없는 PC에서도 확인할 수 있게, 그리기 전에 카드의 글을
    받아서 확인한다.
    """
    success_rates_by_seed = {1: (0.69, 0.0, 0.93, 0.0), 2: (0.363, 0.903, 0.84, 0.72), 3: (0.197, 0.0, 0.687, 0.85)}
    for seed, success_rates in success_rates_by_seed.items():
        directory = tmp_path / "adaptation" / f"seed_{seed}"
        directory.mkdir(parents=True)
        lines = ["completed_trainings,arm_moved_duration_s,arm_success_rate"]
        for completed_trainings, success_rate in enumerate(success_rates):
            lines.append(f"{completed_trainings},{60 * completed_trainings},{success_rate}")
        (directory / "adaptation.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    adaptations = load_adaptations(tmp_path)
    assert find_median_seed(adaptations) == MEDIAN_SEED
    assert get_best_success_rate_after_round(adaptations[1]) == BEST_SUCCESS_RATE_OF_SEED_1

    card_texts: dict[str, str] = {}

    def collect_card_texts(heading: str, rows: list[RowOfACard]) -> None:
        for row in rows:
            card_texts[row.label] = row.text

    monkeypatch.setattr(render_agent_experiment_video, "card", collect_card_texts)
    build_last_card(adaptations, MEDIAN_SEED)
    assert "69.0%, 36.3%, 19.7%" in card_texts["맞추기 전"]
    assert "0.0%, 72.0%, 85.0%" in card_texts["맞춘 뒤"]
    assert "중앙값 72.0%" in card_texts["맞춘 뒤"]
    assert "93.0%, 90.3%, 85.0%" in card_texts["맞춘 뒤"]
    assert "36.3% → 72.0%" in card_texts["이 영상"]
