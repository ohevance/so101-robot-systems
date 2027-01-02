"""에이전트의 실험을 보여 주는 영상: 어느 정책을 보여 주는지와, 마지막 카드에 무엇을 적는지."""

from pathlib import Path

import pytest

MEDIAN_SEED = 2
BEST_SUCCESS_RATE_OF_SEED_1 = 0.93
COLOR_CHANNEL_COUNT = 3


def test_last_card_reports_every_adapted_policy(tmp_path: Path) -> None:
    """영상에는 마지막 성공률이 중앙값인 정책을 보여 주고, 카드에는 다른 팔에 맞춘 모든 정책의 결과를 적는다."""
    video_module = pytest.importorskip("render_agent_experiment_video")
    success_rates_by_seed = {1: (0.69, 0.0, 0.93, 0.0), 2: (0.363, 0.903, 0.84, 0.72), 3: (0.197, 0.0, 0.687, 0.85)}
    for seed, success_rates in success_rates_by_seed.items():
        directory = tmp_path / "adaptation" / f"seed_{seed}"
        directory.mkdir(parents=True)
        lines = ["completed_trainings,arm_moved_duration_s,arm_success_rate"]
        for completed_trainings, success_rate in enumerate(success_rates):
            lines.append(f"{completed_trainings},{60 * completed_trainings},{success_rate}")
        (directory / "adaptation.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    adaptations = video_module.load_adaptations(tmp_path)
    assert video_module.find_median_seed(adaptations) == MEDIAN_SEED
    assert video_module.get_best_success_rate_after_round(adaptations[1]) == BEST_SUCCESS_RATE_OF_SEED_1
    card_image = video_module.build_last_card(adaptations, MEDIAN_SEED)
    assert card_image.shape[2] == COLOR_CHANNEL_COUNT
