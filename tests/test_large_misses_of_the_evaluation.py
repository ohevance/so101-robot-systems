"""평가에서 크게 빗나간 목표를 뽑는 도구의 테스트.

보는 파일: reinforcement_learning/large_misses_of_the_evaluation.py
"""

import sys
from pathlib import Path

import large_misses_of_the_evaluation as misses
import pytest

HEAD_OF_THE_EVALUATION = (
    "number_of_the_episode,number_of_the_target,target_x_m,target_y_m,target_z_m,distance_at_the_end_cm,"
    "largest_speed_of_a_joint_in_the_last_second_rad_per_s"
)


def write_a_seed(folder: Path, lines_of_the_evaluation: list[str]) -> None:
    """시드 폴더 하나에 평가의 표를 쓴다."""
    folder.mkdir(parents=True)
    text = "\n".join([HEAD_OF_THE_EVALUATION, *lines_of_the_evaluation]) + "\n"
    (folder / "evaluation_of_the_reach_policy.csv").write_text(text, encoding="utf-8")


def test_only_the_targets_left_farther_than_five_centimeters_are_large_misses(tmp_path: Path) -> None:
    lines = ["0,0,0.2,0.1,0.1,0.30,0.01", "3,1,0.2,0.1,0.1,5.00,0.02", "7,2,0.18,0.02,0.10,9.60,0.03"]
    write_a_seed(tmp_path / "seed_1", lines)

    rows = misses.large_misses_of(tmp_path / "seed_1")

    # 꼭 5cm인 목표는 크게 빗나간 것으로 세지 않는다(5cm를 넘어야 센다).
    assert len(rows) == 1
    assert rows[0]["number_of_the_episode"] == "7"


def test_the_numbers_only_lines_count_the_target_from_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_a_seed(tmp_path / "seed_3", ["20,0,0.25,0.20,0.05,14.81,0.00"])
    write_a_seed(tmp_path / "seed_4", ["0,2,0.18,0.02,0.10,9.60,0.00", "5,1,0.2,0.1,0.1,0.20,0.00"])
    monkeypatch.setattr(sys, "argv", ["large_misses_of_the_evaluation.py", "--folder", str(tmp_path), "--numbers-only"])

    misses.main()

    assert capsys.readouterr().out.splitlines() == ["3 20 1", "4 0 3"]


def test_the_table_ends_with_the_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_a_seed(tmp_path / "seed_1", ["0,0,0.2,0.1,0.1,0.30,0.01"])
    write_a_seed(tmp_path / "seed_2", ["65,2,0.19,0.03,0.12,7.25,0.40"])
    monkeypatch.setattr(sys, "argv", ["large_misses_of_the_evaluation.py", "--folder", str(tmp_path)])

    misses.main()

    printed = capsys.readouterr().out
    assert "seed_2 | 에피소드 65 | 목표 3" in printed
    assert "끝의 오차  7.25 cm" in printed
    assert printed.splitlines()[-1] == "  합계: 5cm를 넘게 남긴 목표 1개"
