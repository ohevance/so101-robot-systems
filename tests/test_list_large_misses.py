"""평가에서 크게 빗나간 목표를 찾는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/list_large_misses.py
"""

import sys
from pathlib import Path

import list_large_misses as large_misses
import pytest

EVALUATION_HEAD = (
    "episode_index,target_index,target_x_m,target_y_m,target_z_m,final_error_cm,last_second_max_joint_speed_radps"
)


def write_seed(directory: Path, evaluation_lines: list[str]) -> None:
    """시드 폴더 하나에 평가 표를 쓴다."""
    directory.mkdir(parents=True)
    text = "\n".join([EVALUATION_HEAD, *evaluation_lines]) + "\n"
    (directory / "evaluation_of_the_reach_policy.csv").write_text(text, encoding="utf-8")


def test_only_errors_above_five_centimeters_are_large_misses(tmp_path: Path) -> None:
    lines = ["0,0,0.2,0.1,0.1,0.30,0.01", "3,1,0.2,0.1,0.1,5.00,0.02", "7,2,0.18,0.02,0.10,9.60,0.03"]
    write_seed(tmp_path / "seed_1", lines)

    rows = large_misses.find_large_misses(tmp_path / "seed_1")

    # 정확히 5cm인 목표는 크게 빗나간 것으로 세지 않는다(5cm를 넘어야 센다).
    assert len(rows) == 1
    assert rows[0]["episode_index"] == "7"


def test_numbers_only_output_counts_targets_from_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_seed(tmp_path / "seed_3", ["20,0,0.25,0.20,0.05,14.81,0.00"])
    write_seed(tmp_path / "seed_4", ["0,2,0.18,0.02,0.10,9.60,0.00", "5,1,0.2,0.1,0.1,0.20,0.00"])
    monkeypatch.setattr(sys, "argv", ["list_large_misses.py", "--directory", str(tmp_path), "--numbers-only"])

    large_misses.main()

    assert capsys.readouterr().out.splitlines() == ["3 20 1", "4 0 3"]


def test_table_ends_with_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_seed(tmp_path / "seed_1", ["0,0,0.2,0.1,0.1,0.30,0.01"])
    write_seed(tmp_path / "seed_2", ["65,2,0.19,0.03,0.12,7.25,0.40"])
    monkeypatch.setattr(sys, "argv", ["list_large_misses.py", "--directory", str(tmp_path)])

    large_misses.main()

    printed_text = capsys.readouterr().out
    assert "seed_2 | 에피소드 65 | 목표 3" in printed_text
    assert "마지막 오차  7.25 cm" in printed_text
    assert printed_text.splitlines()[-1] == "  합계: 5cm를 넘게 남긴 목표 1개"
