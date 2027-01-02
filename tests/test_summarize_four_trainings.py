"""학습 여러 묶음을 표 하나로 비교하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/summarize_four_trainings.py
"""

from pathlib import Path

import pytest
import summarize_four_trainings as table

EVALUATION_HEAD = (
    "episode_index,target_index,final_error_cm,is_success,has_stayed_inside,last_second_max_joint_speed_radps"
)
TRAINING_HEAD = "environment_steps,evaluation_mean_error_cm"


def write_seed(directory: Path, evaluation_lines: list[str], training_lines: list[str]) -> None:
    """시드 폴더 하나에 평가 표와 학습 기록 표를 쓴다."""
    directory.mkdir(parents=True)
    evaluation_text = "\n".join([EVALUATION_HEAD, *evaluation_lines]) + "\n"
    (directory / "evaluation_of_the_reach_policy.csv").write_text(evaluation_text, encoding="utf-8")
    training_text = "\n".join([TRAINING_HEAD, *training_lines]) + "\n"
    (directory / "training_log.csv").write_text(training_text, encoding="utf-8")


def test_evaluation_summary_has_mean_error_and_counts(tmp_path: Path) -> None:
    lines = ["0,0,0.5,1,1,0.1", "0,1,2.5,0,0,1.5", "0,2,6.0,0,0,1.0"]
    write_seed(tmp_path / "seed_1", lines, ["100,"])

    mean_error, success_count, stayed, moving, target_count = table.summarize_evaluation(tmp_path / "seed_1")

    assert mean_error == pytest.approx(3.0)
    assert success_count == 1
    assert stayed == 1
    # 속도가 정확히 1.0인 목표는 움직인 것으로 세지 않는다(1.0을 넘어야 센다).
    assert moving == 1
    assert target_count == 3


def test_training_summary_has_first_passing_step_and_later_evaluations(tmp_path: Path) -> None:
    training_lines = ["100,", "200,9.0", "300,", "400,1.5", "500,1.4", "600,1.6", "700,"]
    write_seed(tmp_path / "seed_1", ["0,0,0.5,1,1,0.1"], training_lines)

    first_arrival, evaluations, evaluations_over, completed_steps = table.summarize_training(tmp_path / "seed_1")

    # 합격 기준(1.5cm)과 같은 값은 통과다. 처음 통과한 평가는 그 뒤의 평가로 세지 않는다.
    assert first_arrival == 400
    assert evaluations == 2
    assert evaluations_over == 1
    assert completed_steps == 700


def test_training_that_never_passes_has_no_first_passing_step(tmp_path: Path) -> None:
    write_seed(tmp_path / "seed_1", ["0,0,9.0,0,0,0.1"], ["100,9.0", "200,8.0"])

    first_arrival, evaluations, evaluations_over, completed_steps = table.summarize_training(tmp_path / "seed_1")

    assert first_arrival == 0
    assert evaluations == 0
    assert evaluations_over == 0
    assert completed_steps == 200


def test_group_reads_seeds_in_name_order(tmp_path: Path) -> None:
    write_seed(tmp_path / "seed_2", ["0,0,2.0,0,0,0.1"], ["100,1.0"])
    write_seed(tmp_path / "seed_1", ["0,0,1.0,1,1,0.1"], ["100,1.0"])

    seed_summaries = table.summarize_group(tmp_path)

    names = []
    for seed_summary in seed_summaries:
        names.append(seed_summary.seed_name)
    assert names == ["seed_1", "seed_2"]
    assert seed_summaries[0].mean_error_cm == pytest.approx(1.0)
    assert seed_summaries[1].success_count == 0


def test_printed_group_shows_median_and_passing_seeds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_seed(tmp_path / "seed_1", ["0,0,1.0,1,1,0.1"], ["100,1.0", "200,1.0"])
    write_seed(tmp_path / "seed_2", ["0,0,2.0,0,0,0.1"], ["100,9.0", "200,1.0", "300,2.0"])

    table.print_group("묶음", table.summarize_group(tmp_path))

    printed_text = capsys.readouterr().out
    assert "평균 오차의 중앙값(범위): 1.50(1.00~2.00) cm" in printed_text
    assert "통과한 시드: 2개 가운데 1개" in printed_text
    assert "기준을 통과한 뒤의 평가: 2번 가운데 1번이 기준을 다시 넘음" in printed_text
