"""학습 묶음 여럿을 한 표에 놓는 도구의 테스트.

보는 파일: reinforcement_learning/table_of_the_four_trainings.py
"""

from pathlib import Path

import pytest
import table_of_the_four_trainings as table

HEAD_OF_THE_EVALUATION = (
    "number_of_the_episode,number_of_the_target,distance_at_the_end_cm,is_success,"
    "stayed_inside_for_the_last_second,largest_speed_of_a_joint_in_the_last_second_rad_per_s"
)
HEAD_OF_THE_TRAINING = "steps_done,mean_distance_of_the_evaluation_cm"


def write_a_seed(folder: Path, lines_of_the_evaluation: list[str], lines_of_the_training: list[str]) -> None:
    """시드 폴더 하나에 평가의 표와 학습의 표를 쓴다."""
    folder.mkdir(parents=True)
    text_of_the_evaluation = "\n".join([HEAD_OF_THE_EVALUATION, *lines_of_the_evaluation]) + "\n"
    (folder / "evaluation_of_the_reach_policy.csv").write_text(text_of_the_evaluation, encoding="utf-8")
    text_of_the_training = "\n".join([HEAD_OF_THE_TRAINING, *lines_of_the_training]) + "\n"
    (folder / "training_log.csv").write_text(text_of_the_training, encoding="utf-8")


def test_the_evaluation_gives_the_mean_error_and_the_counts(tmp_path: Path) -> None:
    lines = ["0,0,0.5,1,1,0.1", "0,1,2.5,0,0,1.5", "0,2,6.0,0,0,1.0"]
    write_a_seed(tmp_path / "seed_1", lines, ["100,"])

    mean_error, inside, stayed, moving, number_of_targets = table.facts_of_the_evaluation(tmp_path / "seed_1")

    assert mean_error == pytest.approx(3.0)
    assert inside == 1
    assert stayed == 1
    # 속도가 꼭 1.0인 목표는 움직인 것으로 세지 않는다(1.0을 넘어야 센다).
    assert moving == 1
    assert number_of_targets == 3


def test_the_training_gives_the_first_arrival_and_the_evaluations_after_it(tmp_path: Path) -> None:
    lines_of_the_training = ["100,", "200,9.0", "300,", "400,1.5", "500,1.4", "600,1.6", "700,"]
    write_a_seed(tmp_path / "seed_1", ["0,0,0.5,1,1,0.1"], lines_of_the_training)

    first_arrival, evaluations, evaluations_over, steps_done = table.facts_of_the_training(tmp_path / "seed_1")

    # 기준(1.5cm)과 같은 값은 기준 안이다. 처음 이른 평가는 그 뒤의 평가로 세지 않는다.
    assert first_arrival == 400
    assert evaluations == 2
    assert evaluations_over == 1
    assert steps_done == 700


def test_a_training_that_never_arrives_has_no_step_of_arrival(tmp_path: Path) -> None:
    write_a_seed(tmp_path / "seed_1", ["0,0,9.0,0,0,0.1"], ["100,9.0", "200,8.0"])

    first_arrival, evaluations, evaluations_over, steps_done = table.facts_of_the_training(tmp_path / "seed_1")

    assert first_arrival == 0
    assert evaluations == 0
    assert evaluations_over == 0
    assert steps_done == 200


def test_the_group_reads_the_seeds_in_the_order_of_their_names(tmp_path: Path) -> None:
    write_a_seed(tmp_path / "seed_2", ["0,0,2.0,0,0,0.1"], ["100,1.0"])
    write_a_seed(tmp_path / "seed_1", ["0,0,1.0,1,1,0.1"], ["100,1.0"])

    facts = table.facts_of_a_group(tmp_path)

    names = []
    for fact in facts:
        names.append(fact.name_of_the_seed)
    assert names == ["seed_1", "seed_2"]
    assert facts[0].mean_error_cm == pytest.approx(1.0)
    assert facts[1].targets_inside == 0


def test_the_printed_group_tells_the_median_and_the_seeds_that_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_a_seed(tmp_path / "seed_1", ["0,0,1.0,1,1,0.1"], ["100,1.0", "200,1.0"])
    write_a_seed(tmp_path / "seed_2", ["0,0,2.0,0,0,0.1"], ["100,9.0", "200,1.0", "300,2.0"])

    table.print_the_group("묶음", table.facts_of_a_group(tmp_path))

    printed = capsys.readouterr().out
    assert "평균 오차의 가운데값(범위): 1.50(1.00~2.00) cm" in printed
    assert "통과한 시드: 2개 가운데 1개" in printed
    assert "기준에 이른 뒤의 평가: 2번 가운데 1번이 기준을 다시 넘음" in printed
