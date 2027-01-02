"""학습 기록 표와 평가 표를 읽는 스크립트들의 테스트.

테스트하는 파일(reinforcement_learning/): count_error_excursions.py,
classify_large_misses.py, estimate_chance_separation.py

3개 모두 Python의 표준 라이브러리만 쓴다.
"""

from pathlib import Path

import classify_large_misses as large_misses
import count_error_excursions as excursions
import estimate_chance_separation as chance


def make_rows_with_errors(errors_cm: list[float]) -> list[dict[str, str]]:
    """2,048스텝마다 한 줄인 학습 기록 표를 본떠 만든다. 오차와 스텝의 열만 있다."""
    rows = []
    for index, error_cm in enumerate(errors_cm):
        rows.append({"environment_steps": str(2_048 * (index + 1)), excursions.ERROR_COLUMN: str(error_cm)})
    return rows


def test_large_error_before_learning_is_not_an_excursion() -> None:
    assert excursions.find_excursions(make_rows_with_errors([18.0, 14.0, 12.0, 4.0, 3.0])) == []


def test_error_between_thresholds_is_not_an_excursion() -> None:
    assert excursions.find_excursions(make_rows_with_errors([4.0, 9.0, 10.0, 4.0])) == []


def test_excursion_covers_rows_from_large_error_until_recovery() -> None:
    found = excursions.find_excursions(make_rows_with_errors([4.0, 11.0, 20.0, 7.0, 5.0, 3.0]))
    assert len(found) == 1
    assert found[0].first_step == 2 * 2_048
    assert found[0].last_step == 4 * 2_048
    assert found[0].max_error_cm == 20.0
    assert found[0].has_recovered


def test_excursion_at_training_end_is_not_recovered() -> None:
    found = excursions.find_excursions(make_rows_with_errors([4.0, 11.0, 4.0, 3.0, 12.0]))
    assert [excursion.has_recovered for excursion in found] == [True, False]


def test_equal_values_share_ranks() -> None:
    assert chance.compute_ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


def test_only_two_of_252_splits_separate_completely() -> None:
    small_values = [0.34, 0.36, 0.37, 0.39, 0.44]
    large_values = [0.66, 0.98, 1.19, 4.99, 7.94]
    assert chance.count_label_splits(small_values, large_values) == (252, 2)
    assert chance.count_label_splits(large_values, small_values) == (252, 2)


def test_equal_values_give_probability_one() -> None:
    assert chance.count_label_splits([1.0, 1.0], [1.0, 1.0]) == (6, 6)


def test_contact_list_and_table_use_same_target_numbers(tmp_path: Path) -> None:
    contact_list = tmp_path / large_misses.CONTACT_LIST_NAME
    contact_list.write_text(
        "[목표 300개]\n  책상에 1초 넘게 닿음: 에피소드 2, 목표 1 | 목표의 높이 11.0 cm | 닿은 스텝  50\n",
        encoding="utf-8",
    )
    table = tmp_path / large_misses.TABLE_NAME
    table.write_text(
        "episode_index,target_index,final_error_cm\n2,0,15.075\n2,1,0.400\n",
        encoding="utf-8",
    )
    errors_cm = large_misses.read_target_errors(table)
    assert large_misses.read_desk_contact_targets(contact_list) == {(2, 1)}
    assert errors_cm == {(2, 1): 15.075, (2, 2): 0.4}
