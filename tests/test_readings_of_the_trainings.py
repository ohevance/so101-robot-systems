"""학습의 기록과 평가의 표를 읽는 스크립트들의 테스트.

보는 파일(reinforcement_learning/): count_the_excursions_of_the_error.py,
tell_the_misses_on_the_desk_from_the_others.py, how_often_chance_would_separate_them.py

셋 다 Python의 표준 라이브러리만 쓴다.
"""

from pathlib import Path

import count_the_excursions_of_the_error as excursions
import how_often_chance_would_separate_them as chance
import tell_the_misses_on_the_desk_from_the_others as misses


def rows_with_these_errors(errors_cm: list[float]) -> list[dict[str, str]]:
    """2,048스텝마다 한 줄인 학습의 표를 흉내 낸다. 오차와 스텝의 열만 있다."""
    rows = []
    for index, error_cm in enumerate(errors_cm):
        rows.append({"steps_done": str(2_048 * (index + 1)), excursions.COLUMN_OF_THE_ERROR: str(error_cm)})
    return rows


def test_a_large_error_before_the_first_small_one_is_not_an_excursion() -> None:
    assert excursions.excursions_in(rows_with_these_errors([18.0, 14.0, 12.0, 4.0, 3.0])) == []


def test_an_error_that_stays_between_the_two_limits_is_not_an_excursion() -> None:
    assert excursions.excursions_in(rows_with_these_errors([4.0, 9.0, 10.0, 4.0])) == []


def test_an_excursion_runs_from_the_first_large_error_to_the_last_row_before_the_return() -> None:
    found = excursions.excursions_in(rows_with_these_errors([4.0, 11.0, 20.0, 7.0, 5.0, 3.0]))
    assert len(found) == 1
    assert found[0].first_step == 2 * 2_048
    assert found[0].last_step == 4 * 2_048
    assert found[0].largest_error_cm == 20.0
    assert found[0].has_come_back


def test_an_excursion_at_the_end_of_the_training_has_not_come_back() -> None:
    found = excursions.excursions_in(rows_with_these_errors([4.0, 11.0, 4.0, 3.0, 12.0]))
    assert [excursion.has_come_back for excursion in found] == [True, False]


def test_equal_values_share_their_ranks() -> None:
    assert chance.ranks_of([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


def test_only_two_of_the_252_ways_separate_five_and_five_completely() -> None:
    small_values = [0.34, 0.36, 0.37, 0.39, 0.44]
    large_values = [0.66, 0.98, 1.19, 4.99, 7.94]
    assert chance.ways_to_share_the_names(small_values, large_values) == (252, 2)
    assert chance.ways_to_share_the_names(large_values, small_values) == (252, 2)


def test_every_way_separates_as_much_when_all_values_are_equal() -> None:
    assert chance.ways_to_share_the_names([1.0, 1.0], [1.0, 1.0]) == (6, 6)


def test_the_list_of_desk_contacts_and_the_table_number_the_targets_alike(tmp_path: Path) -> None:
    list_of_contacts = tmp_path / misses.NAME_OF_THE_LIST_OF_CONTACTS
    list_of_contacts.write_text(
        "[목표 300개]\n  책상에 1초 넘게 닿음: 에피소드 2, 목표 1 | 목표의 높이 11.0 cm | 닿은 스텝  50\n",
        encoding="utf-8",
    )
    table = tmp_path / misses.NAME_OF_THE_TABLE
    table.write_text(
        "number_of_the_episode,number_of_the_target,distance_at_the_end_cm\n2,0,15.075\n2,1,0.400\n",
        encoding="utf-8",
    )
    errors = misses.errors_of_the_targets(table)
    assert misses.targets_that_stayed_on_the_desk(list_of_contacts) == {(2, 1)}
    assert errors == {(2, 1): 15.075, (2, 2): 0.4}
