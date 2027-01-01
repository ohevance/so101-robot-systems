import csv
from pathlib import Path

from places_for_the_blocks import places_for, write_the_places


def test_the_places_take_turns() -> None:
    places = places_for(7)
    assert [place.number_of_the_place for place in places] == [1, 2, 3, 4, 5, 1, 2]


def test_no_two_blocks_lie_in_the_same_way() -> None:
    places = {(place.forward, place.left, place.turn) for place in places_for(10)}
    assert len(places) == 10


def test_the_table_has_three_numbers_on_each_line(tmp_path: Path) -> None:
    write_the_places(tmp_path / "places.csv", places_for(3))
    with (tmp_path / "places.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert float(rows[0]["forward"]) == places_for(3)[0].forward
    assert set(rows[0]) == {"forward", "left", "turn"}
