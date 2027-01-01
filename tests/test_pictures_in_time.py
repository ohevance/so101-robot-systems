"""두 카메라의 그림을 짝짓는 부분의 테스트."""

import pytest
from pictures_in_time import RecentPictures


@pytest.fixture
def tops() -> RecentPictures[str]:
    pictures: RecentPictures[str] = RecentPictures(most_kept=3, largest_difference_ns=50)
    for time_ns, name in [(100, "first"), (133, "second"), (166, "third")]:
        pictures.keep(time_ns, name)
    return pictures


@pytest.mark.parametrize(("time_ns", "nearest"), [(100, "first"), (117, "second"), (150, "third"), (180, "third")])
def test_the_nearest_picture_is_chosen(tops: RecentPictures[str], time_ns: int, nearest: str) -> None:
    assert tops.nearest_to(time_ns) == nearest


@pytest.mark.parametrize(("time_ns", "nearest"), [(216, "third"), (217, None)])
def test_a_picture_too_far_away_is_not_a_partner(tops: RecentPictures[str], time_ns: int, nearest: str | None) -> None:
    assert tops.nearest_to(time_ns) == nearest


def test_old_pictures_are_dropped(tops: RecentPictures[str]) -> None:
    tops.keep(200, "fourth")
    assert tops.nearest_to(100) == "second"
