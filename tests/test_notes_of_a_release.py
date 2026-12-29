"""변경 기록에서 판의 글을 읽는 코드의 테스트. 저장소의 변경 기록이 pyproject.toml의 버전과 맞는지도 여기서 본다."""

import pytest
from notes_of_a_release import (
    FILE_OF_THE_CHANGELOG,
    FILE_OF_THE_PROJECT,
    ReleaseInTheChangelog,
    full_address_of,
    notes_of_the_release,
    notes_with_full_addresses,
    numbers_of_a_version,
    problems_of_the_changelog,
    releases_in_the_changelog,
    version_of_the_project,
)

TEXT_OF_A_CHANGELOG = "\n".join(
    [
        "# 변경 기록",
        "",
        "머리말이다.",
        "",
        "## [0.10.0] - 2027-01-05",
        "",
        "둘째 판의 글이다.",
        "",
        "### 더한 것",
        "",
        "- 하나",
        "",
        "## [0.9.0] - 2026-12-29",
        "",
        "첫 판의 글이다.",
        "",
    ]
)
NEWER_RELEASE = ReleaseInTheChangelog("0.10.0", "2027-01-05", "둘째 판의 글이다.")
OLDER_RELEASE = ReleaseInTheChangelog("0.9.0", "2026-12-29", "첫 판의 글이다.")


def test_the_releases_are_read_in_the_written_order() -> None:
    releases = releases_in_the_changelog(TEXT_OF_A_CHANGELOG)

    versions_and_dates = []
    for release in releases:
        versions_and_dates.append((release.version, release.date))
    assert versions_and_dates == [("0.10.0", "2027-01-05"), ("0.9.0", "2026-12-29")]


def test_the_notes_of_a_release_end_before_the_next_heading() -> None:
    releases = releases_in_the_changelog(TEXT_OF_A_CHANGELOG)

    assert notes_of_the_release("0.10.0", releases) == "둘째 판의 글이다.\n\n### 더한 것\n\n- 하나"


def test_the_notes_of_the_last_release_run_to_the_end_of_the_text() -> None:
    releases = releases_in_the_changelog(TEXT_OF_A_CHANGELOG)

    assert notes_of_the_release("0.9.0", releases) == "첫 판의 글이다."


def test_the_text_before_the_first_release_belongs_to_no_release() -> None:
    releases = releases_in_the_changelog(TEXT_OF_A_CHANGELOG)

    for release in releases:
        assert "머리말" not in release.notes, f"{release.version} 판의 글에 머리말이 들어갔습니다"


def test_a_release_that_is_not_there_gives_an_empty_text() -> None:
    releases = releases_in_the_changelog(TEXT_OF_A_CHANGELOG)

    assert notes_of_the_release("0.8.0", releases) == ""


def test_a_link_to_a_file_leads_to_the_file_at_the_tag_of_the_release() -> None:
    address = full_address_of("results/README.md#아래", "0.2.0")

    assert address == "https://github.com/ohevance/so101-robot-systems/blob/v0.2.0/results/README.md#아래"


def test_a_link_into_the_changelog_itself_leads_to_the_changelog_at_the_tag() -> None:
    address = full_address_of("#릴리즈", "0.2.0")

    assert address == "https://github.com/ohevance/so101-robot-systems/blob/v0.2.0/CHANGELOG.md#릴리즈"


def test_a_full_address_stays_as_it_is() -> None:
    assert full_address_of("https://semver.org/lang/ko/", "0.2.0") == "https://semver.org/lang/ko/"


def test_only_the_addresses_of_the_links_are_changed() -> None:
    notes = "앞 [글](README.md) 가운데 [밖](https://example.com/some) 끝(괄호)"

    changed_notes = notes_with_full_addresses("1.2.3", notes)

    address_of_the_file = "https://github.com/ohevance/so101-robot-systems/blob/v1.2.3/README.md"
    assert changed_notes == f"앞 [글]({address_of_the_file}) 가운데 [밖](https://example.com/some) 끝(괄호)"


def test_a_heading_with_three_numbers_is_accepted() -> None:
    releases = releases_in_the_changelog("## [1.2.3] - 2027-02-03\n\n글\n")

    assert releases == [ReleaseInTheChangelog("1.2.3", "2027-02-03", "글")]


def test_a_heading_with_two_numbers_is_refused() -> None:
    with pytest.raises(ValueError, match="꼴이 틀렸습니다"):
        releases_in_the_changelog("## [1.2] - 2027-02-03\n\n글\n")


def test_a_heading_without_a_date_is_refused() -> None:
    with pytest.raises(ValueError, match="꼴이 틀렸습니다"):
        releases_in_the_changelog("## [1.2.3]\n\n글\n")


def test_versions_are_compared_as_numbers_and_not_as_letters() -> None:
    assert numbers_of_a_version("0.10.0") > numbers_of_a_version("0.9.0")
    assert "0.10.0" < "0.9.0", "글자로 견주면 거꾸로 나온다는 것이 이 테스트의 전제입니다"


def test_the_version_of_the_project_is_read_from_its_table() -> None:
    text_of_a_project_file = '[build-system]\nrequires = []\n\n[project]\nname = "something"\nversion = "1.2.3"\n'

    assert version_of_the_project(text_of_a_project_file) == "1.2.3"


def test_a_right_changelog_has_no_problems() -> None:
    assert problems_of_the_changelog([NEWER_RELEASE, OLDER_RELEASE], "0.10.0") == []


def test_a_changelog_without_releases_is_a_problem() -> None:
    problems = problems_of_the_changelog([], "0.10.0")

    assert problems == ["변경 기록에 판이 하나도 없습니다"]


def test_a_top_release_that_differs_from_the_version_of_the_project_is_a_problem() -> None:
    problems = problems_of_the_changelog([NEWER_RELEASE, OLDER_RELEASE], "0.11.0")

    assert problems == ["변경 기록의 맨 위 판(0.10.0)이 pyproject.toml의 버전(0.11.0)과 다릅니다"]


def test_a_larger_version_below_a_smaller_one_is_a_problem() -> None:
    smaller_release_with_the_later_date = ReleaseInTheChangelog("0.9.0", "2027-01-05", "글")
    larger_release_with_the_earlier_date = ReleaseInTheChangelog("0.10.0", "2026-12-29", "글")

    releases_in_the_wrong_order = [smaller_release_with_the_later_date, larger_release_with_the_earlier_date]

    problems = problems_of_the_changelog(releases_in_the_wrong_order, "0.9.0")

    assert problems == ["0.9.0 아래에 그보다 크거나 같은 판 0.10.0이 있습니다"]


def test_the_same_version_twice_is_a_problem() -> None:
    problems = problems_of_the_changelog([NEWER_RELEASE, NEWER_RELEASE], "0.10.0")

    assert problems == ["0.10.0 아래에 그보다 크거나 같은 판 0.10.0이 있습니다"]


def test_a_later_date_below_an_earlier_one_is_a_problem() -> None:
    newer_release_with_the_earlier_date = ReleaseInTheChangelog("0.10.0", "2026-12-28", "글")

    problems = problems_of_the_changelog([newer_release_with_the_earlier_date, OLDER_RELEASE], "0.10.0")

    assert problems == ["0.10.0의 날짜(2026-12-28)가 그 아래 판 0.9.0의 날짜(2026-12-29)보다 앞섭니다"]


def test_two_releases_on_the_same_day_are_not_a_problem() -> None:
    newer_release_on_the_same_day = ReleaseInTheChangelog("0.10.0", "2026-12-29", "글")

    assert problems_of_the_changelog([newer_release_on_the_same_day, OLDER_RELEASE], "0.10.0") == []


def test_a_release_without_notes_is_a_problem() -> None:
    release_without_notes = ReleaseInTheChangelog("0.10.0", "2027-01-05", "")

    problems = problems_of_the_changelog([release_without_notes, OLDER_RELEASE], "0.10.0")

    assert problems == ["0.10.0 판의 글이 비어 있습니다"]


def test_the_changelog_of_this_repository_fits_the_version_of_the_project() -> None:
    releases = releases_in_the_changelog(FILE_OF_THE_CHANGELOG.read_text(encoding="utf-8"))
    version_in_the_project_file = version_of_the_project(FILE_OF_THE_PROJECT.read_text(encoding="utf-8"))

    assert problems_of_the_changelog(releases, version_in_the_project_file) == []
