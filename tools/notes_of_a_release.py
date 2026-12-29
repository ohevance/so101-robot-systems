"""변경 기록(CHANGELOG.md)에서 판마다의 글을 읽고, 맨 위 판이 pyproject.toml의 버전과 맞는지 본다.

릴리즈의 본문은 변경 기록에서 그 판의 절을 꺼내 쓴다. 같은 글을 두 곳에 따로 쓰지 않으려는 것이다. 바뀌는 것은 링크의
주소뿐이다. 변경 기록의 링크는 저장소 안의 상대 주소인데 릴리즈의 글은 저장소의 파일이 아니므로, 그 판의 태그에 있는
파일의 온전한 주소로 바꿔서 찍는다.

    python tools/notes_of_a_release.py 0.2.0     # 그 판의 글을 찍는다(gh release create 의 --notes-file 에 준다)
    python tools/notes_of_a_release.py           # 변경 기록이 지켜야 하는 것을 본다. 어긋난 것이 있으면 종료 코드 1

판의 제목 줄은 '## [0.2.0] - 2026-12-29' 꼴이고(Keep a Changelog의 꼴), 맨 위가 가장 새 판이다.
둘째 쓰임은 테스트(tests/test_notes_of_a_release.py)에도 들어 있어 CI가 PR마다 본다. 버전만 올리고 변경 기록을
쓰지 않은 PR은 그 테스트에서 걸린다.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import tomllib

FOLDER_OF_THE_REPOSITORY = Path(__file__).resolve().parent.parent
FILE_OF_THE_CHANGELOG = FOLDER_OF_THE_REPOSITORY / "CHANGELOG.md"
FILE_OF_THE_PROJECT = FOLDER_OF_THE_REPOSITORY / "pyproject.toml"
START_OF_THE_HEADING_OF_A_RELEASE = "## ["
HEADING_OF_A_RELEASE = re.compile(r"^## \[(?P<version>\d+\.\d+\.\d+)\] - (?P<date>\d{4}-\d{2}-\d{2})$")
ADDRESS_OF_THE_REPOSITORY = "https://github.com/ohevance/so101-robot-systems"
STARTS_OF_A_FULL_ADDRESS = ("https://", "http://")
START_OF_A_LINK_INTO_THE_CHANGELOG_ITSELF = "#"
TARGET_OF_A_LINK = re.compile(r"\]\((?P<target>[^)\s]+)\)")
EXIT_CODE_WHEN_SOMETHING_IS_WRONG = 1


@dataclass(frozen=True)
class ReleaseInTheChangelog:
    """변경 기록의 한 판: 버전, 낸 날(연-월-일), 그 절의 글."""

    version: str
    date: str
    notes: str


def numbers_of_a_version(version: str) -> tuple[int, int, int]:
    """'0.10.2'를 (0, 10, 2)로 바꾼다. 글자로 견주면 0.10.0이 0.9.0보다 작게 나오므로 숫자로 견준다."""
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def releases_in_the_changelog(text_of_the_changelog: str) -> list[ReleaseInTheChangelog]:
    """변경 기록의 글을 판으로 나눈다. 적힌 차례 그대로다. 첫 판의 제목 줄보다 앞의 글은 어느 판에도 들지 않는다.

    판의 제목 줄처럼 시작하는데 꼴이 틀린 줄을 만나면 ValueError를 낸다. 그런 줄을 지나치면 그 판이 앞 판의 글에
    섞여 들어가기 때문이다.
    """
    lines = text_of_the_changelog.splitlines()
    numbers_of_the_heading_lines = []
    for number_of_the_line, line in enumerate(lines):
        if line.startswith(START_OF_THE_HEADING_OF_A_RELEASE):
            numbers_of_the_heading_lines.append(number_of_the_line)
    numbers_of_the_lines_after_each_release = [*numbers_of_the_heading_lines[1:], len(lines)]

    releases = []
    for number_of_the_heading_line, number_of_the_line_after_the_release in zip(
        numbers_of_the_heading_lines, numbers_of_the_lines_after_each_release, strict=True
    ):
        heading = lines[number_of_the_heading_line]
        found = HEADING_OF_A_RELEASE.match(heading)
        if found is None:
            raise ValueError(f"판의 제목 줄의 꼴이 틀렸습니다('## [0.2.0] - 2026-12-29' 꼴이어야 합니다): {heading}")
        lines_of_the_notes = lines[number_of_the_heading_line + 1 : number_of_the_line_after_the_release]
        notes = "\n".join(lines_of_the_notes).strip()
        releases.append(ReleaseInTheChangelog(found.group("version"), found.group("date"), notes))
    return releases


def notes_of_the_release(version: str, releases: list[ReleaseInTheChangelog]) -> str:
    """그 버전의 판의 글. 그런 판이 없으면 빈 글."""
    for release in releases:
        if release.version == version:
            return release.notes
    return ""


def full_address_of(target: str, version: str) -> str:
    """변경 기록의 링크가 가리키는 것의 온전한 주소. 파일이면 그 판의 태그에 있는 파일이다. 온전한 주소면 그대로다."""
    if target.startswith(STARTS_OF_A_FULL_ADDRESS):
        return target
    path_in_the_repository = target
    if target.startswith(START_OF_A_LINK_INTO_THE_CHANGELOG_ITSELF):
        path_in_the_repository = FILE_OF_THE_CHANGELOG.name + target
    return f"{ADDRESS_OF_THE_REPOSITORY}/blob/v{version}/{path_in_the_repository}"


def notes_with_full_addresses(version: str, notes: str) -> str:
    """판의 글에서 링크의 주소만 온전한 주소로 바꾼 글. 나머지 글자는 그대로다."""
    parts = []
    end_of_the_last_target = 0
    for link in TARGET_OF_A_LINK.finditer(notes):
        parts.append(notes[end_of_the_last_target : link.start("target")])
        parts.append(full_address_of(link.group("target"), version))
        end_of_the_last_target = link.end("target")
    parts.append(notes[end_of_the_last_target:])
    return "".join(parts)


def version_of_the_project(text_of_the_project_file: str) -> str:
    """pyproject.toml의 [project] 표에 적힌 version."""
    return tomllib.loads(text_of_the_project_file)["project"]["version"]


def problems_of_the_changelog(releases: list[ReleaseInTheChangelog], version_in_the_project_file: str) -> list[str]:
    """변경 기록이 지켜야 하는 것 가운데 어긋난 것을 글로 모은다. 어긋난 것이 없으면 빈 목록이다.

    보는 것은 다섯 가지다. 판이 하나 이상 있다. 맨 위 판이 pyproject.toml의 버전과 같다. 아래로 갈수록 버전이
    작아진다. 아래로 갈수록 날짜가 같거나 앞선다. 글이 빈 판이 없다.
    날짜는 '연-월-일' 꼴의 글이어서 글자로 견줘도 날의 앞뒤와 같다.
    """
    if len(releases) == 0:
        return ["변경 기록에 판이 하나도 없습니다"]

    problems = []
    top_release = releases[0]
    if top_release.version != version_in_the_project_file:
        problems.append(
            f"변경 기록의 맨 위 판({top_release.version})이 "
            f"pyproject.toml의 버전({version_in_the_project_file})과 다릅니다"
        )
    for newer_release, older_release in zip(releases[:-1], releases[1:], strict=True):
        if numbers_of_a_version(newer_release.version) <= numbers_of_a_version(older_release.version):
            problems.append(f"{newer_release.version} 아래에 그보다 크거나 같은 판 {older_release.version}이 있습니다")
        if newer_release.date < older_release.date:
            problems.append(
                f"{newer_release.version}의 날짜({newer_release.date})가 그 아래 판 {older_release.version}의 "
                f"날짜({older_release.date})보다 앞섭니다"
            )
    for release in releases:
        if len(release.notes) == 0:
            problems.append(f"{release.version} 판의 글이 비어 있습니다")
    return problems


def print_the_notes_of_one_release(version: str, releases: list[ReleaseInTheChangelog]) -> None:
    notes = notes_of_the_release(version, releases)
    if len(notes) == 0:
        print(f"변경 기록에 {version} 판이 없습니다.", file=sys.stderr)
        sys.exit(EXIT_CODE_WHEN_SOMETHING_IS_WRONG)
    print(notes_with_full_addresses(version, notes))


def print_the_problems_of_the_changelog(releases: list[ReleaseInTheChangelog]) -> None:
    version_in_the_project_file = version_of_the_project(FILE_OF_THE_PROJECT.read_text(encoding="utf-8"))
    problems = problems_of_the_changelog(releases, version_in_the_project_file)
    for problem in problems:
        print(problem)
    if len(problems) > 0:
        sys.exit(EXIT_CODE_WHEN_SOMETHING_IS_WRONG)
    top_release = releases[0]
    print(
        f"변경 기록의 판 {len(releases)}개. 맨 위는 {top_release.version}({top_release.date})이고 "
        "pyproject.toml의 버전과 같습니다."
    )


def main() -> None:
    releases = releases_in_the_changelog(FILE_OF_THE_CHANGELOG.read_text(encoding="utf-8"))
    versions_asked_for = sys.argv[1:]
    if len(versions_asked_for) == 0:
        print_the_problems_of_the_changelog(releases)
        return
    print_the_notes_of_one_release(versions_asked_for[0], releases)


if __name__ == "__main__":
    main()
