"""회귀 시험에서 견준 것 하나의 결과와, 그 결과들을 표로 찍는 방법."""

from dataclasses import dataclass

WORD_WHEN_PASSED = "통과"
WORD_WHEN_FAILED = "달라짐"


@dataclass(frozen=True)
class ResultOfARegressionCheck:
    """견준 것 하나: 어느 묶음의 무엇을 봤고, 기준은 무엇이었고, 지금은 무엇이고, 통과했는가."""

    group: str
    subject: str
    baseline: str
    now: str
    has_passed: bool


def word_of_the_verdict(result: ResultOfARegressionCheck) -> str:
    if result.has_passed:
        return WORD_WHEN_PASSED
    return WORD_WHEN_FAILED


def lines_of_the_table_of(results: list[ResultOfARegressionCheck]) -> list[str]:
    """결과들을 사람이 읽는 줄들로 바꾼다. 한 줄이 견준 것 하나다."""
    lines = []
    for result in results:
        lines.append(
            f"[{word_of_the_verdict(result)}] {result.group} | {result.subject} | "
            f"기준: {result.baseline} | 지금: {result.now}"
        )
    return lines


def number_of_failures_in(results: list[ResultOfARegressionCheck]) -> int:
    number_of_failures = 0
    for result in results:
        if not result.has_passed:
            number_of_failures += 1
    return number_of_failures


def groups_that_failed_in(results: list[ResultOfARegressionCheck]) -> list[str]:
    """통과하지 못한 것이 하나라도 있는 묶음의 이름들. 처음 나온 순서대로다."""
    groups = []
    for result in results:
        if not result.has_passed and result.group not in groups:
            groups.append(result.group)
    return groups
