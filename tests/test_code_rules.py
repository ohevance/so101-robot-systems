"""The code rules that ruff cannot check: every rule catches its own bad sample, and this repository has no finding."""

from pathlib import Path

import check_code_rules
import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
FOLDERS_CHECKED = ["so101", "tests", "tools", "reinforcement_learning", "teleop_eval"]

BAD_SAMPLES = [
    (check_code_rules.RULE_CONDITIONAL_EXPRESSION, "label = 'on' if is_on else 'off'\n"),
    (check_code_rules.RULE_ASSIGNMENT_EXPRESSION, "if (count := len(items)) > 0:\n    print(count)\n"),
    (check_code_rules.RULE_LAMBDA, "ordered = sorted(items, key=lambda item: item.size)\n"),
    (check_code_rules.RULE_NESTED_COMPREHENSION, "cells = [cell for row in rows for cell in row]\n"),
    (check_code_rules.RULE_NESTED_COMPREHENSION, "table = [[float(cell) for cell in row] for row in rows]\n"),
    (check_code_rules.RULE_VALUE_FROM_OR, "name = given_name or 'none'\n"),
    (check_code_rules.RULE_SHORT_NAME, "for t in times:\n    print(t)\n"),
    (check_code_rules.RULE_WALL_CLOCK, "import time\n\nstarted = time.time()\n"),
]

SOURCE_WRITTEN_OUT_IN_FULL = """
import time


def label_of(*, is_on: bool) -> str:
    if is_on:
        return "on"
    return "off"


def both_hold(first_condition: bool, second_condition: bool) -> bool:
    return first_condition and second_condition


def seconds_since(started: float) -> float:
    return time.monotonic() - started


def cells_of(rows: list[list[float]]) -> list[float]:
    cells = []
    for row in rows:
        for cell in row:
            cells.append(cell)
    return cells
"""


@pytest.mark.parametrize(("rule", "bad_source"), BAD_SAMPLES)
def test_each_rule_catches_its_bad_sample(rule: str, bad_source: str) -> None:
    findings = check_code_rules.findings_in_source(bad_source, "sample.py")
    assert len(findings) == 1
    assert findings[0].endswith(rule)


def test_a_finding_names_the_file_and_the_line() -> None:
    findings = check_code_rules.findings_in_source("first = 1\nlabel = 'on' if first else 'off'\n", "sample.py")
    assert findings == [f"sample.py:2: {check_code_rules.RULE_CONDITIONAL_EXPRESSION}"]


def test_code_written_out_in_full_has_no_finding() -> None:
    assert check_code_rules.findings_in_source(SOURCE_WRITTEN_OUT_IN_FULL, "sample.py") == []


def test_loop_counters_and_id_may_be_short() -> None:
    source = "for i in range(3):\n    print(i)\nid = 7\n_ = id\n"
    assert check_code_rules.findings_in_source(source, "sample.py") == []


def test_or_between_two_conditions_is_not_a_finding() -> None:
    source = "is_empty = count == 0\nis_done = is_empty or count > limit\n"
    assert check_code_rules.findings_in_source(source, "sample.py") == []


def test_this_repository_has_no_finding() -> None:
    folders = [str(REPOSITORY / folder) for folder in FOLDERS_CHECKED]
    assert check_code_rules.findings_in_folders(folders) == []
