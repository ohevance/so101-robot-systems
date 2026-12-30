"""The code rules for C++ that the compiler, clang-format and clang-tidy cannot check.

clang-tidy has no check that forbids every conditional operator, every macro or the wall clock, and it does not ask why
a check was silenced. This module reads the C++ files as text for those four. Comments and strings are blanked out
first, so a question mark inside a sentence is not taken for an operator. tools/check_code_rules.py calls it.
"""

from __future__ import annotations

import re

RULE_CONDITIONAL_OPERATOR = "conditional operator (write an if statement)"
RULE_MACRO = "macro (write a constant or a function)"
RULE_WALL_CLOCK = "system_clock (use steady_clock to measure a span of time)"
RULE_SILENCED_WITHOUT_A_REASON = "NOLINT without a check in parentheses and a comment above it that says why"

# One alternative for each part of a source that is not code. The order matters: a raw string may hold quotes.
# A quotation mark between two digits (1'000'000) separates digits and does not open a character.
NOT_CODE = re.compile(
    r'R"(?P<mark>[^()\\\s]*)\(.*?\)(?P=mark)"'
    r"|//[^\n]*"
    r"|/\*.*?\*/"
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9A-Za-z])'(?:\\.|[^'\\\n])+'",
    re.DOTALL,
)
MACRO = re.compile(r"^\s*#\s*define\b")
NAME_OF_THE_WALL_CLOCK = re.compile(r"\bsystem_clock\b")
SILENCED_CHECK = re.compile(r"\bNOLINT(?:NEXTLINE|BEGIN)?\b(?P<names>\([\w.,\- ]+\))?")
COMMENT_LINE = re.compile(r"^\s*//\s*(?!NOLINT)\S")


def with_everything_but_code_blanked_out(source: str) -> str:
    """The same source with spaces in place of comments and strings. The lines keep their numbers."""

    def spaces_for(found: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", found.group())

    return NOT_CODE.sub(spaces_for, source)


def rules_broken_by_a_line_of_code(code: str) -> list[str]:
    broken_rules = []
    if "?" in code:
        broken_rules.append(RULE_CONDITIONAL_OPERATOR)
    if MACRO.search(code) is not None:
        broken_rules.append(RULE_MACRO)
    if NAME_OF_THE_WALL_CLOCK.search(code) is not None:
        broken_rules.append(RULE_WALL_CLOCK)
    return broken_rules


def is_silenced_without_a_reason(line: str, line_above: str) -> bool:
    silenced_check = SILENCED_CHECK.search(line)
    if silenced_check is None:
        return False
    names_the_check = silenced_check.group("names") is not None
    has_a_reason_above = COMMENT_LINE.search(line_above) is not None
    return not names_the_check or not has_a_reason_above


def findings_in_cpp_source(source: str, file_name: str) -> list[str]:
    """One line for every broken rule in one file, in the order of the lines of the file."""
    findings = []
    lines = source.splitlines()
    lines_of_code = with_everything_but_code_blanked_out(source).splitlines()
    line_above = ""
    for line_number, (line, code) in enumerate(zip(lines, lines_of_code, strict=True), start=1):
        broken_rules = rules_broken_by_a_line_of_code(code)
        if is_silenced_without_a_reason(line, line_above):
            broken_rules.append(RULE_SILENCED_WITHOUT_A_REASON)
        for rule in broken_rules:
            findings.append(f"{file_name}:{line_number}: {rule}")
        line_above = line
    return findings
