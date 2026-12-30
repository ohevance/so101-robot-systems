"""The code rules for C++ that clang-tidy cannot check: every rule catches its bad sample, and only that."""

from pathlib import Path

import check_code_rules
import cpp_code_rules
import pytest

BAD_SAMPLES = [
    (cpp_code_rules.RULE_CONDITIONAL_OPERATOR, 'const char* label = is_on ? "on" : "off";\n'),
    (cpp_code_rules.RULE_MACRO, "#define LARGEST_NUMBER_OF_SLOTS 64\n"),
    (cpp_code_rules.RULE_WALL_CLOCK, "const auto start = std::chrono::system_clock::now();\n"),
    (cpp_code_rules.RULE_SILENCED_WITHOUT_A_REASON, "int* first = cells + 1;  // NOLINT(some-check)\n"),
    (
        cpp_code_rules.RULE_SILENCED_WITHOUT_A_REASON,
        "// The range was checked above.\nint* first = cells + 1;  // NOLINT\n",
    ),
    (cpp_code_rules.RULE_SILENCED_WITHOUT_A_REASON, "// NOLINTNEXTLINE(some-check)\nint* first = cells + 1;\n"),
]

SOURCES_WITHOUT_A_FINDING = [
    "// Is it borrowed? The reader says so.\nbool is_borrowed = true;\n",
    "/* Is it borrowed?\n   #define nothing */\nbool is_borrowed = true;\n",
    'const char* question = "is it \\"on\\"?";\n',
    "const char mark = '?';\nconst char quotation = '\\'';\n",
    'const char* pattern = R"(a "?" b)";\n',
    "constexpr int kPictures = 100'000;\nconstexpr int kMarks = 0xFFFF'FFFF;\nbool is_borrowed = true;\n",
    "#include <chrono>\nconst auto start = std::chrono::steady_clock::now();\n",
    "// The range was checked above.\nint* first = cells + 1;  // NOLINT(some-check)\n",
    "// The range was checked above.\n// NOLINTNEXTLINE(some-check, another-check)\nint* first = cells + 1;\n",
]


@pytest.mark.parametrize(("rule", "bad_source"), BAD_SAMPLES)
def test_each_rule_catches_its_bad_sample(rule: str, bad_source: str) -> None:
    findings = cpp_code_rules.findings_in_cpp_source(bad_source, "sample.cpp")
    assert len(findings) == 1
    assert findings[0].endswith(rule)


@pytest.mark.parametrize("source", SOURCES_WITHOUT_A_FINDING)
def test_comments_strings_and_reasons_are_not_findings(source: str) -> None:
    assert cpp_code_rules.findings_in_cpp_source(source, "sample.cpp") == []


def test_a_question_mark_after_a_number_with_separators_is_found() -> None:
    source = "const int limit = 1'000;\nconst int first = is_large ? 1'000 : 2'000;\n"
    findings = cpp_code_rules.findings_in_cpp_source(source, "sample.cpp")
    assert findings == [f"sample.cpp:2: {cpp_code_rules.RULE_CONDITIONAL_OPERATOR}"]


def test_the_checker_reads_cpp_files_but_not_what_was_built(tmp_path: Path) -> None:
    built = tmp_path / "ring" / "build"
    built.mkdir(parents=True)
    bad_source = "int first = is_on ? 1 : 2;\n"
    (tmp_path / "ring" / "slots.cpp").write_text(bad_source, encoding="utf-8")
    (tmp_path / "ring" / "slots.hpp").write_text(bad_source, encoding="utf-8")
    (built / "downloaded.cpp").write_text(bad_source, encoding="utf-8")
    findings = check_code_rules.findings_in_folders([str(tmp_path)])
    assert len(findings) == 2
