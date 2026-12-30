"""Checks the Python and C++ files of this repository against the code rules that the other tools cannot check.

The rule sheet (docs/coding-rules.md) asks for code that is written out in full. ruff checks the form of names, type
annotations, boolean arguments, unnamed numbers in comparisons, complexity and one statement per line. The rules
below have no ruff check, so this script reads the syntax tree of every Python file and reports each place that breaks
one. The C++ files are read by cpp_code_rules.py for the rules that clang-tidy has no check for.

Usage: python3 tools/check_code_rules.py <folder> [<folder> ...]
Prints one line for every finding (file:line: rule) and ends with exit code 1 when there is a finding.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from cpp_code_rules import findings_in_cpp_source

SHORTEST_NAME_LENGTH = 3
SHORT_NAMES_ALLOWED = frozenset({"i", "j", "k", "id"})
NAME_FOR_A_VALUE_THAT_IS_NOT_USED = "_"
EXIT_CODE_WHEN_A_RULE_IS_BROKEN = 1
COMPREHENSION_TYPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LITERAL_TYPES = (ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Dict, ast.Set)
SUFFIX_OF_PYTHON = ".py"
SUFFIXES_OF_CPP = (".cpp", ".hpp", ".h")
# CMake puts what it builds and downloads into folders of this name.
FOLDER_OF_A_BUILD = "build"

RULE_CONDITIONAL_EXPRESSION = "conditional expression (write an if statement)"
RULE_ASSIGNMENT_EXPRESSION = "assignment inside an expression (write the assignment on its own line)"
RULE_LAMBDA = "lambda (write a function with a name)"
RULE_NESTED_COMPREHENSION = "comprehension with more than one loop (write the loops out)"
RULE_VALUE_FROM_OR = "'or' or 'and' that picks a value (write an if statement)"
RULE_SHORT_NAME = "name shorter than three characters"
RULE_WALL_CLOCK = "time.time() (use time.monotonic() to measure a span of time)"


def has_more_than_one_loop(comprehension: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> bool:
    if len(comprehension.generators) > 1:
        return True
    for inner_node in ast.walk(comprehension):
        if inner_node is not comprehension and isinstance(inner_node, COMPREHENSION_TYPES):
            return True
    return False


def picks_a_value(boolean_operation: ast.BoolOp) -> bool:
    """True for the form `value or default`: the last operand is a literal, so the result is not true or false."""
    last_operand = boolean_operation.values[-1]
    if isinstance(last_operand, ast.Constant) and isinstance(last_operand.value, bool):
        return False
    return isinstance(last_operand, LITERAL_TYPES)


def names_given_by(node: ast.AST) -> list[str]:
    """The names that this node introduces: a function, a class, an argument, an assigned variable, an alias."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return [node.id]
    if isinstance(node, ast.ExceptHandler) and node.name is not None:
        return [node.name]
    if isinstance(node, ast.alias) and node.asname is not None:
        return [node.asname]
    return []


def is_too_short(name: str) -> bool:
    if name == NAME_FOR_A_VALUE_THAT_IS_NOT_USED:
        return False
    if name in SHORT_NAMES_ALLOWED:
        return False
    return len(name) < SHORTEST_NAME_LENGTH


def reads_the_wall_clock(call: ast.Call) -> bool:
    function = call.func
    if not isinstance(function, ast.Attribute):
        return False
    if not isinstance(function.value, ast.Name):
        return False
    return function.value.id == "time" and function.attr == "time"


def rules_broken_by(node: ast.AST) -> list[str]:
    broken_rules = []
    if isinstance(node, ast.IfExp):
        broken_rules.append(RULE_CONDITIONAL_EXPRESSION)
    if isinstance(node, ast.NamedExpr):
        broken_rules.append(RULE_ASSIGNMENT_EXPRESSION)
    if isinstance(node, ast.Lambda):
        broken_rules.append(RULE_LAMBDA)
    if isinstance(node, COMPREHENSION_TYPES) and has_more_than_one_loop(node):
        broken_rules.append(RULE_NESTED_COMPREHENSION)
    if isinstance(node, ast.BoolOp) and picks_a_value(node):
        broken_rules.append(RULE_VALUE_FROM_OR)
    if isinstance(node, ast.Call) and reads_the_wall_clock(node):
        broken_rules.append(RULE_WALL_CLOCK)
    for name in names_given_by(node):
        if is_too_short(name):
            broken_rules.append(RULE_SHORT_NAME)
    return broken_rules


def findings_in_source(source: str, file_name: str) -> list[str]:
    """One line for every broken rule in one file, in the order of the lines of the file."""
    tree = ast.parse(source, filename=file_name)
    lines_and_rules = []
    for node in ast.walk(tree):
        line_number = getattr(node, "lineno", 0)
        for rule in rules_broken_by(node):
            lines_and_rules.append((line_number, rule))
    findings = []
    for line_number, rule in sorted(lines_and_rules):
        findings.append(f"{file_name}:{line_number}: {rule}")
    return findings


def files_to_check_under(folders: list[str]) -> list[Path]:
    """The Python and C++ files, without what was built or downloaded."""
    files: list[Path] = []
    for folder in folders:
        for file in sorted(Path(folder).rglob("*")):
            is_source = file.suffix == SUFFIX_OF_PYTHON or file.suffix in SUFFIXES_OF_CPP
            is_built = FOLDER_OF_A_BUILD in file.relative_to(folder).parts
            if is_source and not is_built:
                files.append(file)
    return files


def findings_in_folders(folders: list[str]) -> list[str]:
    findings = []
    for file in files_to_check_under(folders):
        source = file.read_text(encoding="utf-8")
        if file.suffix == SUFFIX_OF_PYTHON:
            findings.extend(findings_in_source(source, str(file)))
        else:
            findings.extend(findings_in_cpp_source(source, str(file)))
    return findings


def main() -> None:
    folders = sys.argv[1:]
    if len(folders) == 0:
        print("usage: python3 tools/check_code_rules.py <folder> [<folder> ...]")
        sys.exit(EXIT_CODE_WHEN_A_RULE_IS_BROKEN)
    findings = findings_in_folders(folders)
    for finding in findings:
        print(finding)
    print(f"code rules: {len(files_to_check_under(folders))} files, {len(findings)} findings")
    if len(findings) > 0:
        sys.exit(EXIT_CODE_WHEN_A_RULE_IS_BROKEN)


if __name__ == "__main__":
    main()
