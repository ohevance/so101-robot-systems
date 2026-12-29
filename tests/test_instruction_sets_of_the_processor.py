"""CPU의 명령어 집합과 MKL의 설정을 읽는 코드의 테스트."""

from pathlib import Path

import pytest
from instruction_sets_of_the_processor import (
    NAME_OF_THE_SETTING_OF_MKL,
    name_of_this_processor,
    setting_of_mkl,
    value_of_the_first_line_that_starts_with,
    which_instruction_sets_are_there,
    words_about_the_instruction_sets,
    words_about_the_instruction_sets_of_this_processor,
)

LINES_OF_A_PROCESSOR = [
    "processor\t: 0",
    "model name\t: Some Processor 1234",
    "flags\t\t: fpu sse4_1 sse4_2 avx fma avx2 avx_vnni",
    "model name\t: Another Processor",
]


def file_of_a_processor_in(folder: Path) -> Path:
    file_of_the_processors = folder / "cpuinfo"
    file_of_the_processors.write_text("\n".join(LINES_OF_A_PROCESSOR) + "\n", encoding="utf-8")
    return file_of_the_processors


def test_the_value_of_the_first_matching_line_is_read() -> None:
    assert value_of_the_first_line_that_starts_with("model name", LINES_OF_A_PROCESSOR) == "Some Processor 1234"


def test_a_line_that_is_not_there_gives_an_empty_text() -> None:
    assert value_of_the_first_line_that_starts_with("cache size", LINES_OF_A_PROCESSOR) == ""


def test_only_whole_names_of_the_flags_count() -> None:
    flags = value_of_the_first_line_that_starts_with("flags", LINES_OF_A_PROCESSOR)

    answers = dict(which_instruction_sets_are_there(flags))

    assert answers == {"sse4_2": True, "avx": True, "fma": True, "avx2": True, "avx512f": False}


def test_avx_vnni_alone_is_not_taken_for_avx() -> None:
    answers = dict(which_instruction_sets_are_there("fpu avx_vnni avx512_vnni"))

    assert answers["avx"] is False
    assert answers["avx512f"] is False


def test_the_words_say_which_are_there() -> None:
    words = words_about_the_instruction_sets([("avx2", True), ("avx512f", False)])

    assert words == "avx2 있음, avx512f 없음"


def test_the_name_and_the_instruction_sets_are_read_from_the_file(tmp_path: Path) -> None:
    file_of_the_processors = file_of_a_processor_in(tmp_path)

    assert name_of_this_processor(file_of_the_processors) == "Some Processor 1234"
    assert (
        words_about_the_instruction_sets_of_this_processor(file_of_the_processors)
        == "sse4_2 있음, avx 있음, fma 있음, avx2 있음, avx512f 없음"
    )


def test_a_computer_without_the_file_is_not_known(tmp_path: Path) -> None:
    file_that_is_not_there = tmp_path / "no_such_file"

    assert name_of_this_processor(file_that_is_not_there) == "알 수 없음"
    assert words_about_the_instruction_sets_of_this_processor(file_that_is_not_there) == "알 수 없음"


def test_the_setting_of_mkl_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NAME_OF_THE_SETTING_OF_MKL, "AVX2")

    assert setting_of_mkl() == "AVX2"


def test_the_setting_of_mkl_that_is_not_given_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NAME_OF_THE_SETTING_OF_MKL, raising=False)

    assert setting_of_mkl() == "주지 않음"
