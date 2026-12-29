"""이 PC의 CPU가 가진 명령어 집합과, MKL에 준 설정을 읽는다.

저장된 정책의 평가는 CPU의 명령어 집합에 따라 마지막 자리가 달라진다. 정책의 신경망을 계산하는 torch 안의 MKL(행렬
곱을 계산하는 라이브러리)이 CPU가 가진 것 가운데 가장 넓은 명령어 집합에 맞는 코드를 고르기 때문이다. 회귀 시험의
화면에 이것을 함께 찍어, 두 PC의 수가 다를 때 까닭을 볼 수 있게 한다.

MKL_ENABLE_INSTRUCTIONS=AVX2 처럼 환경 변수를 주고 실행하면 MKL이 쓰는 명령어 집합을 그 아래로 묶을 수 있다.

읽는 곳은 리눅스의 /proc/cpuinfo다. 그 파일이 없는 곳에서는 '알 수 없음'을 돌려준다.
"""

import os
from pathlib import Path

FILE_OF_THE_PROCESSORS = Path("/proc/cpuinfo")
START_OF_THE_LINE_OF_THE_NAME = "model name"
START_OF_THE_LINE_OF_THE_FLAGS = "flags"
INSTRUCTION_SETS_TO_LOOK_FOR = ("sse4_2", "avx", "fma", "avx2", "avx512f")
NAME_OF_THE_SETTING_OF_MKL = "MKL_ENABLE_INSTRUCTIONS"
WORD_WHEN_THE_SETTING_IS_NOT_GIVEN = "주지 않음"
WORD_WHEN_IT_IS_NOT_KNOWN = "알 수 없음"
WORD_WHEN_IT_IS_THERE = "있음"
WORD_WHEN_IT_IS_NOT_THERE = "없음"


def value_of_the_first_line_that_starts_with(start_of_the_line: str, lines: list[str]) -> str:
    """'이름 : 값' 꼴의 줄들 가운데 이름이 주어진 글로 시작하는 첫 줄의 값. 그런 줄이 없으면 빈 글."""
    for line in lines:
        if line.startswith(start_of_the_line) and ":" in line:
            return line.split(":", maxsplit=1)[1].strip()
    return ""


def which_instruction_sets_are_there(flags_of_the_processor: str) -> list[tuple[str, bool]]:
    """찾아볼 명령어 집합마다, CPU의 flags 줄에 그 이름이 낱말로 있는지."""
    names_in_the_flags = set(flags_of_the_processor.split())
    answers = []
    for instruction_set in INSTRUCTION_SETS_TO_LOOK_FOR:
        answers.append((instruction_set, instruction_set in names_in_the_flags))
    return answers


def words_about_the_instruction_sets(answers: list[tuple[str, bool]]) -> str:
    """'avx2 있음, avx512f 없음' 꼴의 글."""
    words = []
    for instruction_set, is_there in answers:
        if is_there:
            words.append(f"{instruction_set} {WORD_WHEN_IT_IS_THERE}")
        else:
            words.append(f"{instruction_set} {WORD_WHEN_IT_IS_NOT_THERE}")
    return ", ".join(words)


def lines_about_the_processors(file_of_the_processors: Path = FILE_OF_THE_PROCESSORS) -> list[str]:
    """CPU를 적은 파일의 줄들. 파일이 없으면 빈 목록."""
    if not file_of_the_processors.is_file():
        return []
    return file_of_the_processors.read_text(encoding="utf-8", errors="replace").splitlines()


def name_of_this_processor(file_of_the_processors: Path = FILE_OF_THE_PROCESSORS) -> str:
    """이 PC의 CPU 이름. 읽을 수 없으면 '알 수 없음'."""
    name = value_of_the_first_line_that_starts_with(
        START_OF_THE_LINE_OF_THE_NAME, lines_about_the_processors(file_of_the_processors)
    )
    if name == "":
        return WORD_WHEN_IT_IS_NOT_KNOWN
    return name


def words_about_the_instruction_sets_of_this_processor(file_of_the_processors: Path = FILE_OF_THE_PROCESSORS) -> str:
    """이 PC의 CPU가 가진 명령어 집합을 적은 글. 읽을 수 없으면 '알 수 없음'."""
    flags = value_of_the_first_line_that_starts_with(
        START_OF_THE_LINE_OF_THE_FLAGS, lines_about_the_processors(file_of_the_processors)
    )
    if flags == "":
        return WORD_WHEN_IT_IS_NOT_KNOWN
    return words_about_the_instruction_sets(which_instruction_sets_are_there(flags))


def setting_of_mkl() -> str:
    """MKL이 쓰는 명령어 집합을 묶는 환경 변수의 값. 주지 않았으면 '주지 않음'."""
    return os.environ.get(NAME_OF_THE_SETTING_OF_MKL, WORD_WHEN_THE_SETTING_IS_NOT_GIVEN)
