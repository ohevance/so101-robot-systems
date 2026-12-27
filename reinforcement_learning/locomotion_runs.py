"""Isaac Lab으로 돌린 보행 학습의 기록(실행 폴더)을 읽는다: 설정, 반복마다의 값, 점수, 판정.

실행 하나는 폴더 셋이다.
  <이름>_train                   학습. console.txt에 반복마다의 값이, params/에 설정이 있다
  <이름>_score_without_pushes    점수. 환경 1,024개에서 에피소드 하나씩 돌린 결과. 밀지 않는다
  <이름>_score_with_pushes       점수. 무작위로 민다

판정: 밀지 않는 점수에서 넘어져 끝난 비율이 5% 이하이고, 선속도 오차의 마지막 50번의 평균이 0.25m/s 이하이면
걷는다고 적는다.
제자리에 서 있기만 하면 선속도 오차가 0.75m/s쯤 된다. 0.25는 그 3분의 1이다.
"""

import re
from dataclasses import dataclass
from pathlib import Path

NAME_OF_THE_CONSOLE_FILE = "console.txt"
END_OF_THE_NAME_OF_A_TRAINING = "_train"
ITERATIONS_AT_THE_END = 50
MOST_PERCENT_OF_FALLS = 5.0
MOST_VELOCITY_ERROR = 0.25
VELOCITY_ERROR_WHEN_STANDING_STILL = 0.75
NAME_OF_THE_ENDING_BY_A_FALL = "base_contact"
NAME_OF_THE_VELOCITY_ERROR = "Metrics/base_velocity/error_vel_xy"
NAME_OF_THE_SUCCESS_RATE = "Metrics/success_rate"
NAME_OF_THE_FALLS_IN_TRAINING = "Episode_Termination/base_contact"
PARTS_FOR_EACH_ITERATION = 3

PATTERN_OF_THE_COLOR_CODES = re.compile(r"\x1b\[[0-9;]*m")
PATTERN_OF_THE_START_OF_AN_ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
PATTERN_OF_ONE_VALUE = re.compile(r"\s*([A-Za-z_0-9/ ]+?):\s*(-?[0-9.]+(?:e[-+]?[0-9]+)?)s?\s*$")
PATTERN_OF_THE_EPISODES = re.compile(r"\d+ episodes, mean reward")
PATTERN_OF_A_FALL = re.compile(r"\[INFO\]:\s+" + NAME_OF_THE_ENDING_BY_A_FALL + r": ([0-9.]+)%")
PATTERN_OF_THE_TASK = re.compile(r"--task (\S+)")
PATTERN_OF_THE_SEED = re.compile(r"^seed: (\d+)$", re.MULTILINE)
PATTERN_OF_THE_ITERATIONS = re.compile(r"^max_iterations: (\d+)$", re.MULTILINE)
PATTERN_OF_THE_HEIGHT_REWARD = re.compile(r"^  base_height_l2:\n((?:    .*\n)+)", re.MULTILINE)
PATTERN_OF_THE_TARGET_HEIGHT = re.compile(r"^      target_height: (.+)$", re.MULTILINE)
PATTERN_OF_THE_WEIGHT = re.compile(r"^    weight: (.+)$", re.MULTILINE)
WORD_FOR_A_MISSING_VALUE = "none"


@dataclass(frozen=True)
class LocomotionRun:
    """학습 하나와 그 정책의 점수. 읽지 못한 값은 None이다."""

    name: str
    task: str
    seed: str
    iterations: str
    target_height: str
    weight_of_the_height: str
    falls_without_pushes: float | None
    falls_with_pushes: float | None
    velocity_error: float | None
    success_rate: float | None
    walks: str


def text_of_the_console(folder_of_the_run: Path) -> str:
    """실행의 console.txt를 색을 바꾸는 부호 없이 돌려준다."""
    text = (folder_of_the_run / NAME_OF_THE_CONSOLE_FILE).read_text(encoding="utf-8", errors="replace")
    return PATTERN_OF_THE_COLOR_CODES.sub("", text)


def values_of_each_iteration(folder_of_the_run: Path) -> dict[int, dict[str, float]]:
    """학습 실행의 기록에서 반복 번호마다 {이름: 값}을 돌려준다."""
    parts = PATTERN_OF_THE_START_OF_AN_ITERATION.split(text_of_the_console(folder_of_the_run))
    values_of_the_iterations = {}
    # split은 [앞의 글, 반복 번호, 전체 반복 수, 그 반복의 글, 반복 번호, ...]를 돌려준다.
    for index in range(1, len(parts) - 2, PARTS_FOR_EACH_ITERATION):
        values = {}
        for line in parts[index + 2].splitlines():
            found = PATTERN_OF_ONE_VALUE.match(line)
            if found is not None:
                values[found.group(1).strip()] = float(found.group(2))
        values_of_the_iterations[int(parts[index])] = values
    return values_of_the_iterations


def curve_of(values_of_the_iterations: dict[int, dict[str, float]], name: str) -> tuple[list[int], list[float]]:
    """그 이름의 값이 있는 반복의 번호들과 그 값들."""
    iterations = []
    values = []
    for iteration in sorted(values_of_the_iterations):
        if name in values_of_the_iterations[iteration]:
            iterations.append(iteration)
            values.append(values_of_the_iterations[iteration][name])
    return iterations, values


def mean_at_the_end(values_of_the_iterations: dict[int, dict[str, float]], name: str) -> float | None:
    """그 이름의 값의 마지막 50번의 평균. 값이 하나도 없으면 None."""
    _, values = curve_of(values_of_the_iterations, name)
    last_values = values[-ITERATIONS_AT_THE_END:]
    if len(last_values) == 0:
        return None
    return sum(last_values) / len(last_values)


def percent_of_falls(folder_of_the_score: Path) -> float | None:
    """점수 실행에서 넘어져 끝난 에피소드의 백분율. 점수가 없으면 None, 넘어진 에피소드가 없으면 0."""
    if not (folder_of_the_score / NAME_OF_THE_CONSOLE_FILE).is_file():
        return None
    text = text_of_the_console(folder_of_the_score)
    if PATTERN_OF_THE_EPISODES.search(text) is None:
        return None
    fall = PATTERN_OF_A_FALL.search(text)
    if fall is None:
        return 0.0
    return float(fall.group(1))


def first_group(pattern: re.Pattern[str], text: str) -> str:
    """무늬에 맞는 첫 자리의 괄호 안 글. 없으면 none."""
    found = pattern.search(text)
    if found is None:
        return WORD_FOR_A_MISSING_VALUE
    return found.group(1)


def judgment_of(falls_without_pushes: float | None, velocity_error: float | None) -> str:
    """두 조건으로 걷는지를 적는다. 하나라도 읽지 못했으면 unknown."""
    if falls_without_pushes is None or velocity_error is None:
        return "unknown"
    if falls_without_pushes <= MOST_PERCENT_OF_FALLS and velocity_error <= MOST_VELOCITY_ERROR:
        return "yes"
    return "no"


def read_the_run(folder_of_the_runs: Path, name: str) -> LocomotionRun:
    folder_of_the_training = folder_of_the_runs / (name + END_OF_THE_NAME_OF_A_TRAINING)
    text_of_the_agent = (folder_of_the_training / "params" / "agent.yaml").read_text(encoding="utf-8")
    text_of_the_environment = (folder_of_the_training / "params" / "env.yaml").read_text(encoding="utf-8")
    text_of_the_height_reward = first_group(PATTERN_OF_THE_HEIGHT_REWARD, text_of_the_environment)
    command = (folder_of_the_training / "command.txt").read_text(encoding="utf-8")
    values = values_of_each_iteration(folder_of_the_training)
    falls_without_pushes = percent_of_falls(folder_of_the_runs / f"{name}_score_without_pushes")
    velocity_error = mean_at_the_end(values, NAME_OF_THE_VELOCITY_ERROR)
    return LocomotionRun(
        name=name,
        task=first_group(PATTERN_OF_THE_TASK, command),
        seed=first_group(PATTERN_OF_THE_SEED, text_of_the_agent),
        iterations=first_group(PATTERN_OF_THE_ITERATIONS, text_of_the_agent),
        target_height=first_group(PATTERN_OF_THE_TARGET_HEIGHT, text_of_the_height_reward),
        weight_of_the_height=first_group(PATTERN_OF_THE_WEIGHT, text_of_the_height_reward),
        falls_without_pushes=falls_without_pushes,
        falls_with_pushes=percent_of_falls(folder_of_the_runs / f"{name}_score_with_pushes"),
        velocity_error=velocity_error,
        success_rate=mean_at_the_end(values, NAME_OF_THE_SUCCESS_RATE),
        walks=judgment_of(falls_without_pushes, velocity_error),
    )


def names_of_the_trainings(folder_of_the_runs: Path) -> list[str]:
    """학습 폴더(<이름>_train)의 이름들. 뒤의 _train은 뺀다."""
    names = []
    for folder in sorted(folder_of_the_runs.glob("*" + END_OF_THE_NAME_OF_A_TRAINING)):
        names.append(folder.name.removesuffix(END_OF_THE_NAME_OF_A_TRAINING))
    return names
