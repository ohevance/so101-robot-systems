"""Isaac Lab에서 실행한 보행 학습의 기록(실행 폴더)을 읽는다: 설정, 반복마다의 값, 평가 결과, 판정.

학습 하나의 기록은 폴더 3개다.
  <이름>_train                   학습. console.txt에 반복마다의 값이, params/에 설정이 있다
  <이름>_score_without_pushes    평가. 환경 1,024개에서 에피소드를 하나씩 실행한 결과. 밀지 않는다
  <이름>_score_with_pushes       평가. 무작위로 민다

판정: 밀지 않고 평가했을 때 넘어져서 끝난 비율이 5% 이하이고, 명령한 속도와 실제 속도의 차이(마지막 50번의 평균)가
0.25m/s 이하이면 걷는 것으로 판정한다. 제자리에 서 있기만 하면 그 차이가 약 0.75m/s다. 0.25는 그 3분의 1이다.
"""

import re
from dataclasses import dataclass
from pathlib import Path

CONSOLE_FILE_NAME = "console.txt"
TRAINING_DIRECTORY_SUFFIX = "_train"
FINAL_ITERATION_COUNT = 50
MAX_FALL_RATE_PERCENT = 5.0
MAX_VELOCITY_ERROR_MPS = 0.25
STANDING_VELOCITY_ERROR_MPS = 0.75
FALL_TERMINATION_NAME = "base_contact"
VELOCITY_ERROR_METRIC = "Metrics/base_velocity/error_vel_xy"
SUCCESS_RATE_METRIC = "Metrics/success_rate"
TRAINING_FALL_METRIC = "Episode_Termination/base_contact"
PARTS_PER_ITERATION = 3

COLOR_CODE_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
ITERATION_START_PATTERN = re.compile(r"Learning iteration (\d+)/(\d+)")
VALUE_PATTERN = re.compile(r"\s*([A-Za-z_0-9/ ]+?):\s*(-?[0-9.]+(?:e[-+]?[0-9]+)?)s?\s*$")
EPISODES_PATTERN = re.compile(r"\d+ episodes, mean reward")
FALL_PATTERN = re.compile(r"\[INFO\]:\s+" + FALL_TERMINATION_NAME + r": ([0-9.]+)%")
TASK_PATTERN = re.compile(r"--task (\S+)")
SEED_PATTERN = re.compile(r"^seed: (\d+)$", re.MULTILINE)
MAX_ITERATIONS_PATTERN = re.compile(r"^max_iterations: (\d+)$", re.MULTILINE)
HEIGHT_REWARD_PATTERN = re.compile(r"^  base_height_l2:\n((?:    .*\n)+)", re.MULTILINE)
TARGET_HEIGHT_PATTERN = re.compile(r"^      target_height: (.+)$", re.MULTILINE)
WEIGHT_PATTERN = re.compile(r"^    weight: (.+)$", re.MULTILINE)
MISSING_VALUE_TEXT = "none"


@dataclass(frozen=True)
class LocomotionRun:
    """학습 하나와 그 정책의 평가 결과. 읽지 못한 값은 None이다."""

    name: str
    task: str
    seed: str
    iterations: str
    target_height: str
    height_reward_weight: str
    fall_rate_without_pushes_percent: float | None
    fall_rate_with_pushes_percent: float | None
    velocity_error_mps: float | None
    success_rate: float | None
    walking_verdict: str


def read_console_text(run_directory: Path) -> str:
    """console.txt를 읽는다. 글자의 색을 바꾸는 코드는 뺀다."""
    text = (run_directory / CONSOLE_FILE_NAME).read_text(encoding="utf-8", errors="replace")
    return COLOR_CODE_PATTERN.sub("", text)


def parse_iteration_values(run_directory: Path) -> dict[int, dict[str, float]]:
    """학습 기록에서 반복 번호마다 {이름: 값}을 읽는다."""
    parts = ITERATION_START_PATTERN.split(read_console_text(run_directory))
    values_by_iteration = {}
    # split의 결과는 [앞의 글, 반복 번호, 전체 반복 수, 그 반복의 글, 반복 번호, ...]의 순서다.
    for part_index in range(1, len(parts) - 2, PARTS_PER_ITERATION):
        values = {}
        for line in parts[part_index + 2].splitlines():
            found = VALUE_PATTERN.match(line)
            if found is not None:
                values[found.group(1).strip()] = float(found.group(2))
        values_by_iteration[int(parts[part_index])] = values
    return values_by_iteration


def get_metric_curve(values_by_iteration: dict[int, dict[str, float]], name: str) -> tuple[list[int], list[float]]:
    """주어진 이름의 값이 있는 반복의 번호들과 그 값들을 찾는다."""
    iterations = []
    values = []
    for iteration in sorted(values_by_iteration):
        if name in values_by_iteration[iteration]:
            iterations.append(iteration)
            values.append(values_by_iteration[iteration][name])
    return iterations, values


def compute_final_mean(values_by_iteration: dict[int, dict[str, float]], name: str) -> float | None:
    """주어진 이름의 값에서 마지막 50번의 평균을 계산한다. 값이 하나도 없으면 None이다."""
    _, values = get_metric_curve(values_by_iteration, name)
    last_values = values[-FINAL_ITERATION_COUNT:]
    if len(last_values) == 0:
        return None
    return sum(last_values) / len(last_values)


def read_fall_rate_percent(score_directory: Path) -> float | None:
    """평가에서 넘어져서 끝난 에피소드의 비율(%)을 읽는다. 평가 결과가 없으면 None, 넘어진 에피소드가 없으면 0이다."""
    if not (score_directory / CONSOLE_FILE_NAME).is_file():
        return None
    text = read_console_text(score_directory)
    if EPISODES_PATTERN.search(text) is None:
        return None
    fall_match = FALL_PATTERN.search(text)
    if fall_match is None:
        return 0.0
    return float(fall_match.group(1))


def find_first_group(pattern: re.Pattern[str], text: str) -> str:
    """정규식에 맞는 첫 부분에서 괄호 안의 글을 찾는다. 없으면 none이다."""
    found = pattern.search(text)
    if found is None:
        return MISSING_VALUE_TEXT
    return found.group(1)


def judge_walking(fall_rate_without_pushes_percent: float | None, velocity_error_mps: float | None) -> str:
    """두 기준으로 걷는지 판정한다. 하나라도 읽지 못했으면 unknown이다."""
    if fall_rate_without_pushes_percent is None or velocity_error_mps is None:
        return "unknown"
    if fall_rate_without_pushes_percent <= MAX_FALL_RATE_PERCENT and velocity_error_mps <= MAX_VELOCITY_ERROR_MPS:
        return "yes"
    return "no"


def read_run(runs_directory: Path, name: str) -> LocomotionRun:
    training_directory = runs_directory / (name + TRAINING_DIRECTORY_SUFFIX)
    agent_settings_text = (training_directory / "params" / "agent.yaml").read_text(encoding="utf-8")
    environment_settings_text = (training_directory / "params" / "env.yaml").read_text(encoding="utf-8")
    height_reward_text = find_first_group(HEIGHT_REWARD_PATTERN, environment_settings_text)
    command = (training_directory / "command.txt").read_text(encoding="utf-8")
    values = parse_iteration_values(training_directory)
    fall_rate_without_pushes_percent = read_fall_rate_percent(runs_directory / f"{name}_score_without_pushes")
    velocity_error_mps = compute_final_mean(values, VELOCITY_ERROR_METRIC)
    return LocomotionRun(
        name=name,
        task=find_first_group(TASK_PATTERN, command),
        seed=find_first_group(SEED_PATTERN, agent_settings_text),
        iterations=find_first_group(MAX_ITERATIONS_PATTERN, agent_settings_text),
        target_height=find_first_group(TARGET_HEIGHT_PATTERN, height_reward_text),
        height_reward_weight=find_first_group(WEIGHT_PATTERN, height_reward_text),
        fall_rate_without_pushes_percent=fall_rate_without_pushes_percent,
        fall_rate_with_pushes_percent=read_fall_rate_percent(runs_directory / f"{name}_score_with_pushes"),
        velocity_error_mps=velocity_error_mps,
        success_rate=compute_final_mean(values, SUCCESS_RATE_METRIC),
        walking_verdict=judge_walking(fall_rate_without_pushes_percent, velocity_error_mps),
    )


def find_training_names(runs_directory: Path) -> list[str]:
    """학습 폴더(<이름>_train)의 이름들을 찾는다. 뒤의 _train은 뺀다."""
    names = []
    for training_directory in sorted(runs_directory.glob("*" + TRAINING_DIRECTORY_SUFFIX)):
        names.append(training_directory.name.removesuffix(TRAINING_DIRECTORY_SUFFIX))
    return names
