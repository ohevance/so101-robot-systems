"""Isaac Lab에서 실행한 학습의 기록을 읽는다. 그림은 그리지 않는다.

서버에서 프로그램을 한 번 실행하면 폴더 하나에 파일 4개가 남는다.

  command.txt    실행한 명령 한 줄(환경 수, 반복 수, 시드, 물리 엔진이 적혀 있다)
  console.txt    학습 라이브러리(RSL-RL)가 화면에 출력한 글. 반복마다 값이 한 묶음씩 있다
  gpu.csv        2초마다 읽은 GPU 메모리와 사용률
  finished.txt   종료 코드와 걸린 시간

반복 1회는 환경마다 24스텝의 경험을 모으고 신경망을 업데이트하는 과정이다. 환경이 4096개면 반복 1회가 98,304스텝이다.
"""

import re
from dataclasses import dataclass
from pathlib import Path

CHECK_RUN = "check"
SPEED_RUN = "speed"
TRAINING_RUN = "train"
RUN_KINDS = (CHECK_RUN, SPEED_RUN, TRAINING_RUN)
PHYSICS_NEWTON = "newton_mjwarp"
PHYSICS_PHYSX = "ovphysx"
STEPS_PER_ENVIRONMENT_PER_ITERATION = 24
# gpu.csv의 한 줄은 '시각, 메모리, 사용률'이다(예: '2026/12/25 15:08:14.171, 589 MiB, 97 %').
GPU_MEMORY_COLUMN = 1
GPU_UTILIZATION_COLUMN = 2

TERMINAL_COLOR_CODE_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
ITERATION_LINE_PATTERN = re.compile(r"Learning iteration (\d+)/(\d+)")
# 화면에 출력되는 이름과, 그 값을 저장할 필드의 이름.
FIELD_NAMES_BY_CONSOLE_LABEL = {
    "Total steps": "total_steps",
    "Steps per second": "steps_per_second",
    "Collection time": "collection_time_s",
    "Learning time": "learning_time_s",
    "Iteration time": "iteration_duration_s",
    "Mean reward": "mean_reward",
    "Mean episode length": "mean_episode_length",
    "Learning rate": "learning_rate",
    "Mean policy std": "mean_policy_standard_deviation",
    "Episode_Termination/success": "success_rate",
    "Episode_Termination/time_out": "time_out_rate",
}


@dataclass
class TrainingIteration:
    """반복 1회가 끝났을 때 화면에 출력된 값들. 출력되지 않은 값은 0이다."""

    iteration_number: int
    total_steps: float = 0.0
    steps_per_second: float = 0.0
    collection_time_s: float = 0.0
    learning_time_s: float = 0.0
    iteration_duration_s: float = 0.0
    mean_reward: float = 0.0
    mean_episode_length: float = 0.0
    # 학습 라이브러리는 한 번 업데이트할 때 정책이 바뀐 정도(KL divergence)를 보고 학습률을 자동으로 올리고 내린다.
    learning_rate: float = 0.0
    # 정책이 명령에 넣는 무작위 변화의 표준편차(평균). 명령과 단위가 같다. 작을수록 무작위 변화가 작다.
    mean_policy_standard_deviation: float = 0.0
    # 환경마다 마지막으로 끝난 에피소드의 결과다. 성공(손끝이 목표의 2cm 안에 들어감)으로 끝난 환경의 비율과,
    # 시간이 다 되어 끝난 환경의 비율이다.
    success_rate: float = 0.0
    time_out_rate: float = 0.0


@dataclass
class IsaacLabRun:
    """실행 한 번의 기록."""

    name: str
    kind: str
    physics: str
    environment_count: int
    requested_iteration_count: int
    seed: int
    exit_code: int
    duration_s: int
    max_gpu_memory_mib: int
    median_gpu_utilization_percent: float
    iterations: list[TrainingIteration]


def remove_color_codes(text: str) -> str:
    return TERMINAL_COLOR_CODE_PATTERN.sub("", text)


def parse_number(line: str) -> float:
    """'이름: 값' 줄에서 값을 읽는다. 시간에는 끝에 s가 붙어 있다."""
    value_text = line.rpartition(":")[2].strip()
    return float(value_text.removesuffix("s").strip())


def parse_iterations(console_text: str) -> list[TrainingIteration]:
    """화면에 출력된 글에서 반복마다의 값을 읽는다."""
    iterations: list[TrainingIteration] = []
    for line in remove_color_codes(console_text).splitlines():
        found = ITERATION_LINE_PATTERN.search(line)
        if found is not None:
            iterations.append(TrainingIteration(iteration_number=int(found.group(1))))
            continue
        if len(iterations) == 0:
            continue
        console_label = line.rpartition(":")[0].strip()
        if console_label in FIELD_NAMES_BY_CONSOLE_LABEL:
            setattr(iterations[-1], FIELD_NAMES_BY_CONSOLE_LABEL[console_label], parse_number(line))
    return iterations


def get_option_number(command: str, option: str) -> int:
    """명령에서 '--num_envs 4096'처럼 옵션 다음에 오는 수를 읽는다."""
    words = command.split()
    return int(words[words.index(option) + 1])


def get_physics_engine(command: str) -> str:
    for word in command.split():
        if word.startswith("physics="):
            return word.removeprefix("physics=")
    return PHYSICS_NEWTON


def get_run_kind(name: str) -> str:
    for kind in RUN_KINDS:
        if name.startswith(kind):
            return kind
    raise ValueError(f"실행의 종류를 알 수 없는 이름입니다: {name}")


def compute_max_gpu_memory_mib(gpu_log_text: str) -> int:
    """gpu.csv의 둘째 칸(예: '589 MiB')에서 가장 큰 값을 찾는다."""
    max_memory_mib = 0
    for line in gpu_log_text.splitlines():
        columns = line.split(", ")
        if len(columns) > GPU_MEMORY_COLUMN:
            max_memory_mib = max(max_memory_mib, int(columns[GPU_MEMORY_COLUMN].removesuffix(" MiB")))
    return max_memory_mib


def compute_median_gpu_utilization_percent(gpu_log_text: str) -> float:
    """GPU 메모리가 최댓값일 때 gpu.csv에 적힌 사용률(%)의 중앙값을 계산한다. 그런 줄이 없으면 0이다.

    파일에는 프로그램을 시작하는 동안과 끝난 뒤의 줄도 들어 있다. 메모리가 최댓값일 때가 학습을 실행하는 동안이므로,
    그때의 줄만 쓴다.
    """
    max_memory_mib = compute_max_gpu_memory_mib(gpu_log_text)
    utilizations = []
    for line in gpu_log_text.splitlines():
        columns = line.split(", ")
        if len(columns) <= GPU_UTILIZATION_COLUMN:
            continue
        if int(columns[GPU_MEMORY_COLUMN].removesuffix(" MiB")) == max_memory_mib:
            utilizations.append(float(columns[GPU_UTILIZATION_COLUMN].removesuffix(" %")))
    if len(utilizations) == 0:
        return 0.0
    return compute_median(utilizations)


def get_following_word(text: str, preceding_word: str) -> str:
    """'exit_code 0 seconds 117 ...' 같은 글에서, 주어진 단어 다음에 오는 단어를 찾는다."""
    words = text.split()
    return words[words.index(preceding_word) + 1]


def read_run(run_directory: Path) -> IsaacLabRun:
    command = (run_directory / "command.txt").read_text(encoding="utf-8")
    finished_text = (run_directory / "finished.txt").read_text(encoding="utf-8")
    console_text = (run_directory / "console.txt").read_text(encoding="utf-8", errors="replace")
    gpu_log_text = (run_directory / "gpu.csv").read_text(encoding="utf-8")
    return IsaacLabRun(
        name=run_directory.name,
        kind=get_run_kind(run_directory.name),
        physics=get_physics_engine(command),
        environment_count=get_option_number(command, "--num_envs"),
        requested_iteration_count=get_option_number(command, "--max_iterations"),
        seed=get_option_number(command, "--seed"),
        exit_code=int(get_following_word(finished_text, "exit_code")),
        duration_s=int(get_following_word(finished_text, "seconds")),
        max_gpu_memory_mib=compute_max_gpu_memory_mib(gpu_log_text),
        median_gpu_utilization_percent=compute_median_gpu_utilization_percent(gpu_log_text),
        iterations=parse_iterations(console_text),
    )


def read_runs(runs_directory: Path) -> list[IsaacLabRun]:
    """실행 폴더들을 읽는다. 학습이 아닌 폴더(영상)와 끝나지 않은 실행은 건너뛴다."""
    runs = []
    for run_directory in sorted(runs_directory.iterdir()):
        has_required_files = (run_directory / "command.txt").is_file() and (run_directory / "finished.txt").is_file()
        if run_directory.is_dir() and has_required_files and run_directory.name.startswith(RUN_KINDS):
            runs.append(read_run(run_directory))
    return runs


def compute_steady_steps_per_second(run: IsaacLabRun) -> float:
    """첫 반복을 뺀 나머지 반복의 초당 스텝 수의 평균을 계산한다. 첫 반복은 계산 코드를 GPU에 올리느라 느리다."""
    later_iterations = run.iterations[1:]
    if len(later_iterations) == 0:
        return 0.0
    return sum(iteration.steps_per_second for iteration in later_iterations) / len(later_iterations)


def compute_median(values: list[float]) -> float:
    sorted_values = sorted(values)
    half = len(sorted_values) // 2
    if len(sorted_values) % 2 == 1:
        return sorted_values[half]
    return (sorted_values[half - 1] + sorted_values[half]) / 2.0


def find_first_successful_iteration(run: IsaacLabRun, success_rate: float) -> int | None:
    """성공으로 끝난 환경의 비율이 처음으로 기준 이상이 된 반복의 번호를 찾는다. 끝까지 기준에 못 미치면 None이다."""
    for iteration in run.iterations:
        if iteration.success_rate >= success_rate:
            return iteration.iteration_number
    return None


def compute_time_to_iteration_s(run: IsaacLabRun, number: int) -> float:
    """첫 반복부터 그 반복이 끝날 때까지 걸린 시간을 계산한다. 프로그램을 시작하는 시간은 들어 있지 않다."""
    elapsed_time_s = 0.0
    for iteration in run.iterations:
        if iteration.iteration_number <= number:
            elapsed_time_s += iteration.iteration_duration_s
    return elapsed_time_s


def compute_steps_to_iteration(run: IsaacLabRun, number: int) -> int:
    return (number + 1) * run.environment_count * STEPS_PER_ENVIRONMENT_PER_ITERATION
