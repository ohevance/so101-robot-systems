"""Isaac Lab으로 돌린 학습의 기록을 읽는다. 그림은 그리지 않는다.

서버에서 실행 하나가 남기는 폴더에는 파일이 넷 있다.

  command.txt    실행한 명령 한 줄(환경 수, 반복 수, 시드, 물리 엔진이 적혀 있다)
  console.txt    학습 라이브러리(RSL-RL)가 화면에 찍은 글. 반복마다 값의 묶음이 하나씩 있다
  gpu.csv        2초마다 읽은 GPU 메모리와 사용률
  finished.txt   종료 코드와 걸린 시간

반복 하나는 환경마다 24스텝을 모은 뒤 신경망을 고치는 한 바퀴다. 환경이 4096개면 한 반복이 98,304스텝이다.
"""

import re
from dataclasses import dataclass
from pathlib import Path

KIND_OF_RUN_CHECK = "check"
KIND_OF_RUN_SPEED = "speed"
KIND_OF_RUN_TRAINING = "train"
KINDS_OF_RUNS = (KIND_OF_RUN_CHECK, KIND_OF_RUN_SPEED, KIND_OF_RUN_TRAINING)
PHYSICS_NEWTON = "newton_mjwarp"
PHYSICS_PHYSX = "ovphysx"
STEPS_OF_ONE_ENVIRONMENT_IN_AN_ITERATION = 24
# gpu.csv의 한 줄은 '시각, 메모리, 사용률'이다(예: '2026/12/25 15:08:14.171, 589 MiB, 97 %').
COLUMN_OF_THE_GPU_MEMORY = 1
COLUMN_OF_THE_GPU_UTILIZATION = 2

COLOR_CODES_OF_THE_TERMINAL = re.compile(r"\x1b\[[0-9;]*m")
LINE_OF_AN_ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
# 화면의 이름과, 그 값을 넣을 자리의 이름.
NAMES_ON_THE_SCREEN = {
    "Total steps": "total_steps",
    "Steps per second": "steps_per_second",
    "Collection time": "seconds_of_collection",
    "Learning time": "seconds_of_learning",
    "Iteration time": "seconds_of_the_iteration",
    "Mean reward": "mean_reward",
    "Mean episode length": "mean_episode_length",
    "Learning rate": "learning_rate",
    "Mean policy std": "mean_policy_std",
    "Episode_Termination/success": "share_ended_by_success",
    "Episode_Termination/time_out": "share_ended_by_time_out",
}


@dataclass
class IterationOfATraining:
    """반복 하나가 끝났을 때 화면에 찍힌 값들. 찍히지 않은 값은 0이다."""

    number: int
    total_steps: float = 0.0
    steps_per_second: float = 0.0
    seconds_of_collection: float = 0.0
    seconds_of_learning: float = 0.0
    seconds_of_the_iteration: float = 0.0
    mean_reward: float = 0.0
    mean_episode_length: float = 0.0
    # 학습 라이브러리는 정책이 한 번에 바뀐 크기(KL)를 보고 학습률을 스스로 올리고 내린다.
    learning_rate: float = 0.0
    # 정책이 행동을 고를 때 쓰는 표준편차의 평균(rad가 아니라 행동의 단위). 작을수록 덜 흔들며 고른다.
    mean_policy_std: float = 0.0
    # 환경마다 마지막으로 끝난 에피소드를 본다. 성공(손끝이 목표의 2cm 안)으로 끝난 환경의 몫과,
    # 시간이 다 되어 끝난 환경의 몫이다.
    share_ended_by_success: float = 0.0
    share_ended_by_time_out: float = 0.0


@dataclass
class RunOfIsaacLab:
    """실행 하나."""

    name: str
    kind: str
    physics: str
    environments: int
    iterations_asked: int
    seed: int
    exit_code: int
    seconds: int
    most_gpu_memory_mib: int
    middle_gpu_utilization_percent: float
    iterations: list[IterationOfATraining]


def text_without_the_color_codes(text: str) -> str:
    return COLOR_CODES_OF_THE_TERMINAL.sub("", text)


def number_on_the_line(line: str) -> float:
    """'이름: 값' 줄의 값. 시간에는 끝에 s가 붙어 있다."""
    words_of_the_value = line.rpartition(":")[2].strip()
    return float(words_of_the_value.removesuffix("s").strip())


def iterations_on_the_screen(text_of_the_console: str) -> list[IterationOfATraining]:
    """화면의 글에서 반복마다의 값을 읽는다."""
    iterations: list[IterationOfATraining] = []
    for line in text_without_the_color_codes(text_of_the_console).splitlines():
        found = LINE_OF_AN_ITERATION.search(line)
        if found is not None:
            iterations.append(IterationOfATraining(number=int(found.group(1))))
            continue
        if len(iterations) == 0:
            continue
        name_on_the_screen = line.rpartition(":")[0].strip()
        if name_on_the_screen in NAMES_ON_THE_SCREEN:
            setattr(iterations[-1], NAMES_ON_THE_SCREEN[name_on_the_screen], number_on_the_line(line))
    return iterations


def number_after_the_option(command: str, option: str) -> int:
    """명령 줄에서 '--num_envs 4096'처럼 선택지 다음에 오는 수."""
    words = command.split()
    return int(words[words.index(option) + 1])


def physics_in_the_command(command: str) -> str:
    for word in command.split():
        if word.startswith("physics="):
            return word.removeprefix("physics=")
    return PHYSICS_NEWTON


def kind_of_the_run(name: str) -> str:
    for kind in KINDS_OF_RUNS:
        if name.startswith(kind):
            return kind
    raise ValueError(f"실행의 종류를 알 수 없는 이름: {name}")


def most_gpu_memory_in_the_file(text_of_the_file: str) -> int:
    """gpu.csv의 둘째 칸(예: '589 MiB')에서 가장 큰 값."""
    most = 0
    for line in text_of_the_file.splitlines():
        columns = line.split(", ")
        if len(columns) > COLUMN_OF_THE_GPU_MEMORY:
            most = max(most, int(columns[COLUMN_OF_THE_GPU_MEMORY].removesuffix(" MiB")))
    return most


def middle_gpu_utilization_in_the_file(text_of_the_file: str) -> float:
    """gpu.csv에서, GPU 메모리가 가장 컸던 때에 적힌 사용률(%)의 가운데값. 그런 줄이 없으면 0.

    파일에는 프로그램을 띄우는 동안과 끝난 뒤의 줄도 들어 있다. 메모리가 가장 클 때는 학습이 도는 동안이므로
    그때의 줄만 본다.
    """
    most = most_gpu_memory_in_the_file(text_of_the_file)
    utilizations = []
    for line in text_of_the_file.splitlines():
        columns = line.split(", ")
        if len(columns) <= COLUMN_OF_THE_GPU_UTILIZATION:
            continue
        if int(columns[COLUMN_OF_THE_GPU_MEMORY].removesuffix(" MiB")) == most:
            utilizations.append(float(columns[COLUMN_OF_THE_GPU_UTILIZATION].removesuffix(" %")))
    if len(utilizations) == 0:
        return 0.0
    return middle_of(utilizations)


def words_after(text: str, word: str) -> str:
    """'exit_code 0 seconds 117 ...'에서 낱말 다음에 오는 낱말."""
    words = text.split()
    return words[words.index(word) + 1]


def read_the_run(folder: Path) -> RunOfIsaacLab:
    command = (folder / "command.txt").read_text(encoding="utf-8")
    finished = (folder / "finished.txt").read_text(encoding="utf-8")
    console = (folder / "console.txt").read_text(encoding="utf-8", errors="replace")
    readings_of_the_gpu = (folder / "gpu.csv").read_text(encoding="utf-8")
    return RunOfIsaacLab(
        name=folder.name,
        kind=kind_of_the_run(folder.name),
        physics=physics_in_the_command(command),
        environments=number_after_the_option(command, "--num_envs"),
        iterations_asked=number_after_the_option(command, "--max_iterations"),
        seed=number_after_the_option(command, "--seed"),
        exit_code=int(words_after(finished, "exit_code")),
        seconds=int(words_after(finished, "seconds")),
        most_gpu_memory_mib=most_gpu_memory_in_the_file(readings_of_the_gpu),
        middle_gpu_utilization_percent=middle_gpu_utilization_in_the_file(readings_of_the_gpu),
        iterations=iterations_on_the_screen(console),
    )


def read_the_runs(folder_of_the_runs: Path) -> list[RunOfIsaacLab]:
    """실행 폴더들을 읽는다. 학습이 아닌 폴더(영상)와 끝나지 않은 실행은 건너뛴다."""
    runs = []
    for folder in sorted(folder_of_the_runs.iterdir()):
        has_the_files = (folder / "command.txt").is_file() and (folder / "finished.txt").is_file()
        if folder.is_dir() and has_the_files and folder.name.startswith(KINDS_OF_RUNS):
            runs.append(read_the_run(folder))
    return runs


def steady_steps_per_second(run: RunOfIsaacLab) -> float:
    """첫 반복을 뺀 반복들의 초당 스텝 수의 평균. 첫 반복은 계산 코드를 GPU에 올리느라 느리다."""
    later = run.iterations[1:]
    if len(later) == 0:
        return 0.0
    return sum(iteration.steps_per_second for iteration in later) / len(later)


def middle_of(values: list[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[half]
    return (ordered[half - 1] + ordered[half]) / 2.0


def first_iteration_with_success(run: RunOfIsaacLab, share: float) -> int | None:
    """성공으로 끝난 환경의 몫이 처음으로 그 값 이상이 된 반복의 번호. 끝까지 못 미치면 None."""
    for iteration in run.iterations:
        if iteration.share_ended_by_success >= share:
            return iteration.number
    return None


def seconds_until_the_iteration(run: RunOfIsaacLab, number: int) -> float:
    """첫 반복부터 그 반복이 끝날 때까지 걸린 시간. 시작하는 시간(프로그램을 띄우는 시간)은 들어 있지 않다."""
    seconds = 0.0
    for iteration in run.iterations:
        if iteration.number <= number:
            seconds += iteration.seconds_of_the_iteration
    return seconds


def steps_until_the_iteration(run: RunOfIsaacLab, number: int) -> int:
    return (number + 1) * run.environments * STEPS_OF_ONE_ENVIRONMENT_IN_AN_ITERATION
