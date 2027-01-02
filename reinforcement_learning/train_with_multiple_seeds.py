"""같은 학습을 시드만 바꿔 여러 번 실행한다. 여러 개를 한꺼번에 실행하고, 진행 상황을 한 줄씩 출력한다.

시드 하나의 학습은 Python 프로세스 하나이고, 학습 스크립트가 PyTorch의 스레드를 1개로 정한다.
그래서 코어마다 하나씩 실행할 수 있다.

- 시드 하나의 결과는 <결과를 저장할 폴더>/seed_<시드>에 저장된다.
  학습 스크립트가 화면에 출력하는 글은 그 폴더의 training_screen.txt에 저장된다.
- 정책 파일(policy.pt)이 이미 있는 시드는 다시 학습하지 않는다. 중간에 멈췄어도 다시 실행하면 끝나지 않은 시드만
  학습한다.
- 하나라도 학습을 끝내지 못하면 그 시드와 기록의 마지막 줄을 출력하고, 0이 아닌 종료 코드로 끝난다.
- Ctrl+C를 누르면 실행 중인 학습을 모두 멈추고 끝난다.

실행: python train_with_multiple_seeds.py --script <학습 스크립트> --output <결과를 저장할 폴더> --steps 307200
      [--seeds 1 2 3 4 5] [--parallel <한꺼번에 실행할 수>] [--print-interval-s 60]
      [--setting discount=0.9] [--task nearness_weight=0]
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from command_line_settings import (
    add_settings_argument,
    add_task_argument,
    make_training_arguments,
)

LOG_FILE_NAME = "training_log.csv"
NAME_OF_THE_POLICY_FILE = "policy.pt"
SCREEN_FILE_NAME = "training_screen.txt"
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
# 한꺼번에 실행할 때 남겨 두는 코어의 수(화면과 다른 프로그램이 쓴다).
RESERVED_CORE_COUNT = 2
# 학습 하나에 필요하다고 보는 메모리. 학습 하나가 쓴 메모리를 측정해 보니 PPO가 1,452MB, SAC(307,200스텝)가
# 1,082MB였다. 큰 쪽에 여유를 더해 정했다.
MEGABYTES_PER_TRAINING = 1_800
KILOBYTES_PER_MEGABYTE = 1_024
MEMORY_INFO_FILE = Path("/proc/meminfo")
AVAILABLE_MEMORY_LABEL = "MemAvailable:"
DEFAULT_PRINT_INTERVAL_S = 60.0
POLLING_INTERVAL_S = 1.0
# 남은 시간을 계산할 때, 표의 마지막 줄부터 이만큼 앞의 줄까지의 속도를 쓴다(SAC는 처음 5,000스텝이 훨씬 빠르다).
PACE_ROW_COUNT = 5
SECONDS_PER_MINUTE = 60.0
PERCENT = 100.0
STOP_TIMEOUT_S = 10


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="같은 학습을 시드만 바꿔 여러 번, 한꺼번에 실행한다.")
    parser.add_argument("--script", type=Path, required=True, help="학습 스크립트(--output, --steps, --seed를 받는 것)")
    parser.add_argument("--output", type=Path, required=True, help="시드마다의 폴더를 만들 곳")
    parser.add_argument("--steps", type=int, required=True, help="학습 하나에 쓸 환경 스텝의 수")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="난수의 시드들")
    parser.add_argument("--parallel", type=int, default=None, help="한꺼번에 실행할 학습의 수(기본: 코어 수에 맞춤)")
    parser.add_argument(
        "--print-interval-s", type=float, default=DEFAULT_PRINT_INTERVAL_S, help="진행 상황을 출력하는 간격(초)"
    )
    add_settings_argument(parser)
    add_task_argument(parser)
    return parser.parse_args()


def count_cores() -> int:
    """이 프로그램이 쓸 수 있는 코어의 수."""
    return len(os.sched_getaffinity(0))


def get_available_megabytes() -> int:
    """지금 새 프로그램이 쓸 수 있는 메모리(MB). 리눅스가 /proc/meminfo에 적어 주는 값이다."""
    for line in MEMORY_INFO_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(AVAILABLE_MEMORY_LABEL):
            return int(line.split()[1]) // KILOBYTES_PER_MEGABYTE
    raise RuntimeError(f"{MEMORY_INFO_FILE}에 {AVAILABLE_MEMORY_LABEL} 줄이 없습니다.")


def choose_parallel_training_count(seed_count: int, cores: int, megabytes: int) -> int:
    """코어와 메모리에 맞춰 한꺼번에 실행할 수를 정한다. 시드의 수보다 많지 않고, 적어도 하나다."""
    core_limit = cores - RESERVED_CORE_COUNT
    memory_limit = megabytes // MEGABYTES_PER_TRAINING
    return max(1, min(seed_count, core_limit, memory_limit))


@dataclass
class TrainingProgress:
    """학습 기록 표에서 읽은 진행 상황: 지금까지의 스텝과 남은 시간(분). 아직 계산할 수 없으면 None."""

    completed_steps: int
    remaining_minutes: float | None


class SeedTraining:
    """시드 하나의 학습. 따로 실행한 Python 프로세스 하나다."""

    def __init__(
        self, script: Path, output_directory: Path, step_count: int, seed: int, extra_arguments: list[str]
    ) -> None:
        self.script = script
        self.output_directory = output_directory
        self.step_count = step_count
        self.seed = seed
        self.extra_arguments = extra_arguments
        self.process = None

    def is_already_done(self) -> bool:
        return (self.output_directory / NAME_OF_THE_POLICY_FILE).is_file()

    def start(self) -> None:
        """학습 스크립트를 실행한다. 화면에 출력할 글은 파일로 보낸다."""
        self.output_directory.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            str(self.script),
            "--output",
            str(self.output_directory),
            "--steps",
            str(self.step_count),
            "--seed",
            str(self.seed),
            *self.extra_arguments,
        ]
        with (self.output_directory / SCREEN_FILE_NAME).open("w", encoding="utf-8") as screen_file:
            self.process = subprocess.Popen(command, stdout=screen_file, stderr=subprocess.STDOUT)

    def is_running(self) -> bool:
        return self.process.poll() is None

    def has_succeeded(self) -> bool:
        return self.process.returncode == 0 and self.is_already_done()

    def stop(self) -> None:
        """실행 중이면 멈추고, 끝날 때까지 잠시 기다린다."""
        if self.process is not None and self.is_running():
            self.process.terminate()
            self.process.wait(timeout=STOP_TIMEOUT_S)

    def read_last_screen_line(self) -> str:
        screen_lines = (self.output_directory / SCREEN_FILE_NAME).read_text(encoding="utf-8").split("\n")
        nonempty_lines = [line for line in screen_lines if line.strip() != ""]
        if not nonempty_lines:
            return "(기록 없음)"
        return nonempty_lines[-1]

    def read_progress(self) -> TrainingProgress:
        """학습하면서 쓰는 표를 읽어 진행 상황을 계산한다. 표가 아직 없거나 비어 있으면 0스텝이다."""
        log_file = self.output_directory / LOG_FILE_NAME
        if not log_file.is_file():
            return TrainingProgress(completed_steps=0, remaining_minutes=None)
        with log_file.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) <= PACE_ROW_COUNT:
            completed_steps = 0
            if rows:
                completed_steps = int(rows[-1]["environment_steps"])
            return TrainingProgress(completed_steps=completed_steps, remaining_minutes=None)
        last_row = rows[-1]
        earlier_row = rows[-1 - PACE_ROW_COUNT]
        completed_steps = int(last_row["environment_steps"])
        elapsed_between_rows_s = float(last_row["elapsed_s"]) - float(earlier_row["elapsed_s"])
        seconds_per_step = elapsed_between_rows_s / (completed_steps - int(earlier_row["environment_steps"]))
        remaining_minutes = (self.step_count - completed_steps) * seconds_per_step / SECONDS_PER_MINUTE
        return TrainingProgress(completed_steps=completed_steps, remaining_minutes=max(0.0, remaining_minutes))


def format_progress(elapsed_minutes: float, seed_trainings: list[SeedTraining]) -> str:
    """한 줄: 지난 시간, 시드마다 몇 퍼센트인지, 실행 중인 것 가운데 가장 늦은 것의 남은 시간."""
    parts = [f"  {elapsed_minutes:5.1f}분"]
    max_remaining_minutes = None
    for training in seed_trainings:
        progress = training.read_progress()
        parts.append(f"시드 {training.seed}: {progress.completed_steps / training.step_count * PERCENT:3.0f}%")
        if progress.remaining_minutes is not None and (
            max_remaining_minutes is None or progress.remaining_minutes > max_remaining_minutes
        ):
            max_remaining_minutes = progress.remaining_minutes
    if max_remaining_minutes is not None:
        parts.append(f"남은 시간 약 {max_remaining_minutes:.0f}분")
    return " | ".join(parts)


def run_until_all_finish(
    pending_trainings: list[SeedTraining], parallel_count: int, print_interval_s: float
) -> list[SeedTraining]:
    """기다리는 학습들을 정해진 수만큼 한꺼번에 실행한다. 모두 끝나면, 학습을 끝내지 못한 것들을 돌려준다."""
    running_trainings = []
    failed_trainings = []
    start_time_s = time.monotonic()
    next_print_time = start_time_s + print_interval_s
    try:
        while pending_trainings or running_trainings:
            while pending_trainings and len(running_trainings) < parallel_count:
                training = pending_trainings.pop(0)
                training.start()
                running_trainings.append(training)
            time.sleep(POLLING_INTERVAL_S)
            for training in list(running_trainings):
                if training.is_running():
                    continue
                running_trainings.remove(training)
                minutes = (time.monotonic() - start_time_s) / SECONDS_PER_MINUTE
                if training.has_succeeded():
                    print(f"  {minutes:5.1f}분 | 시드 {training.seed}: 끝", flush=True)
                else:
                    failed_trainings.append(training)
                    print(f"  {minutes:5.1f}분 | 시드 {training.seed}: 학습을 끝내지 못함")
            if running_trainings and time.monotonic() >= next_print_time:
                minutes = (time.monotonic() - start_time_s) / SECONDS_PER_MINUTE
                print(format_progress(minutes, running_trainings), flush=True)
                next_print_time += print_interval_s
    finally:
        for training in running_trainings:
            training.stop()
    return failed_trainings


def main() -> int:
    arguments = parse_arguments()
    extra_arguments = make_training_arguments(arguments.setting_changes, arguments.task_changes)
    seed_trainings = []
    for seed in arguments.seeds:
        directory = arguments.output / f"seed_{seed}"
        seed_trainings.append(SeedTraining(arguments.script, directory, arguments.steps, seed, extra_arguments))
    pending_trainings = []
    for training in seed_trainings:
        if training.is_already_done():
            print(f"  시드 {training.seed}: 이미 학습한 결과가 있음(다시 학습하지 않음)")
        else:
            pending_trainings.append(training)
    if not pending_trainings:
        return 0

    cores = count_cores()
    megabytes = get_available_megabytes()
    parallel_count = arguments.parallel
    if parallel_count is None:
        parallel_count = choose_parallel_training_count(len(pending_trainings), cores, megabytes)
    print(
        f"[학습 {len(pending_trainings)}개] {arguments.script.name}, {arguments.steps:,}스텝씩,"
        f" 한꺼번에 {parallel_count}개"
    )
    print(f"  코어 {cores}개, 쓸 수 있는 메모리 {megabytes:,}MB", flush=True)
    start_time_s = time.monotonic()
    failed_trainings = run_until_all_finish(pending_trainings, parallel_count, arguments.print_interval_s)
    print(f"[학습 끝] {(time.monotonic() - start_time_s) / SECONDS_PER_MINUTE:.1f}분")
    for training in failed_trainings:
        print(f"  시드 {training.seed}이 학습을 끝내지 못했습니다: {training.read_last_screen_line().strip()}")
    if failed_trainings:
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("멈췄습니다. 실행 중이던 학습도 모두 멈췄습니다.")
        sys.exit(130)
