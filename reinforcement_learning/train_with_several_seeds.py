"""같은 학습을 시드만 바꿔 여러 번 돌린다. 여러 개를 한꺼번에 돌리고, 진행을 한 줄씩 찍는다.

시드 하나의 학습은 Python 프로세스 하나이고, 학습 스크립트가 PyTorch의 스레드를 1개로 정한다.
그래서 코어마다 하나씩 돌릴 수 있다.

- 시드 하나의 결과는 <결과를 둘 폴더>/seed_<시드>에 남는다.
  학습 스크립트가 화면에 찍는 글은 그 폴더의 training_screen.txt에 남는다.
- 정책 파일(policy.pt)이 이미 있는 시드는 다시 학습하지 않는다. 중간에 멈췄어도 다시 실행하면 끝나지 않은 시드만 한다.
- 하나라도 끝까지 가지 못하면 그 시드와 기록의 마지막 줄을 찍고, 0이 아닌 종료 코드로 끝난다.
- Ctrl+C를 누르면 돌고 있는 학습을 모두 멈추고 끝난다.

실행: python train_with_several_seeds.py --script <학습 스크립트> --output <결과를 둘 폴더> --steps 307200
      [--seeds 1 2 3 4 5] [--at-once <한꺼번에 돌릴 수>] [--seconds-between-lines 60]
      [--setting discount=0.9] [--task weight_of_being_near=0]
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from settings_from_the_command import (
    add_the_argument_of_the_settings,
    add_the_argument_of_the_task,
    arguments_for_the_training,
)

NAME_OF_THE_LOG = "training_log.csv"
NAME_OF_THE_POLICY_FILE = "policy.pt"
NAME_OF_THE_SCREEN_FILE = "training_screen.txt"
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
# 한꺼번에 돌릴 때 남겨 두는 코어의 수(화면과 다른 일이 쓴다).
CORES_LEFT_FREE = 2
# 학습 하나에 잡아 두는 메모리. 학습 하나가 쓴 메모리를 재니 PPO가 1,452MB, SAC(307,200스텝)가 1,082MB였다.
# 큰 쪽에 여유를 더했다.
MEGABYTES_FOR_ONE_TRAINING = 1_800
KILOBYTES_PER_MEGABYTE = 1_024
FILE_OF_THE_MEMORY = Path("/proc/meminfo")
NAME_OF_THE_AVAILABLE_MEMORY = "MemAvailable:"
DEFAULT_SECONDS_BETWEEN_LINES = 60.0
SECONDS_BETWEEN_LOOKS = 1.0
# 남은 시간을 셈할 때, 표의 마지막 줄부터 이만큼 앞의 줄까지의 속도를 쓴다(SAC는 처음 5,000스텝이 훨씬 빠르다).
ROWS_FOR_THE_PACE = 5
SECONDS_PER_MINUTE = 60.0
PERCENT = 100.0
SECONDS_TO_WAIT_FOR_A_STOPPED_TRAINING = 10


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="같은 학습을 시드만 바꿔 여러 번, 한꺼번에 돌린다.")
    parser.add_argument("--script", type=Path, required=True, help="학습 스크립트(--output, --steps, --seed를 받는 것)")
    parser.add_argument("--output", type=Path, required=True, help="시드마다의 폴더를 만들 곳")
    parser.add_argument("--steps", type=int, required=True, help="학습 하나에 쓸 환경 스텝의 수")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="난수의 시드들")
    parser.add_argument("--at-once", type=int, default=None, help="한꺼번에 돌릴 학습의 수(안 주면 코어의 수로 정함)")
    parser.add_argument(
        "--seconds-between-lines", type=float, default=DEFAULT_SECONDS_BETWEEN_LINES, help="진행을 찍는 간격(초)"
    )
    add_the_argument_of_the_settings(parser)
    add_the_argument_of_the_task(parser)
    return parser.parse_args()


def number_of_cores() -> int:
    """이 프로그램이 쓸 수 있는 코어의 수."""
    return len(os.sched_getaffinity(0))


def available_megabytes() -> int:
    """지금 새 프로그램이 쓸 수 있는 메모리(MB). 리눅스가 /proc/meminfo에 적어 주는 값이다."""
    for line in FILE_OF_THE_MEMORY.read_text(encoding="utf-8").splitlines():
        if line.startswith(NAME_OF_THE_AVAILABLE_MEMORY):
            return int(line.split()[1]) // KILOBYTES_PER_MEGABYTE
    raise RuntimeError(f"{FILE_OF_THE_MEMORY}에 {NAME_OF_THE_AVAILABLE_MEMORY} 줄이 없습니다.")


def number_of_trainings_at_once(number_of_seeds: int, cores: int, megabytes: int) -> int:
    """코어와 메모리가 허락하는 만큼, 많아야 시드의 수만큼, 적어도 하나."""
    number_the_cores_allow = cores - CORES_LEFT_FREE
    number_the_memory_allows = megabytes // MEGABYTES_FOR_ONE_TRAINING
    return max(1, min(number_of_seeds, number_the_cores_allow, number_the_memory_allows))


@dataclass
class ProgressOfATraining:
    """학습의 표에서 읽은 진행: 지금까지의 스텝과, 남은 시간(분). 아직 셈할 수 없으면 None."""

    steps_done: int
    minutes_left: float | None


class TrainingOfOneSeed:
    """시드 하나의 학습. 따로 띄운 Python 프로세스 하나다."""

    def __init__(self, script: Path, folder: Path, steps: int, seed: int, more_arguments: list[str]) -> None:
        self.script = script
        self.folder = folder
        self.steps = steps
        self.seed = seed
        self.more_arguments = more_arguments
        self.process = None

    def is_already_done(self) -> bool:
        return (self.folder / NAME_OF_THE_POLICY_FILE).is_file()

    def start(self) -> None:
        """학습 스크립트를 띄운다. 화면에 찍는 글은 파일로 보낸다."""
        self.folder.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            str(self.script),
            "--output",
            str(self.folder),
            "--steps",
            str(self.steps),
            "--seed",
            str(self.seed),
            *self.more_arguments,
        ]
        with (self.folder / NAME_OF_THE_SCREEN_FILE).open("w", encoding="utf-8") as file_of_the_screen:
            self.process = subprocess.Popen(command, stdout=file_of_the_screen, stderr=subprocess.STDOUT)

    def is_running(self) -> bool:
        return self.process.poll() is None

    def ended_well(self) -> bool:
        return self.process.returncode == 0 and self.is_already_done()

    def stop(self) -> None:
        """돌고 있으면 멈추고, 끝날 때까지 잠시 기다린다."""
        if self.process is not None and self.is_running():
            self.process.terminate()
            self.process.wait(timeout=SECONDS_TO_WAIT_FOR_A_STOPPED_TRAINING)

    def last_line_of_the_screen(self) -> str:
        lines = (self.folder / NAME_OF_THE_SCREEN_FILE).read_text(encoding="utf-8").split("\n")
        lines_with_text = [line for line in lines if line.strip() != ""]
        if not lines_with_text:
            return "(기록 없음)"
        return lines_with_text[-1]

    def progress(self) -> ProgressOfATraining:
        """학습이 적어 가는 표를 읽어 진행을 셈한다. 표가 아직 없거나 비어 있으면 0스텝이다."""
        file_of_the_log = self.folder / NAME_OF_THE_LOG
        if not file_of_the_log.is_file():
            return ProgressOfATraining(steps_done=0, minutes_left=None)
        with file_of_the_log.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) <= ROWS_FOR_THE_PACE:
            steps_done = 0
            if rows:
                steps_done = int(rows[-1]["steps_done"])
            return ProgressOfATraining(steps_done=steps_done, minutes_left=None)
        last_row = rows[-1]
        earlier_row = rows[-1 - ROWS_FOR_THE_PACE]
        steps_done = int(last_row["steps_done"])
        seconds_between = float(last_row["seconds_since_the_start"]) - float(earlier_row["seconds_since_the_start"])
        seconds_of_one_step = seconds_between / (steps_done - int(earlier_row["steps_done"]))
        minutes_left = (self.steps - steps_done) * seconds_of_one_step / SECONDS_PER_MINUTE
        return ProgressOfATraining(steps_done=steps_done, minutes_left=max(0.0, minutes_left))


def line_of_the_progress(minutes_since_the_start: float, trainings: list[TrainingOfOneSeed]) -> str:
    """한 줄: 지난 시간, 시드마다 몇 퍼센트인지, 도는 것 가운데 가장 늦은 것의 남은 시간."""
    parts = [f"  {minutes_since_the_start:5.1f}분"]
    longest_wait = None
    for training in trainings:
        progress = training.progress()
        parts.append(f"시드 {training.seed}: {progress.steps_done / training.steps * PERCENT:3.0f}%")
        if progress.minutes_left is not None and (longest_wait is None or progress.minutes_left > longest_wait):
            longest_wait = progress.minutes_left
    if longest_wait is not None:
        parts.append(f"남은 시간 약 {longest_wait:.0f}분")
    return " | ".join(parts)


def run_until_all_have_ended(
    waiting: list[TrainingOfOneSeed], number_at_once: int, seconds_between_lines: float
) -> list[TrainingOfOneSeed]:
    """기다리는 학습들을 정해 둔 수만큼 한꺼번에 돌린다. 모두 끝나면, 끝까지 가지 못한 것들을 돌려준다."""
    running = []
    failed = []
    started_at = time.monotonic()
    time_of_the_next_line = started_at + seconds_between_lines
    try:
        while waiting or running:
            while waiting and len(running) < number_at_once:
                training = waiting.pop(0)
                training.start()
                running.append(training)
            time.sleep(SECONDS_BETWEEN_LOOKS)
            for training in list(running):
                if training.is_running():
                    continue
                running.remove(training)
                minutes = (time.monotonic() - started_at) / SECONDS_PER_MINUTE
                if training.ended_well():
                    print(f"  {minutes:5.1f}분 | 시드 {training.seed}: 끝", flush=True)
                else:
                    failed.append(training)
                    print(f"  {minutes:5.1f}분 | 시드 {training.seed}: 끝까지 가지 못함")
            if running and time.monotonic() >= time_of_the_next_line:
                minutes = (time.monotonic() - started_at) / SECONDS_PER_MINUTE
                print(line_of_the_progress(minutes, running), flush=True)
                time_of_the_next_line += seconds_between_lines
    finally:
        for training in running:
            training.stop()
    return failed


def main() -> int:
    arguments = parsed_arguments()
    more_arguments = arguments_for_the_training(arguments.changes_of_the_settings, arguments.changes_of_the_task)
    trainings = []
    for seed in arguments.seeds:
        folder = arguments.output / f"seed_{seed}"
        trainings.append(TrainingOfOneSeed(arguments.script, folder, arguments.steps, seed, more_arguments))
    waiting = []
    for training in trainings:
        if training.is_already_done():
            print(f"  시드 {training.seed}: 이미 학습한 결과가 있음(다시 학습하지 않음)")
        else:
            waiting.append(training)
    if not waiting:
        return 0

    cores = number_of_cores()
    megabytes = available_megabytes()
    number_at_once = arguments.at_once
    if number_at_once is None:
        number_at_once = number_of_trainings_at_once(len(waiting), cores, megabytes)
    print(f"[학습 {len(waiting)}개] {arguments.script.name}, {arguments.steps:,}스텝씩, 한꺼번에 {number_at_once}개")
    print(f"  코어 {cores}개, 쓸 수 있는 메모리 {megabytes:,}MB", flush=True)
    started_at = time.monotonic()
    failed = run_until_all_have_ended(waiting, number_at_once, arguments.seconds_between_lines)
    print(f"[학습 끝] {(time.monotonic() - started_at) / SECONDS_PER_MINUTE:.1f}분")
    for training in failed:
        print(f"  시드 {training.seed}이 끝까지 가지 못했습니다: {training.last_line_of_the_screen().strip()}")
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("멈췄습니다. 돌고 있던 학습도 모두 멈췄습니다.")
        sys.exit(130)
