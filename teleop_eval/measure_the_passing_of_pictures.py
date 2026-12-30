"""카메라 장면을 다른 프로세스로 넘기는 세 방법의 지연, 처리량, 느린 읽는 쪽과 바쁜 PC의 영향을 잰다.

세 방법은 링의 슬롯을 빌려 쓰기(borrowing), 링에 복사해 넣고 꺼내기(copying), 유닉스 소켓으로 보내기(socket)다.
보내는 프로세스와 받는 프로세스는 C++ 프로그램 pass_pictures(teleop_eval/picture_ring/measurements)다. 이 스크립트는
둘을 띄워 기록 파일을 모은다. 방법마다 도는 때가 달라 생기는 차이를 줄이려고, 판을 여러 번 돌며 순서를 바꾼다.

실행: python teleop_eval/measure_the_passing_of_pictures.py --folder <결과 폴더>
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from shared_pictures import folder_of_the_build

WAYS = ("borrowing", "copying", "socket")
BYTES_PER_PIXEL = 3
PICTURES_PER_SECOND_OF_THE_CAMERA = 30
WITHOUT_PAUSE = 0
LONGEST_RUN_SECONDS = 120.0
HEAD_OF_THE_TABLE_OF_RUNS = (
    "part",
    "round",
    "way",
    "height",
    "width",
    "role",
    "raw_clock_ns",
    "ordinary_clock_ns",
    "processor_ns",
    "report",
)


@dataclass(frozen=True)
class SizeOfAPicture:
    height: int
    width: int


SIZES = (SizeOfAPicture(480, 640), SizeOfAPicture(720, 1280), SizeOfAPicture(1080, 1920))
SMALLEST_SIZE, MIDDLE_SIZE, LARGEST_SIZE = SIZES


@dataclass(frozen=True)
class PartOfTheMeasurement:
    """재는 것 한 가지. 판마다 크기와 방법의 모든 짝을 한 번씩 돈다."""

    name: str
    sizes: tuple[SizeOfAPicture, ...]
    rounds: int
    pictures_in_a_run: int
    pictures_per_second: int
    time_the_receiver_holds_a_picture_ms: int
    busy_processes_for_each_core: int


# 지연: 카메라 한 대의 빠르기로 크기마다 1,000장(판 넷에 250장씩). p99를 말하려면 가장 늦은 1%가 열 장은 있어야 한다.
LATENCY = PartOfTheMeasurement(
    name="latency",
    sizes=SIZES,
    rounds=4,
    pictures_in_a_run=250,
    pictures_per_second=PICTURES_PER_SECOND_OF_THE_CAMERA,
    time_the_receiver_holds_a_picture_ms=0,
    busy_processes_for_each_core=0,
)
# 바쁜 PC: 코어마다 쉬지 않고 도는 다른 프로세스를 하나씩 두고 가장 큰 장면을 넘긴다. 로봇의 PC에서는 추론이 코어를
# 쓴다.
LATENCY_ON_A_BUSY_COMPUTER = PartOfTheMeasurement(
    name="latency_on_a_busy_computer",
    sizes=(LARGEST_SIZE,),
    rounds=4,
    pictures_in_a_run=250,
    pictures_per_second=PICTURES_PER_SECOND_OF_THE_CAMERA,
    time_the_receiver_holds_a_picture_ms=0,
    busy_processes_for_each_core=1,
)
# 처리량: 쉬지 않고 보낸다. 받는 쪽이 온전히 읽은 장면을 센다.
THROUGHPUT = PartOfTheMeasurement(
    name="throughput",
    sizes=SIZES,
    rounds=4,
    pictures_in_a_run=3000,
    pictures_per_second=WITHOUT_PAUSE,
    time_the_receiver_holds_a_picture_ms=0,
    busy_processes_for_each_core=0,
)
# 느린 읽는 쪽: 추론처럼 장면 하나를 100ms 쥐고 있는 동안 카메라가 제때 장면을 내는가.
SLOW_RECEIVER = PartOfTheMeasurement(
    name="slow_receiver",
    sizes=(MIDDLE_SIZE,),
    rounds=2,
    pictures_in_a_run=150,
    pictures_per_second=PICTURES_PER_SECOND_OF_THE_CAMERA,
    time_the_receiver_holds_a_picture_ms=100,
    busy_processes_for_each_core=0,
)
EVERY_PART = (LATENCY, LATENCY_ON_A_BUSY_COMPUTER, THROUGHPUT, SLOW_RECEIVER)


@dataclass(frozen=True)
class RunToDo:
    part: PartOfTheMeasurement
    number_of_the_round: int
    way: str
    size: SizeOfAPicture

    def report_name(self, role: str) -> str:
        return f"{self.part.name}_{self.way}_{self.size.height}_{self.number_of_the_round}_{role}.csv"


@dataclass(frozen=True)
class TimesOfAProcess:
    raw_clock_ns: int
    ordinary_clock_ns: int
    processor_ns: int


def path_of_the_program() -> Path:
    return folder_of_the_build().resolve() / "measurements" / "pass_pictures"


def ways_in_the_order_of(number_of_the_round: int) -> list[str]:
    """판마다 처음 도는 방법이 다르다."""
    first = number_of_the_round % len(WAYS)
    return list(WAYS[first:] + WAYS[:first])


def runs_of(part: PartOfTheMeasurement) -> list[RunToDo]:
    runs = []
    for number_of_the_round in range(part.rounds):
        for size in part.sizes:
            for way in ways_in_the_order_of(number_of_the_round):
                runs.append(RunToDo(part, number_of_the_round, way, size))
    return runs


def command_for(run: RunToDo, role: str, program: Path, folder: Path) -> list[str]:
    values = {
        "--role": role,
        "--way": run.way,
        "--name": f"passing_of_pictures_{os.getpid()}",
        "--height": run.size.height,
        "--width": run.size.width,
        "--bytes-per-pixel": BYTES_PER_PIXEL,
        "--pictures": run.part.pictures_in_a_run,
        "--pictures-per-second": run.part.pictures_per_second,
        "--hold-ms": run.part.time_the_receiver_holds_a_picture_ms,
        "--report": folder / run.report_name(role),
    }
    command = [str(program)]
    for name, value in values.items():
        command.extend([name, str(value)])
    return command


def times_in_the_line(line: str) -> TimesOfAProcess:
    """'raw_clock_ns=... ordinary_clock_ns=... processor_ns=...' 한 줄을 읽는다."""
    numbers = {}
    for word in line.split():
        name, _, number = word.partition("=")
        numbers[name] = int(number)
    return TimesOfAProcess(**numbers)


@contextmanager
def every_core_kept_busy(processes_for_each_core: int) -> Iterator[None]:
    """그 수만큼 쉬지 않고 도는 프로세스를 코어마다 띄워 두고, 끝나면 멈춘다."""
    processes = []
    for _ in range(processes_for_each_core * os.cpu_count()):
        processes.append(subprocess.Popen([sys.executable, "-c", "while True: pass"]))
    try:
        yield
    finally:
        for process in processes:
            process.kill()
            process.wait()


def times_of_both_processes(run: RunToDo, program: Path, folder: Path) -> dict[str, TimesOfAProcess]:
    """보내는 쪽과 받는 쪽을 함께 띄우고, 둘이 끝나면 저마다 쓴 시간을 돌려준다."""
    processes = {}
    for role in ("send", "receive"):
        processes[role] = subprocess.Popen(
            command_for(run, role, program, folder), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    times = {}
    for role, process in processes.items():
        printed, errors = process.communicate(timeout=LONGEST_RUN_SECONDS)
        if process.returncode != 0:
            raise RuntimeError(f"{run.report_name(role)}: {errors.strip()}")
        times[role] = times_in_the_line(printed)
    return times


def row_of_a_process(run: RunToDo, role: str, times: TimesOfAProcess) -> list[str | int]:
    return [
        run.part.name,
        run.number_of_the_round,
        run.way,
        run.size.height,
        run.size.width,
        role,
        times.raw_clock_ns,
        times.ordinary_clock_ns,
        times.processor_ns,
        run.report_name(role),
    ]


def do_every_run(runs: list[RunToDo], program: Path, folder: Path) -> list[list[str | int]]:
    rows = []
    start = time.monotonic()
    for number, run in enumerate(runs, start=1):
        with every_core_kept_busy(run.part.busy_processes_for_each_core):
            times = times_of_both_processes(run, program, folder)
        for role, times_of_the_role in times.items():
            rows.append(row_of_a_process(run, role, times_of_the_role))
        print(
            f"  {number:2d}/{len(runs)} {run.part.name} {run.size.width}x{run.size.height} {run.way}"
            f" (처음부터 {time.monotonic() - start:.0f}초)",
            flush=True,
        )
    return rows


def write_the_table_of_runs(rows: list[list[str | int]], file: Path) -> None:
    with file.open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(HEAD_OF_THE_TABLE_OF_RUNS)
        writer.writerows(rows)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="장면을 넘기는 세 방법을 잰다.")
    parser.add_argument("--folder", type=Path, required=True, help="기록을 둘 폴더. 없으면 만든다")
    return parser.parse_args()


def main() -> None:
    arguments = parsed_arguments()
    program = path_of_the_program()
    if not program.is_file():
        sys.exit(f"{program}이 없다. teleop_eval/picture_ring을 cmake --preset release로 먼저 빌드한다")
    arguments.folder.mkdir(parents=True, exist_ok=True)
    runs = []
    for part in EVERY_PART:
        runs.extend(runs_of(part))
    rows = do_every_run(runs, program, arguments.folder)
    write_the_table_of_runs(rows, arguments.folder / "runs.csv")
    print(f"기록: {arguments.folder} (실행 {len(runs)}번)")


if __name__ == "__main__":
    main()
