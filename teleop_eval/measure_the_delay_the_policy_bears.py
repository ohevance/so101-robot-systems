"""정책이 지연을 얼마나 견디는지, 앞을 내다보면 얼마나 나아지는지 잰다. 지연마다 같은 시도들을 두 정책으로 돌린다.

  sees_the_moment   그림이 찍힌 순간의 팔을 그대로 본다(지연을 모른다)
  looks_ahead       목표가 모터에 닿을 때의 팔을 셈해서 본다

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/measure_the_delay_the_policy_bears.py
          --policy <student.pt> --folder <결과를 둘 폴더> [--trials-on-each-place 10] [--delays-ms 0 10 20 30 40 60]

목표는 ROS 2의 제어기처럼 정한 속도(rad/s)까지만 옮긴다(--largest-speeds, 보통 2 2 2 2 2 5).
"""

import argparse
import csv
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from camera_policy_of_the_arm import load_the_camera_policy, range_of_the_targets_in_the_training
from motion_of_the_arm_ahead import MotionOfTheArmAhead
from pictures_of_the_pick_task import PicturesOfThePickTask
from policy_behind_a_delay import TableBehindADelay, WhatStandsBetween
from policy_that_looks_ahead import PolicyOfTheRunningArm, PolicyThatLooksAhead, PolicyThatSeesTheMoment
from so101_pick_environments import NUMBER_OF_JOINTS
from so101_pick_policy import TrialToRun, trials_of_the_evaluation
from so101_table_environment import (
    SECONDS_OF_ONE_PHYSICS_STEP,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)

SEES_THE_MOMENT = "sees_the_moment"
LOOKS_AHEAD = "looks_ahead"
WAYS = (SEES_THE_MOMENT, LOOKS_AHEAD)
MILLISECONDS_IN_A_SECOND = 1000.0
USUAL_DELAYS_MS = (0, 10, 20, 30, 40, 60)
# so101_bringup/config/controllers.yaml의 값과 같다.
SPEEDS_OF_THE_CONTROLLER = (2.0, 2.0, 2.0, 2.0, 2.0, 5.0)
PERCENT_IN_ONE = 100


@dataclass(frozen=True)
class WorkForAProcess:
    """한 프로세스가 맡는 시도들. numbers는 시도의 번호(1부터)다."""

    file_of_the_policy: Path
    way: str
    delay_ms: int
    largest_speeds: tuple[float, ...]
    numbers: tuple[int, ...]
    trials: tuple[TrialToRun, ...]


@dataclass(frozen=True)
class RowOfTheTable:
    way: str
    delay_ms: int
    number: int
    number_of_the_place: int
    is_success: bool
    seconds: float


@dataclass(frozen=True)
class SummaryOfADelay:
    way: str
    delay_ms: int
    trials: int
    successes: int
    share_of_successes: float
    lowest_share_of_a_place: float
    # 성공한 시도에 걸린 시간의 평균. 성공이 하나도 없으면 비어 있다.
    mean_seconds_of_the_successes: float | None


def physics_steps_in(delay_ms: int) -> int:
    """물리 스텝(1/300초)의 배수가 아닌 지연은 가장 가까운 스텝으로 옮긴다."""
    return round(delay_ms / (SECONDS_OF_ONE_PHYSICS_STEP * MILLISECONDS_IN_A_SECOND))


def policy_for(work: WorkForAProcess) -> PolicyOfTheRunningArm:
    policy = load_the_camera_policy(work.file_of_the_policy, range_of_the_targets_in_the_training())
    if work.way == LOOKS_AHEAD:
        return PolicyThatLooksAhead(policy, MotionOfTheArmAhead(work.largest_speeds, motors=None))
    return PolicyThatSeesTheMoment(policy)


def run_the_trials_of(work: WorkForAProcess) -> list[RowOfTheTable]:
    # 프로세스가 코어마다 하나씩 돈다. 신경망까지 여러 코어를 쓰면 서로 빼앗는다.
    torch.set_num_threads(1)
    policy = policy_for(work)
    environment = So101TableEnvironment(build_the_model_of_the_environment())
    pictures = PicturesOfThePickTask(environment.model)
    between = WhatStandsBetween(physics_steps_in(work.delay_ms), work.largest_speeds)
    table = TableBehindADelay(environment, pictures, between)
    rows = []
    for number, trial in zip(work.numbers, work.trials, strict=True):
        outcome = table.run(policy, trial)
        rows.append(
            RowOfTheTable(
                way=work.way,
                delay_ms=work.delay_ms,
                number=number,
                number_of_the_place=trial.number_of_the_place,
                is_success=outcome.is_success,
                seconds=round(outcome.seconds, 3),
            )
        )
    pictures.close()
    return rows


def work_for_every_process(
    arguments: argparse.Namespace, trials: Sequence[TrialToRun], way: str, delay_ms: int
) -> list[WorkForAProcess]:
    """시도를 번호대로 돌아가며 나눈다. 한 자리의 시도가 한 프로세스에 몰리지 않는다."""
    work = []
    for first in range(min(arguments.processes, len(trials))):
        numbers = tuple(range(first + 1, len(trials) + 1, arguments.processes))
        work.append(
            WorkForAProcess(
                file_of_the_policy=arguments.policy,
                way=way,
                delay_ms=delay_ms,
                largest_speeds=tuple(arguments.largest_speeds),
                numbers=numbers,
                trials=tuple(trials[number - 1] for number in numbers),
            )
        )
    return work


def summary_of(rows: Sequence[RowOfTheTable]) -> SummaryOfADelay:
    """방법과 지연이 같은 줄들을 한 줄로 줄인다."""
    successes_of_the_places: dict[int, list[bool]] = {}
    for row in rows:
        successes_of_the_places.setdefault(row.number_of_the_place, []).append(row.is_success)
    shares_of_the_places = [sum(successes) / len(successes) for successes in successes_of_the_places.values()]
    seconds_of_the_successes = [row.seconds for row in rows if row.is_success]
    successes = len(seconds_of_the_successes)
    mean_seconds = None
    if successes > 0:
        mean_seconds = round(sum(seconds_of_the_successes) / successes, 2)
    return SummaryOfADelay(
        way=rows[0].way,
        delay_ms=rows[0].delay_ms,
        trials=len(rows),
        successes=successes,
        share_of_successes=round(successes / len(rows), 4),
        lowest_share_of_a_place=round(min(shares_of_the_places), 4),
        mean_seconds_of_the_successes=mean_seconds,
    )


def write_the_table(path: Path, rows: Sequence[object]) -> None:
    names = [field.name for field in fields(rows[0])]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def arguments_from_the_command() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="정책이 지연을 얼마나 견디는지 잰다")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--trials-on-each-place", type=int, default=10)
    parser.add_argument("--delays-ms", type=int, nargs="+", default=USUAL_DELAYS_MS)
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS)
    parser.add_argument("--largest-speeds", type=float, nargs=NUMBER_OF_JOINTS, default=SPEEDS_OF_THE_CONTROLLER)
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    return parser.parse_args()


def number_of(row: RowOfTheTable) -> int:
    return row.number


def main() -> None:
    arguments = arguments_from_the_command()
    arguments.folder.mkdir(parents=True, exist_ok=True)
    trials = trials_of_the_evaluation(arguments.trials_on_each_place)
    every_row = []
    summaries = []
    with ProcessPoolExecutor(arguments.processes) as processes:
        for delay_ms in arguments.delays_ms:
            for way in arguments.ways:
                rows = []
                work = work_for_every_process(arguments, trials, way, delay_ms)
                for rows_of_a_process in processes.map(run_the_trials_of, work):
                    rows.extend(rows_of_a_process)
                rows.sort(key=number_of)
                every_row.extend(rows)
                summary = summary_of(rows)
                summaries.append(summary)
                print(line_about(summary), flush=True)
    write_the_table(arguments.folder / "delay_trials.csv", every_row)
    write_the_table(arguments.folder / "delay_summary.csv", summaries)


def line_about(summary: SummaryOfADelay) -> str:
    names_of_the_ways = {SEES_THE_MOMENT: "찍힌 순간의 팔을 봄", LOOKS_AHEAD: "닿을 때의 팔을 셈함"}
    return (
        f"지연 {summary.delay_ms}ms, {names_of_the_ways[summary.way]}: 성공 {summary.successes}/{summary.trials}"
        f" ({summary.share_of_successes * PERCENT_IN_ONE:.1f}%),"
        f" 가장 낮은 자리 {summary.lowest_share_of_a_place * PERCENT_IN_ONE:.0f}%,"
        f" 성공한 시도의 평균 {summary.mean_seconds_of_the_successes}초"
    )


if __name__ == "__main__":
    main()
