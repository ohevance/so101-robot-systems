"""G1이 기준 동작을 끝까지 따라 하는가를 시험한다. 학습은 MuJoCo Warp(GPU)에서, 시험은 보통의 MuJoCo(CPU)에서 한다.

동작마다 셋을 잰다.
  1. 정책 없이, 기준 동작의 관절 각도를 모터에 그대로 보냄(한 번). 균형을 잡지 않으면 어떻게 되는지 본다.
  2. 학습한 정책으로 그대로 따라 함(한 번).
  3. 학습한 정책으로, 바닥의 마찰과 몸통의 무게중심을 바꾸고 1~3초마다 밀면서 따라 함(100번).
기준(학습하기 전에 정함)은 3에서 본다: 100번 가운데 95번 이상 끝까지 가고, 몸체의 자리 어긋남의 평균이 6cm 이하.
끝까지 가지 못한 것으로 보는 한계는 학습하는 과제와 같다: 넘어짐(몸통의 높이가 25cm 넘게, 또는 기울기가 크게 어긋남),
손발이 벗어남(손이나 발의 높이가 25cm 넘게 어긋남).

실행: python try_the_tracking_policies.py --motions <동작.npz> [...] --policies <정책.npz> [...]
      --output-folder <폴더> [--trials 100] [--workers 4]
"""

import argparse
import csv
import multiprocessing
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from multiprocessing.pool import Pool
from pathlib import Path

import numpy
from g1_that_tracks_a_motion import G1ThatTracksAMotion, ReferenceMotion, load_the_reference
from tracking_policy_of_the_g1 import load_the_policy
from trials_of_the_tracking import (
    ResultOfATrial,
    send_only_the_angles,
    track_the_motion,
    track_the_motion_while_pushed,
)

LEAST_SHARE_THAT_REACHES_THE_END = 0.95
LARGEST_ERROR_OF_THE_PLACES_IN_CENTIMETERS = 6.0
NAME_OF_THE_TABLE_OF_THE_TRIALS = "tracking_trials.csv"
NAME_OF_THE_TABLE_OF_THE_MOTIONS = "tracking_of_the_motions.csv"
WITHOUT_A_POLICY = "정책 없이 각도만 보냄"
AS_IT_IS = "그대로"
WHILE_PUSHED = "밀면서"


@dataclass(frozen=True)
class WorkOfATrial:
    file_of_the_motion: Path
    file_of_the_policy: Path
    seed: int


@dataclass(frozen=True)
class SummaryOfAMotion:
    """동작 하나, 조건 하나의 결과."""

    motion: str
    condition: str
    seconds_of_the_motion: float
    trials: int
    reached_the_end: int
    fallen: int
    average_seconds: float
    error_of_the_joints_in_degrees: float
    error_of_the_places_in_centimeters: float
    passes: str


def trial_of(work: WorkOfATrial) -> ResultOfATrial:
    """작업 프로세스 하나가 시도 하나를 한다."""
    reference = load_the_reference(work.file_of_the_motion)
    return track_the_motion_while_pushed(reference, load_the_policy(work.file_of_the_policy), work.seed)


def seconds_of(reference: ReferenceMotion) -> float:
    return reference.number_of_frames * 0.02


def summary_of(
    motion: str, condition: str, seconds: float, results: Sequence[ResultOfATrial], *, is_judged: bool
) -> SummaryOfAMotion:
    reached = sum(result.reached_the_end for result in results)
    error_of_the_places = float(numpy.mean([result.error_of_the_places_in_centimeters for result in results]))
    passes = ""
    if is_judged:
        is_enough = reached >= LEAST_SHARE_THAT_REACHES_THE_END * len(results)
        is_close = error_of_the_places <= LARGEST_ERROR_OF_THE_PLACES_IN_CENTIMETERS
        passes = "못 미침"
        if is_enough and is_close:
            passes = "통과"
    return SummaryOfAMotion(
        motion=motion,
        condition=condition,
        seconds_of_the_motion=seconds,
        trials=len(results),
        reached_the_end=reached,
        fallen=sum(result.has_fallen for result in results),
        average_seconds=float(numpy.mean([result.seconds for result in results])),
        error_of_the_joints_in_degrees=float(numpy.mean([result.error_of_the_joints_in_degrees for result in results])),
        error_of_the_places_in_centimeters=error_of_the_places,
        passes=passes,
    )


def print_the_summary(summary: SummaryOfAMotion) -> None:
    print(
        f"  {summary.motion} | {summary.condition}: 끝까지 {summary.reached_the_end} / {summary.trials}"
        f"(넘어짐 {summary.fallen}), "
        f"버틴 시간 {summary.average_seconds:.1f} / {summary.seconds_of_the_motion:.1f}초, "
        f"관절의 어긋남 {summary.error_of_the_joints_in_degrees:.1f}도, "
        f"몸체의 자리 어긋남 {summary.error_of_the_places_in_centimeters:.1f}cm {summary.passes}",
        flush=True,
    )


def save_the_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def try_a_policy(
    motion_path: Path, policy_path: Path, trials: int, pool: Pool
) -> tuple[list[SummaryOfAMotion], list[dict[str, object]]]:
    """동작 하나와 그 정책으로 세 가지를 잰다."""
    reference = load_the_reference(motion_path)
    name = motion_path.stem
    seconds = seconds_of(reference)
    robot = G1ThatTracksAMotion(reference)
    without_a_policy = [send_only_the_angles(robot)]
    as_it_is = [track_the_motion(robot, load_the_policy(policy_path))]
    works = [WorkOfATrial(motion_path, policy_path, seed) for seed in range(trials)]
    while_pushed = pool.map(trial_of, works, chunksize=1)
    summaries = [
        summary_of(name, WITHOUT_A_POLICY, seconds, without_a_policy, is_judged=False),
        summary_of(name, AS_IT_IS, seconds, as_it_is, is_judged=False),
        summary_of(name, WHILE_PUSHED, seconds, while_pushed, is_judged=True),
    ]
    rows = []
    for seed, result in enumerate(while_pushed):
        rows.append({"motion": name, "seed": seed, **asdict(result)})
    return summaries, rows


def read_the_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G1이 기준 동작을 끝까지 따라 하는지 시험합니다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", type=Path, nargs="+", required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    arguments = read_the_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    summaries = []
    rows = []
    print("[시험] 밀면서 한 시도의 95% 이상이 끝까지 가고, 몸체의 자리 어긋남이 평균 6cm 이하면 통과", flush=True)
    with multiprocessing.get_context("spawn").Pool(arguments.workers) as pool:
        for motion_path, policy_path in zip(arguments.motions, arguments.policies, strict=True):
            of_this_motion, rows_of_this_motion = try_a_policy(motion_path, policy_path, arguments.trials, pool)
            for summary in of_this_motion:
                print_the_summary(summary)
            summaries.extend(of_this_motion)
            rows.extend(rows_of_this_motion)
    save_the_rows(arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_TRIALS, rows)
    save_the_rows(
        arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_MOTIONS, [asdict(summary) for summary in summaries]
    )


if __name__ == "__main__":
    main()
