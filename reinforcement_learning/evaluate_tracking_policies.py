"""G1이 기준 동작을 끝까지 따라 하는지 평가한다. 학습은 MuJoCo Warp(GPU)에서, 평가는 일반 MuJoCo(CPU)에서 한다.

동작마다 세 가지 조건에서 평가한다.
  1. 정책 없이, 기준 동작의 관절 각도를 모터에 그대로 보낸다(에피소드 1개). 균형을 잡지 않으면 어떻게 되는지 확인한다.
  2. 학습한 정책으로, 아무것도 바꾸지 않고 따라 한다(에피소드 1개).
  3. 학습한 정책으로, 바닥의 마찰과 몸통의 무게중심을 바꾸고 1~3초마다 밀면서 따라 한다(에피소드 100개).
합격 기준은 학습하기 전에 정했고, 3의 결과로 판정한다. 에피소드의 95% 이상이 끝까지 가고, 몸체 위치의 차이의 평균이
6cm 이하이면 통과다. 에피소드를 실패로 끝내는 기준은 학습하는 과제와 같다. 넘어졌을 때(몸통의 높이가 25cm 넘게
다르거나 기울기가 크게 다를 때)와, 손이나 발이 벗어났을 때(높이가 25cm 넘게 다를 때)다.

실행: python evaluate_tracking_policies.py --motions <동작.npz> [...] --policies <정책.npz> [...]
      --output-directory <폴더> [--episodes 100] [--workers 4]
"""

import argparse
import csv
import multiprocessing
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from multiprocessing.pool import Pool
from pathlib import Path

import numpy
from g1_tracking_policy import load_policy
from g1_tracking_simulation import G1TrackingSimulation, ReferenceMotion, load_reference_motion
from tracking_episodes import (
    EpisodeResult,
    run_disturbed_episode,
    run_open_loop_episode,
    run_tracking_episode,
)

MIN_COMPLETION_RATE = 0.95
MAX_BODY_POSITION_ERROR_CM = 6.0
EPISODE_TABLE_NAME = "tracking_trials.csv"
SUMMARY_TABLE_NAME = "tracking_of_the_motions.csv"
OPEN_LOOP_CONDITION = "정책 없이 각도만 보냄"
UNDISTURBED_CONDITION = "그대로"
DISTURBED_CONDITION = "밀면서"


@dataclass(frozen=True)
class EpisodeTask:
    motion_path: Path
    policy_path: Path
    seed: int


@dataclass(frozen=True)
class TrackingSummary:
    """동작 하나, 조건 하나의 결과."""

    motion: str
    condition: str
    motion_duration_s: float
    episode_count: int
    completed_count: int
    fallen_count: int
    mean_duration_s: float
    joint_error_deg: float
    body_position_error_cm: float
    verdict: str


def run_episode_task(task: EpisodeTask) -> EpisodeResult:
    """프로세스 하나가 에피소드 하나를 실행한다."""
    reference = load_reference_motion(task.motion_path)
    return run_disturbed_episode(reference, load_policy(task.policy_path), task.seed)


def compute_duration_s(reference: ReferenceMotion) -> float:
    return reference.frame_count * 0.02


def make_summary(
    motion: str, condition: str, motion_duration_s: float, results: Sequence[EpisodeResult], *, is_judged: bool
) -> TrackingSummary:
    completed_count = sum(result.is_completed for result in results)
    body_position_error_cm = float(numpy.mean([result.body_position_error_cm for result in results]))
    verdict = ""
    if is_judged:
        is_enough = completed_count >= MIN_COMPLETION_RATE * len(results)
        is_accurate = body_position_error_cm <= MAX_BODY_POSITION_ERROR_CM
        verdict = "못 미침"
        if is_enough and is_accurate:
            verdict = "통과"
    return TrackingSummary(
        motion=motion,
        condition=condition,
        motion_duration_s=motion_duration_s,
        episode_count=len(results),
        completed_count=completed_count,
        fallen_count=sum(result.has_fallen for result in results),
        mean_duration_s=float(numpy.mean([result.duration_s for result in results])),
        joint_error_deg=float(numpy.mean([result.joint_error_deg for result in results])),
        body_position_error_cm=body_position_error_cm,
        verdict=verdict,
    )


def print_summary(summary: TrackingSummary) -> None:
    print(
        f"  {summary.motion} | {summary.condition}: "
        f"끝까지 간 에피소드 {summary.completed_count} / {summary.episode_count}(넘어짐 {summary.fallen_count}), "
        f"따라 한 시간 {summary.mean_duration_s:.1f} / {summary.motion_duration_s:.1f}초, "
        f"관절 각도의 차이 {summary.joint_error_deg:.1f}도, "
        f"몸체 위치의 차이 {summary.body_position_error_cm:.1f}cm {summary.verdict}",
        flush=True,
    )


def save_rows_as_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def evaluate_policy(
    motion_path: Path, policy_path: Path, episode_count: int, pool: Pool
) -> tuple[list[TrackingSummary], list[dict[str, object]]]:
    """동작 하나와 그 동작을 학습한 정책을 세 가지 조건에서 평가한다."""
    reference = load_reference_motion(motion_path)
    motion_name = motion_path.stem
    motion_duration_s = compute_duration_s(reference)
    simulation = G1TrackingSimulation(reference)
    open_loop_results = [run_open_loop_episode(simulation)]
    undisturbed_results = [run_tracking_episode(simulation, load_policy(policy_path))]
    tasks = [EpisodeTask(motion_path, policy_path, seed) for seed in range(episode_count)]
    disturbed_results = pool.map(run_episode_task, tasks, chunksize=1)
    summaries = [
        make_summary(motion_name, OPEN_LOOP_CONDITION, motion_duration_s, open_loop_results, is_judged=False),
        make_summary(motion_name, UNDISTURBED_CONDITION, motion_duration_s, undisturbed_results, is_judged=False),
        make_summary(motion_name, DISTURBED_CONDITION, motion_duration_s, disturbed_results, is_judged=True),
    ]
    episode_rows = []
    for seed, result in enumerate(disturbed_results):
        episode_rows.append({"motion": motion_name, "seed": seed, **asdict(result)})
    return summaries, episode_rows


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G1이 기준 동작을 끝까지 따라 하는지 평가한다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", type=Path, nargs="+", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    arguments = read_arguments()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    summaries = []
    episode_rows = []
    print("[평가] 밀면서 실행한 에피소드의 95% 이상이 끝까지 가고, 몸체 위치의 차이가 평균 6cm 이하면 통과", flush=True)
    with multiprocessing.get_context("spawn").Pool(arguments.workers) as pool:
        for motion_path, policy_path in zip(arguments.motions, arguments.policies, strict=True):
            motion_summaries, motion_rows = evaluate_policy(motion_path, policy_path, arguments.episodes, pool)
            for summary in motion_summaries:
                print_summary(summary)
            summaries.extend(motion_summaries)
            episode_rows.extend(motion_rows)
    save_rows_as_csv(arguments.output_directory / EPISODE_TABLE_NAME, episode_rows)
    save_rows_as_csv(arguments.output_directory / SUMMARY_TABLE_NAME, [asdict(summary) for summary in summaries])


if __name__ == "__main__":
    main()
