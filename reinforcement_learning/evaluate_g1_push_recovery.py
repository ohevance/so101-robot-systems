"""학습한 정책이 얼마나 세게 밀려도 넘어지지 않는지 평가한다(전신 균형).

기준 동작을 처음부터 따라 하다가 한 번 민다. 민다는 것은 골반의 수평 속도를 갑자기 바꾸는 것이다. 세기를 0에서
3m/s까지 늘리면서, 세기마다 8개 방향과 동작의 5개 시각에서 밀어 본다(모두 40번). 밀고 3초 뒤에도 서 있으면 성공이다.
학습할 때는 0.5m/s까지만 밀었다. 그보다 센 것은 학습한 적이 없다.

저장하는 파일(--output-directory): pushes_of_the_g1.csv(한 번 밀 때마다 한 행), pushes_of_the_g1.png(세기마다 넘어지지
않은 비율)

실행: python evaluate_g1_push_recovery.py --motions <동작.npz> [...] --policies <정책.npz> [...]
      --output-directory <폴더> [--workers 4]
"""

import argparse
import csv
import itertools
import multiprocessing
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    DOTS_PER_INCH,
)
from g1_tracking_policy import TrackingPolicy, load_policy
from g1_tracking_simulation import CONTROL_PERIOD_S, G1TrackingSimulation, load_reference_motion
from matplotlib.figure import Figure

PUSH_SPEEDS_MPS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
MAX_TRAINING_PUSH_MPS = 0.5
DIRECTION_COUNT = 8
PUSH_TIME_COUNT = 5
FIRST_PUSH_TIME_S = 1.0
STANDING_TEST_DURATION_S = 3.0
TABLE_NAME = "pushes_of_the_g1.csv"
FIGURE_NAME = "pushes_of_the_g1.png"
MOTION_COLORS = ("#257de0", "#f47230", "#191919")
FIGURE_SIZE_IN = (6.4, 4.2)
PERCENT = 100.0


@dataclass(frozen=True)
class PushTask:
    """한 번 미는 작업. 방향은 위에서 볼 때 앞(x)에서 왼쪽으로 돌아간 각도다."""

    motion: str
    motion_path: str
    policy_path: str
    speed_mps: float
    direction_deg: float
    push_time_s: float


@dataclass(frozen=True)
class PushResult:
    motion: str
    speed_mps: float
    direction_deg: float
    push_time_s: float
    is_standing: bool
    time_to_fall_s: float


def push_pelvis(simulation: G1TrackingSimulation, speed_mps: float, direction_deg: float) -> None:
    """골반의 속도를 그 방향으로 갑자기 바꾼다."""
    direction_rad = numpy.deg2rad(direction_deg)
    simulation.data.qvel[0] += speed_mps * numpy.cos(direction_rad)
    simulation.data.qvel[1] += speed_mps * numpy.sin(direction_rad)


def convert_to_frame_count(duration_s: float) -> int:
    return round(duration_s / CONTROL_PERIOD_S)


def run_push_task(task: PushTask) -> PushResult:
    simulation = G1TrackingSimulation(load_reference_motion(Path(task.motion_path)))
    return run_push_episode(simulation, load_policy(Path(task.policy_path)), task)


def run_push_episode(simulation: G1TrackingSimulation, policy: TrackingPolicy, task: PushTask) -> PushResult:
    """동작을 처음부터 따라 하다가, 정해진 시각에 밀고, 3초를 더 따라 한다."""
    simulation.reset_to_frame(0)
    for _ in range(convert_to_frame_count(task.push_time_s)):
        simulation.apply_action(policy.compute_action(simulation.build_observation()))
    push_pelvis(simulation, task.speed_mps, task.direction_deg)
    time_to_fall_s = STANDING_TEST_DURATION_S
    for frame in range(convert_to_frame_count(STANDING_TEST_DURATION_S)):
        simulation.apply_action(policy.compute_action(simulation.build_observation()))
        if simulation.has_fallen():
            time_to_fall_s = frame * CONTROL_PERIOD_S
            break
    return PushResult(
        motion=task.motion,
        speed_mps=task.speed_mps,
        direction_deg=task.direction_deg,
        push_time_s=round(task.push_time_s, 2),
        is_standing=not simulation.has_fallen(),
        time_to_fall_s=round(time_to_fall_s, 2),
    )


def make_push_tasks(motion_path: Path, policy_path: Path) -> list[PushTask]:
    """세기, 방향, 시각의 모든 조합을 만든다. 시각은 1초부터, 밀고 난 뒤의 3초가 동작 안에 들어가는 시각까지 같은
    간격으로 나눈다."""
    motion_duration_s = load_reference_motion(motion_path).frame_count * CONTROL_PERIOD_S
    push_times_s = numpy.linspace(
        FIRST_PUSH_TIME_S, motion_duration_s - STANDING_TEST_DURATION_S - 0.1, PUSH_TIME_COUNT
    )
    directions_deg = numpy.arange(DIRECTION_COUNT) * (360.0 / DIRECTION_COUNT)
    tasks = []
    for speed_mps, direction_deg, push_time_s in itertools.product(PUSH_SPEEDS_MPS, directions_deg, push_times_s):
        tasks.append(
            PushTask(
                motion=motion_path.stem,
                motion_path=str(motion_path),
                policy_path=str(policy_path),
                speed_mps=speed_mps,
                direction_deg=float(direction_deg),
                push_time_s=float(push_time_s),
            )
        )
    return tasks


def compute_standing_rates(results: Sequence[PushResult], motion: str) -> list[float]:
    """세기마다 넘어지지 않은 비율을 계산한다."""
    standing_rates = []
    for speed_mps in PUSH_SPEEDS_MPS:
        is_standing_flags = [
            result.is_standing for result in results if result.motion == motion and result.speed_mps == speed_mps
        ]
        standing_rates.append(sum(is_standing_flags) / len(is_standing_flags))
    return standing_rates


def plot_standing_rates(results: Sequence[PushResult], motion_names: Sequence[str], figure_path: Path) -> None:
    figure = Figure(figsize=FIGURE_SIZE_IN, dpi=DOTS_PER_INCH)
    panel = figure.subplots()
    panel.axvspan(0.0, MAX_TRAINING_PUSH_MPS, color=COLOR_OF_THE_GRID, alpha=0.6, label="push speeds used in training")
    for motion, color in zip(motion_names, MOTION_COLORS, strict=False):
        standing_percentages = [standing_rate * PERCENT for standing_rate in compute_standing_rates(results, motion)]
        panel.plot(
            PUSH_SPEEDS_MPS, standing_percentages, color=color, linewidth=2.0, marker="o", markersize=5, label=motion
        )
    panel.set_ylim(-2.0, 103.0)
    panel.set_xlabel("velocity change of the pelvis by the push (m/s)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.set_ylabel("still standing after 3 s (%), 40 pushes each", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
    for name in ("top", "right"):
        panel.spines[name].set_visible(False)
    panel.legend(fontsize=8.5, frameon=False)
    figure.tight_layout()
    figure.savefig(figure_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="G1을 점점 세게 밀어서, 넘어지지 않는 한계를 측정한다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", type=Path, nargs="+", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    tasks = []
    for motion_path, policy_path in zip(arguments.motions, arguments.policies, strict=True):
        tasks.extend(make_push_tasks(motion_path, policy_path))
    with multiprocessing.get_context("spawn").Pool(arguments.workers) as pool:
        results = pool.map(run_push_task, tasks, chunksize=DIRECTION_COUNT)
    table_path = arguments.output_directory / TABLE_NAME
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(PushResult.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    motion_names = [motion_path.stem for motion_path in arguments.motions]
    for motion in motion_names:
        standing_rates = compute_standing_rates(results, motion)
        rates_text = ", ".join(
            f"{speed_mps}m/s {standing_rate * PERCENT:.0f}%"
            for speed_mps, standing_rate in zip(PUSH_SPEEDS_MPS, standing_rates, strict=True)
        )
        print(f"  {motion}: {rates_text}", flush=True)
    plot_standing_rates(results, motion_names, arguments.output_directory / FIGURE_NAME)
    print(f"[균형] 저장: {arguments.output_directory}")


if __name__ == "__main__":
    main()
