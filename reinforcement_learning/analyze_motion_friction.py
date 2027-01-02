"""동작을 따라 하는 데 필요한 마찰 계수를 학습하기 전에 계산하고, 실패한 에피소드가 바닥 때문인지 확인한다.

이유: 살사 춤을 따라 하는 정책은 2배로 더 학습해도 기준에 못 미쳤다. 원인이 학습량인지, 정책인지, 동작인지 구분해야
한다.

원리: 몸의 무게중심을 수평으로 가속하려면 바닥이 발을 그만큼 수평으로 밀어야 한다. 바닥이 수평으로 미는 힘은 '마찰
계수 x 위로 받치는 힘'을 넘지 못한다. 그래서 동작을 그대로 따라 하는 데 필요한 마찰 계수는 다음 값 이상이다.
    무게중심의 수평 가속도 / (중력 가속도 + 무게중심의 수직 가속도)
바닥의 마찰 계수가 그보다 작으면, 어떤 정책도 그 순간을 그대로 따라 할 수 없다. 발이 미끄러진다.

저장하는 파일(--output-directory):
  friction_the_motions_need.csv   동작마다, 필요한 마찰 계수의 최댓값과 그 시각
  trials_on_the_floors.csv        에피소드마다, 바닥의 마찰 계수와 끝까지 갔는지(--episodes를 주면)
  friction_and_the_trials.png     왼쪽은 시간에 따라 필요한 마찰 계수. 오른쪽은 마찰이 가장 많이 필요한 동작에서,
                                  에피소드마다 바닥의 마찰 계수와 따라 한 시간

실행: python analyze_motion_friction.py --motions <동작.npz> [...] [--episodes <이름=tracking_trials.csv> ...]
      --output-directory <폴더>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    DOTS_PER_INCH,
)
from evaluate_g1_push_recovery import MOTION_COLORS
from g1_tracking_simulation import CONTROL_PERIOD_S, G1TrackingSimulation, ReferenceMotion, load_reference_motion
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from required_friction import compute_required_friction
from tracking_episodes import MAX_FLOOR_FRICTION, MIN_FLOOR_FRICTION, EpisodeDisturbances

# 에피소드를 바닥의 마찰 계수에 따라 둘로 나누는 값. 살사 춤에서 실패한 에피소드가 이 값 이하에 몰려 있다.
SLIPPERY_FLOOR_FRICTION = 0.45
SUMMARY_TABLE_NAME = "friction_the_motions_need.csv"
EPISODE_TABLE_NAME = "trials_on_the_floors.csv"
FIGURE_NAME = "friction_and_the_trials.png"
FIGURE_SIZE_IN = (11.0, 4.2)
COMPLETED_EPISODE_COLOR = "#1a7f3c"
FAILED_EPISODE_COLOR = "#c62828"


@dataclass(frozen=True)
class MotionFriction:
    motion: str
    duration_s: float
    max_required_friction: float
    max_friction_time_s: float


@dataclass(frozen=True)
class FloorEpisode:
    policy: str
    motion: str
    seed: int
    floor_friction: float
    is_completed: bool
    duration_s: float


def compute_center_of_mass_positions_m(reference: ReferenceMotion) -> numpy.ndarray:
    """기준 동작의 자세 그대로일 때, 온몸의 무게중심의 위치를 프레임마다 계산한다."""
    simulation = G1TrackingSimulation(reference)
    robot_root_body_id = 1
    center_positions_m = numpy.zeros((reference.frame_count, 3))
    for frame in range(reference.frame_count):
        simulation.reset_to_frame(frame)
        mujoco.mj_comPos(simulation.model, simulation.data)
        center_positions_m[frame] = simulation.data.subtree_com[robot_root_body_id]
    return center_positions_m


def get_floor_friction(reference: ReferenceMotion, seed: int) -> float:
    """그 시드의 에피소드에서 쓴 바닥의 마찰 계수를 구한다. 시드가 같으면 에피소드도 같으므로 다시 만들면 된다."""
    return EpisodeDisturbances(G1TrackingSimulation(reference), seed).floor_friction


def load_floor_episodes(policy_name: str, path: Path, references: dict[str, ReferenceMotion]) -> list[FloorEpisode]:
    """tracking_trials.csv를 읽고, 에피소드마다 바닥의 마찰 계수를 붙인다."""
    episodes = []
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["motion"] not in references:
                continue
            seed = int(row["seed"])
            episodes.append(
                FloorEpisode(
                    policy=policy_name,
                    motion=row["motion"],
                    seed=seed,
                    floor_friction=get_floor_friction(references[row["motion"]], seed),
                    is_completed=row["is_completed"] == "True",
                    duration_s=float(row["duration_s"]),
                )
            )
    return episodes


def print_completions_by_floor(episodes: list[FloorEpisode]) -> None:
    for policy, motion in dict.fromkeys((episode.policy, episode.motion) for episode in episodes):
        completion_texts = []
        for floor_name, is_slippery in ((f"마찰 계수 {SLIPPERY_FLOOR_FRICTION} 이하", True), ("그보다 큰 바닥", False)):
            completions = []
            for episode in episodes:
                is_on_slippery_floor = episode.floor_friction <= SLIPPERY_FLOOR_FRICTION
                if (episode.policy, episode.motion) == (policy, motion) and is_on_slippery_floor == is_slippery:
                    completions.append(episode.is_completed)
            completion_texts.append(f"{floor_name}: 끝까지 간 에피소드 {sum(completions)} / {len(completions)}")
        print(f"[에피소드] {policy} | {motion} | " + " | ".join(completion_texts))


def save_rows_as_csv(rows: Sequence[MotionFriction | FloorEpisode], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def style_axes(axes: Axes, title: str) -> None:
    axes.set_title(title, color=COLOR_OF_THE_TEXT, loc="left", fontsize=11)
    axes.grid(color=COLOR_OF_THE_GRID)
    axes.set_axisbelow(True)
    axes.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT)
    for spine in axes.spines.values():
        spine.set_visible(False)


def plot_friction_and_episodes(
    required_friction_by_motion: dict[str, numpy.ndarray], episodes: list[FloorEpisode], path: Path
) -> None:
    figure = Figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    left, right = figure.subplots(1, 2, width_ratios=(3, 2))
    style_axes(left, "Friction required to follow the motion exactly")
    left.axhspan(MIN_FLOOR_FRICTION, MAX_FLOOR_FRICTION, color="#dddddd", alpha=0.5, label="floors of the episodes")
    for color, (motion, required_friction) in zip(MOTION_COLORS, required_friction_by_motion.items(), strict=False):
        times_s = numpy.arange(len(required_friction)) * CONTROL_PERIOD_S
        left.plot(times_s, required_friction, color=color, linewidth=1.6, label=motion)
    left.set_xlabel("time (s)")
    left.set_ylabel("friction coefficient")
    left.legend(frameon=False, loc="upper right")
    max_friction_by_motion = {
        motion: float(required_friction.max()) for motion, required_friction in required_friction_by_motion.items()
    }
    hardest = max(max_friction_by_motion, key=max_friction_by_motion.get)
    style_axes(right, f"Episodes of {hardest} with pushes")
    for is_completed, color, episode_label in (
        (True, COMPLETED_EPISODE_COLOR, "completed"),
        (False, FAILED_EPISODE_COLOR, "not completed"),
    ):
        shown_episodes = [
            episode for episode in episodes if episode.motion == hardest and episode.is_completed == is_completed
        ]
        floor_frictions = [episode.floor_friction for episode in shown_episodes]
        right.scatter(
            floor_frictions,
            [episode.duration_s for episode in shown_episodes],
            s=26,
            color=color,
            label=episode_label,
            edgecolors="white",
        )
    right.axvline(SLIPPERY_FLOOR_FRICTION, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle="--", linewidth=1.0)
    right.set_xlabel("floor friction coefficient")
    right.set_ylabel("episode duration (s)")
    right.legend(frameon=False, loc="center right")
    figure.savefig(path, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="동작에 필요한 마찰 계수를 계산하고, 에피소드마다의 바닥과 비교한다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--episodes", nargs="*", default=[], help="이름=tracking_trials.csv")
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    references = {path.stem: load_reference_motion(path) for path in arguments.motions}
    required_friction_by_motion, rows = {}, []
    for motion, reference in references.items():
        required_friction = compute_required_friction(compute_center_of_mass_positions_m(reference), CONTROL_PERIOD_S)
        required_friction_by_motion[motion] = required_friction
        max_friction_frame = int(numpy.argmax(required_friction))
        max_friction_time_s = round(max_friction_frame * CONTROL_PERIOD_S, 2)
        rows.append(
            MotionFriction(
                motion=motion,
                duration_s=round(reference.frame_count * CONTROL_PERIOD_S, 2),
                max_required_friction=round(float(required_friction[max_friction_frame]), 3),
                max_friction_time_s=max_friction_time_s,
            )
        )
        print(
            f"[동작] {motion} | 그대로 따라 하는 데 필요한 마찰 계수 {required_friction[max_friction_frame]:.2f}"
            f"({max_friction_time_s}초)"
        )
    save_rows_as_csv(rows, arguments.output_directory / SUMMARY_TABLE_NAME)
    episodes = []
    for name_and_path in arguments.episodes:
        policy_name, _, path = name_and_path.partition("=")
        episodes += load_floor_episodes(policy_name, Path(path), references)
    if episodes:
        print_completions_by_floor(episodes)
        save_rows_as_csv(episodes, arguments.output_directory / EPISODE_TABLE_NAME)
    plot_friction_and_episodes(required_friction_by_motion, episodes, arguments.output_directory / FIGURE_NAME)


if __name__ == "__main__":
    main()
