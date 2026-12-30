"""동작이 바닥의 마찰을 얼마나 요구하는지 배우기 전에 셈하고, 떨어진 시도가 바닥 때문인지 본다.

왜: 살사 춤의 정책은 두 배로 더 배워도 기준에 못 미쳤다. 까닭이 배운 양인지, 정책인지, 동작인지 가려야 한다.

원리: 몸의 무게중심을 옆으로 빠르게 하려면 바닥이 발을 그만큼 옆으로 밀어야 한다. 바닥이 옆으로 미는 힘은
'마찰 x 위로 받치는 힘'을 넘지 못한다. 그래서 동작을 그대로 따라 하는 데 드는 마찰은
    무게중심의 옆 가속도 / (중력 + 무게중심의 위 가속도)
이상이다. 바닥의 마찰이 그보다 작으면, 어떤 정책도 그 순간을 그대로 따라 할 수 없다. 발이 미끄러진다.

남기는 것(--output-folder):
  friction_the_motions_need.csv   동작마다, 가장 큰 때의 마찰과 그때의 초
  trials_on_the_floors.csv        시도마다, 바닥의 마찰과 끝까지 갔는지(--trials를 주면)
  friction_and_the_trials.png     왼쪽은 시간에 따라 드는 마찰, 오른쪽은 가장 많이 드는 동작의 시도마다 바닥과 버틴 시간

실행: python friction_a_motion_needs.py --motions <동작.npz> [...] [--trials <이름=tracking_trials.csv> ...]
      --output-folder <폴더>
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
from g1_that_tracks_a_motion import SECONDS_OF_ONE_ACTION, G1ThatTracksAMotion, ReferenceMotion, load_the_reference
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from push_the_g1_harder import COLORS_OF_THE_MOTIONS
from trials_of_the_tracking import HIGHEST_FRICTION, LOWEST_FRICTION, DisturbancesOfATrial

GRAVITY = 9.81
# 무게중심의 자리를 두 번 미분하면 프레임 사이의 작은 떨림이 커진다. 이만큼의 시간(초)으로 고르게 한 뒤에 미분한다.
SECONDS_TO_SMOOTH_OVER = 0.26
# 뛰어올라 바닥이 받치지 않는 때에는 마찰이 뜻이 없다. 받치는 힘이 몸무게의 이 비율보다 작은 프레임은 뺀다.
SMALLEST_SUPPORT = 0.2
# 시도의 바닥을 이 마찰에서 둘로 나눈다. 살사 춤의 떨어진 시도가 몰린 곳이다.
FRICTION_OF_A_SLIPPERY_FLOOR = 0.45
NAME_OF_THE_TABLE_OF_THE_MOTIONS = "friction_the_motions_need.csv"
NAME_OF_THE_TABLE_OF_THE_TRIALS = "trials_on_the_floors.csv"
NAME_OF_THE_PICTURE = "friction_and_the_trials.png"
SIZE_OF_THE_FIGURE_IN_INCHES = (11.0, 4.2)
COLOR_OF_A_TRIAL_TO_THE_END = "#1a7f3c"
COLOR_OF_A_LOST_TRIAL = "#c62828"


@dataclass(frozen=True)
class FrictionOfAMotion:
    motion: str
    seconds: float
    largest_friction: float
    second_of_the_largest: float


@dataclass(frozen=True)
class TrialOnAFloor:
    policy: str
    motion: str
    seed: int
    friction_of_the_floor: float
    reached_the_end: bool
    seconds: float


def centers_of_mass(reference: ReferenceMotion) -> numpy.ndarray:
    """[프레임, 3]. 기준 동작의 자세 그대로일 때, 온몸의 무게중심의 자리(m)."""
    robot = G1ThatTracksAMotion(reference)
    whole_robot = 1
    centers = numpy.zeros((reference.number_of_frames, 3))
    for frame in range(reference.number_of_frames):
        robot.stand_at(frame)
        mujoco.mj_comPos(robot.model, robot.data)
        centers[frame] = robot.data.subtree_com[whole_robot]
    return centers


def smoothed_over_time(values: numpy.ndarray, frames: int) -> numpy.ndarray:
    """앞뒤의 프레임을 종 모양의 무게로 섞는다."""
    weights = numpy.hanning(frames + 2)[1:-1]
    weights /= weights.sum()
    padded = numpy.pad(values, ((frames // 2, frames // 2), (0, 0)), mode="edge")
    return numpy.stack([numpy.convolve(column, weights, mode="valid") for column in padded.T], axis=1)


def friction_needed(centers: numpy.ndarray, seconds_of_a_frame: float) -> numpy.ndarray:
    """프레임마다, 무게중심이 그렇게 움직이는 데 드는 가장 작은 마찰.

    바닥이 거의 받치지 않는 프레임과, 앞뒤의 프레임이 모자라 고르게 할 수 없는 처음과 끝은 0으로 둔다.
    """
    frames = 2 * round(SECONDS_TO_SMOOTH_OVER / seconds_of_a_frame / 2) + 1
    smooth = smoothed_over_time(centers, frames)
    speeds = numpy.gradient(smooth, seconds_of_a_frame, axis=0)
    accelerations = numpy.gradient(speeds, seconds_of_a_frame, axis=0)
    support = GRAVITY + accelerations[:, 2]
    sideways = numpy.linalg.norm(accelerations[:, :2], axis=1)
    is_supported = support > SMALLEST_SUPPORT * GRAVITY
    needed = numpy.where(is_supported, sideways / numpy.maximum(support, SMALLEST_SUPPORT * GRAVITY), 0.0)
    needed[: frames // 2 + 2] = 0.0
    needed[-frames // 2 - 2 :] = 0.0
    return needed


def friction_of_the_floor(reference: ReferenceMotion, seed: int) -> float:
    """그 씨앗의 시도가 돌아간 바닥의 마찰. 씨앗이 같으면 시도도 같으므로 다시 뽑으면 된다."""
    return DisturbancesOfATrial(G1ThatTracksAMotion(reference), seed).friction


def trials_in(name: str, path: Path, references: dict[str, ReferenceMotion]) -> list[TrialOnAFloor]:
    """tracking_trials.csv의 시도마다 바닥의 마찰을 붙인다."""
    trials = []
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["motion"] not in references:
                continue
            seed = int(row["seed"])
            trials.append(
                TrialOnAFloor(
                    policy=name,
                    motion=row["motion"],
                    seed=seed,
                    friction_of_the_floor=friction_of_the_floor(references[row["motion"]], seed),
                    reached_the_end=row["reached_the_end"] == "True",
                    seconds=float(row["seconds"]),
                )
            )
    return trials


def print_the_trials(trials: list[TrialOnAFloor]) -> None:
    for policy, motion in dict.fromkeys((trial.policy, trial.motion) for trial in trials):
        words = []
        for name, is_slippery in ((f"마찰 {FRICTION_OF_A_SLIPPERY_FLOOR} 이하", True), ("그보다 덜 미끄러움", False)):
            on_it = []
            for trial in trials:
                on_the_slippery_floor = trial.friction_of_the_floor <= FRICTION_OF_A_SLIPPERY_FLOOR
                if (trial.policy, trial.motion) == (policy, motion) and on_the_slippery_floor == is_slippery:
                    on_it.append(trial.reached_the_end)
            words.append(f"{name}: 끝까지 {sum(on_it)} / {len(on_it)}")
        print(f"[시도] {policy} | {motion} | " + " | ".join(words))


def save_the_rows(rows: Sequence[FrictionOfAMotion | TrialOnAFloor], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def prepare(axes: Axes, title: str) -> None:
    axes.set_title(title, color=COLOR_OF_THE_TEXT, loc="left", fontsize=11)
    axes.grid(color=COLOR_OF_THE_GRID)
    axes.set_axisbelow(True)
    axes.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT)
    for spine in axes.spines.values():
        spine.set_visible(False)


def draw(needs: dict[str, numpy.ndarray], trials: list[TrialOnAFloor], path: Path) -> None:
    figure = Figure(figsize=SIZE_OF_THE_FIGURE_IN_INCHES, layout="constrained")
    left, right = figure.subplots(1, 2, width_ratios=(3, 2))
    prepare(left, "Friction a motion needs to be followed exactly")
    left.axhspan(LOWEST_FRICTION, HIGHEST_FRICTION, color="#dddddd", alpha=0.5, label="floors of the trials")
    for color, (motion, needed) in zip(COLORS_OF_THE_MOTIONS, needs.items(), strict=False):
        seconds = numpy.arange(len(needed)) * SECONDS_OF_ONE_ACTION
        left.plot(seconds, needed, color=color, linewidth=1.6, label=motion)
    left.set_xlabel("seconds of the motion")
    left.set_ylabel("coefficient of friction")
    left.legend(frameon=False, loc="upper right")
    largest_needs = {motion: float(needed.max()) for motion, needed in needs.items()}
    hardest = max(largest_needs, key=largest_needs.get)
    prepare(right, f"Pushed trials of {hardest} on their floors")
    for is_to_the_end, color, words in (
        (True, COLOR_OF_A_TRIAL_TO_THE_END, "to the end"),
        (False, COLOR_OF_A_LOST_TRIAL, "lost"),
    ):
        shown = [trial for trial in trials if trial.motion == hardest and trial.reached_the_end == is_to_the_end]
        frictions = [trial.friction_of_the_floor for trial in shown]
        right.scatter(frictions, [trial.seconds for trial in shown], s=26, color=color, label=words, edgecolors="white")
    right.axvline(FRICTION_OF_A_SLIPPERY_FLOOR, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle="--", linewidth=1.0)
    right.set_xlabel("friction of the floor")
    right.set_ylabel("seconds until the end of the trial")
    right.legend(frameon=False, loc="center right")
    figure.savefig(path, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="동작이 요구하는 마찰을 셈하고, 시도마다의 바닥과 견준다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--trials", nargs="*", default=[], help="이름=tracking_trials.csv")
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    references = {path.stem: load_the_reference(path) for path in arguments.motions}
    needs, rows = {}, []
    for motion, reference in references.items():
        needed = friction_needed(centers_of_mass(reference), SECONDS_OF_ONE_ACTION)
        needs[motion] = needed
        largest = int(numpy.argmax(needed))
        second = round(largest * SECONDS_OF_ONE_ACTION, 2)
        rows.append(
            FrictionOfAMotion(
                motion=motion,
                seconds=round(reference.number_of_frames * SECONDS_OF_ONE_ACTION, 2),
                largest_friction=round(float(needed[largest]), 3),
                second_of_the_largest=second,
            )
        )
        print(f"[동작] {motion} | 그대로 따라 하는 데 드는 마찰 {needed[largest]:.2f}({second}초)")
    save_the_rows(rows, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_MOTIONS)
    trials = []
    for pair in arguments.trials:
        name, _, path = pair.partition("=")
        trials += trials_in(name, Path(path), references)
    if trials:
        print_the_trials(trials)
        save_the_rows(trials, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_TRIALS)
    draw(needs, trials, arguments.output_folder / NAME_OF_THE_PICTURE)


if __name__ == "__main__":
    main()
