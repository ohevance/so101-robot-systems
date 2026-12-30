"""학습한 정책이 얼마나 세게 밀려도 넘어지지 않는지 잰다(전신 균형).

기준 동작을 처음부터 따라 하다가 한 번 민다. 미는 것은 골반의 속도를 옆이나 앞뒤로 갑자기 바꾸는 것이다. 세기를 0에서
3m/s까지 늘려 가며, 세기마다 여덟 방향과 동작의 다섯 때, 모두 마흔 번씩 한다. 밀리고 3초 뒤에도 서 있으면 버틴 것이다.
학습할 때 민 세기는 0.5m/s까지다. 그보다 센 것은 배운 적이 없다.

남기는 것(--output-folder): pushes_of_the_g1.csv(시도마다 한 줄), pushes_of_the_g1.png(세기마다 버틴 비율)

실행: python push_the_g1_harder.py --motions <동작.npz> [...] --policies <정책.npz> [...]
      --output-folder <폴더> [--workers 4]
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
from g1_that_tracks_a_motion import SECONDS_OF_ONE_ACTION, G1ThatTracksAMotion, load_the_reference
from matplotlib.figure import Figure
from tracking_policy_of_the_g1 import TrackingPolicy, load_the_policy

SPEEDS_OF_THE_PUSHES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
LARGEST_PUSH_OF_THE_TRAINING = 0.5
NUMBER_OF_DIRECTIONS = 8
NUMBER_OF_MOMENTS = 5
FIRST_SECOND_OF_A_PUSH = 1.0
SECONDS_TO_STAY_UP = 3.0
NAME_OF_THE_TABLE = "pushes_of_the_g1.csv"
NAME_OF_THE_PICTURE = "pushes_of_the_g1.png"
COLORS_OF_THE_MOTIONS = ("#257de0", "#f47230", "#191919")
SIZE_OF_THE_FIGURE_IN_INCHES = (6.4, 4.2)
PERCENT = 100.0


@dataclass(frozen=True)
class Push:
    """미는 일 하나. 방향은 위에서 볼 때 앞(x)에서 왼쪽으로 돈 각도(도)다."""

    motion: str
    file_of_the_motion: str
    file_of_the_policy: str
    speed: float
    direction_in_degrees: float
    second_of_the_push: float


@dataclass(frozen=True)
class ResultOfAPush:
    motion: str
    speed: float
    direction_in_degrees: float
    second_of_the_push: float
    stayed_up: bool
    seconds_until_the_fall: float


def push_once(robot: G1ThatTracksAMotion, speed: float, direction_in_degrees: float) -> None:
    """골반의 속도를 그 방향으로 갑자기 바꾼다."""
    direction = numpy.deg2rad(direction_in_degrees)
    robot.data.qvel[0] += speed * numpy.cos(direction)
    robot.data.qvel[1] += speed * numpy.sin(direction)


def frames_in(seconds: float) -> int:
    return round(seconds / SECONDS_OF_ONE_ACTION)


def try_the_push(push: Push) -> ResultOfAPush:
    robot = G1ThatTracksAMotion(load_the_reference(Path(push.file_of_the_motion)))
    return result_of_the_push(robot, load_the_policy(Path(push.file_of_the_policy)), push)


def result_of_the_push(robot: G1ThatTracksAMotion, policy: TrackingPolicy, push: Push) -> ResultOfAPush:
    """동작을 처음부터 따라 하다가, 그때가 되면 밀고, 3초를 더 따라 한다."""
    robot.stand_at(0)
    for _ in range(frames_in(push.second_of_the_push)):
        robot.act(policy.action_for(robot.observation()))
    push_once(robot, push.speed, push.direction_in_degrees)
    seconds_until_the_fall = SECONDS_TO_STAY_UP
    for frame in range(frames_in(SECONDS_TO_STAY_UP)):
        robot.act(policy.action_for(robot.observation()))
        if robot.has_fallen():
            seconds_until_the_fall = frame * SECONDS_OF_ONE_ACTION
            break
    return ResultOfAPush(
        motion=push.motion,
        speed=push.speed,
        direction_in_degrees=push.direction_in_degrees,
        second_of_the_push=round(push.second_of_the_push, 2),
        stayed_up=not robot.has_fallen(),
        seconds_until_the_fall=round(seconds_until_the_fall, 2),
    )


def pushes_of_a_motion(file_of_the_motion: Path, file_of_the_policy: Path) -> list[Push]:
    """세기, 방향, 때를 모두 짝지은 것. 때는 1초부터, 밀고 난 뒤의 3초가 동작 안에 들어가는 데까지 고르게 나눈다."""
    seconds = load_the_reference(file_of_the_motion).number_of_frames * SECONDS_OF_ONE_ACTION
    moments = numpy.linspace(FIRST_SECOND_OF_A_PUSH, seconds - SECONDS_TO_STAY_UP - 0.1, NUMBER_OF_MOMENTS)
    directions = numpy.arange(NUMBER_OF_DIRECTIONS) * (360.0 / NUMBER_OF_DIRECTIONS)
    pushes = []
    for speed, direction, moment in itertools.product(SPEEDS_OF_THE_PUSHES, directions, moments):
        pushes.append(
            Push(
                motion=file_of_the_motion.stem,
                file_of_the_motion=str(file_of_the_motion),
                file_of_the_policy=str(file_of_the_policy),
                speed=speed,
                direction_in_degrees=float(direction),
                second_of_the_push=float(moment),
            )
        )
    return pushes


def shares_that_stayed_up(results: Sequence[ResultOfAPush], motion: str) -> list[float]:
    """세기마다, 넘어지지 않은 비율."""
    shares = []
    for speed in SPEEDS_OF_THE_PUSHES:
        stayed_up = [result.stayed_up for result in results if result.motion == motion and result.speed == speed]
        shares.append(sum(stayed_up) / len(stayed_up))
    return shares


def draw(results: Sequence[ResultOfAPush], motions: Sequence[str], picture: Path) -> None:
    figure = Figure(figsize=SIZE_OF_THE_FIGURE_IN_INCHES, dpi=DOTS_PER_INCH)
    panel = figure.subplots()
    panel.axvspan(0.0, LARGEST_PUSH_OF_THE_TRAINING, color=COLOR_OF_THE_GRID, alpha=0.6, label="pushes of the training")
    for motion, color in zip(motions, COLORS_OF_THE_MOTIONS, strict=False):
        percents = [share * PERCENT for share in shares_that_stayed_up(results, motion)]
        panel.plot(SPEEDS_OF_THE_PUSHES, percents, color=color, linewidth=2.0, marker="o", markersize=5, label=motion)
    panel.set_ylim(-2.0, 103.0)
    panel.set_xlabel("sudden change of the speed of the pelvis (m/s)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.set_ylabel("still standing 3 s later (%), 40 pushes each", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
    for name in ("top", "right"):
        panel.spines[name].set_visible(False)
    panel.legend(fontsize=8.5, frameon=False)
    figure.tight_layout()
    figure.savefig(picture)


def main() -> None:
    parser = argparse.ArgumentParser(description="G1을 점점 세게 밀어, 넘어지지 않는 한도를 잰다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", type=Path, nargs="+", required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    pushes = []
    for file_of_the_motion, file_of_the_policy in zip(arguments.motions, arguments.policies, strict=True):
        pushes.extend(pushes_of_a_motion(file_of_the_motion, file_of_the_policy))
    with multiprocessing.get_context("spawn").Pool(arguments.workers) as pool:
        results = pool.map(try_the_push, pushes, chunksize=NUMBER_OF_DIRECTIONS)
    table = arguments.output_folder / NAME_OF_THE_TABLE
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ResultOfAPush.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    motions = [file_of_the_motion.stem for file_of_the_motion in arguments.motions]
    for motion in motions:
        shares = shares_that_stayed_up(results, motion)
        words = ", ".join(
            f"{speed}m/s {share * PERCENT:.0f}%" for speed, share in zip(SPEEDS_OF_THE_PUSHES, shares, strict=True)
        )
        print(f"  {motion}: {words}", flush=True)
    draw(results, motions, arguments.output_folder / NAME_OF_THE_PICTURE)
    print(f"[밀기] 저장: {arguments.output_folder}")


if __name__ == "__main__":
    main()
