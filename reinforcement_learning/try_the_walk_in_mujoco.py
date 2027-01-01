"""보행 정책 셋을 MuJoCo로 옮겨, 그대로와 조건을 하나씩 바꾼 것에서 얼마나 넘어지는지 잰다.

기준은 배울 때와 같다(locomotion_runs.py). 밀지 않고 20초씩 걸었을 때 넘어져 끝난 비율이 5% 이하이고, 명령한 빠르기와의
차이의 평균이 0.25m/s 이하이면 걷는다고 적는다. 조건을 바꾼 것도 같은 기준으로 적는다.

시도마다 시드가 정해져 있어, 조건이 달라도 같은 명령과 같은 시작에서 견준다.

실행: python try_the_walk_in_mujoco.py --output <폴더> [--robots h1 g1 go2] [--walks 200] [--workers 4]
쓰는 파일: walks.csv(걸을 때마다 한 줄), walk_in_mujoco.csv(로봇과 조건마다 한 줄)
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
import torch
from locomotion_runs import MOST_PERCENT_OF_FALLS, MOST_VELOCITY_ERROR
from walk_in_mujoco import EndOfAWalk, RobotInMujoco, ThingsThatAreChanged, load_the_policy_of, walk_once
from walking_robots import UNITREE_GO2, WALKING_ROBOTS

PERCENT = 100.0
WALKS_IN_ONE_PIECE = 25
FIRST_SEED = 20261231
AS_IT_IS = "as_it_is"
# Menagerie의 Go2는 관절의 움직임을 늦추는 힘(감쇠)이 2N·m·s/rad다. 로봇을 만든 회사의 MuJoCo 모델은 0.1이고, 배울 때의
# 모델은 0이다. Go2의 나머지 조건은 모두 만든 회사의 값으로 잰다.
DAMPING_OF_THE_MAKER_OF_GO2 = 0.1
WITH_THE_DAMPING_OF_THE_MAKER = "damping_of_the_maker"
ON_A_FIRM_FLOOR = "firm_floor"
SPEEDS_OF_THE_PUSHES = (0.5, 1.0, 1.5, 2.0)
FRICTIONS = (0.2, 0.4, 0.6, 0.8)
WEIGHTS_OF_THE_TRUNK = (0.7, 1.3, 1.6)
STEPS_OF_DELAY = (1, 2, 3)
DAMPINGS_OF_GO2 = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class PieceOfTheWork:
    """한 프로세스가 한 번에 맡는 것: 로봇 하나, 조건 하나, 시드 몇 개."""

    robot: str
    name_of_the_condition: str
    changes: ThingsThatAreChanged
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class WalkInTheTable:
    robot: str
    condition: str
    seed: int
    end: EndOfAWalk


def conditions_of(robot: str) -> dict[str, ThingsThatAreChanged]:
    """그 로봇에서 재는 조건. 첫 조건이 모델 그대로다. 나머지는 바닥을 단단하게 한 것에서 하나씩 바꾼다."""
    conditions = {AS_IT_IS: ThingsThatAreChanged()}
    base = ThingsThatAreChanged(has_a_firm_floor=True)
    if robot == UNITREE_GO2.name:
        damping_of_the_maker = ThingsThatAreChanged(damping_of_the_joints=DAMPING_OF_THE_MAKER_OF_GO2)
        conditions[WITH_THE_DAMPING_OF_THE_MAKER] = damping_of_the_maker
        base = replace(base, damping_of_the_joints=DAMPING_OF_THE_MAKER_OF_GO2)
        for damping in DAMPINGS_OF_GO2:
            conditions[f"damping_{damping}"] = replace(base, damping_of_the_joints=damping)
    conditions[ON_A_FIRM_FLOOR] = base
    for speed in SPEEDS_OF_THE_PUSHES:
        conditions[f"push_{speed}"] = replace(base, speed_of_a_push=speed)
    for friction in FRICTIONS:
        conditions[f"friction_{friction}"] = replace(base, friction_of_the_floor=friction)
    for times in WEIGHTS_OF_THE_TRUNK:
        conditions[f"trunk_{times}"] = replace(base, times_heavier_trunk=times)
    for steps in STEPS_OF_DELAY:
        conditions[f"delay_{steps}"] = replace(base, steps_of_delay=steps)
    conditions["noise"] = replace(base, has_noisy_sensors=True)
    return conditions


def walk_a_piece(piece: PieceOfTheWork) -> list[WalkInTheTable]:
    torch.set_num_threads(1)
    robot = WALKING_ROBOTS[piece.robot]
    body, policy = RobotInMujoco(robot, piece.changes), load_the_policy_of(robot)
    walks = []
    for seed in piece.seeds:
        walks.append(WalkInTheTable(piece.robot, piece.name_of_the_condition, seed, walk_once(body, policy, seed)))
    return walks


def pieces_of(robot: str, condition: str, walks: int) -> list[PieceOfTheWork]:
    seeds = tuple(range(FIRST_SEED, FIRST_SEED + walks))
    changes = conditions_of(robot)[condition]
    pieces = []
    for first in range(0, walks, WALKS_IN_ONE_PIECE):
        pieces.append(PieceOfTheWork(robot, condition, changes, seeds[first : first + WALKS_IN_ONE_PIECE]))
    return pieces


def write_the_walks(walks: list[WalkInTheTable], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["robot", "condition", "seed", "has_fallen", "seconds", "miss_of_the_speed", "miss_of_the_turning"]
        )
        for walk in walks:
            end = walk.end
            numbers = [end.seconds, round(end.miss_of_the_speed, 4), round(end.miss_of_the_turning, 4)]
            writer.writerow([walk.robot, walk.condition, walk.seed, end.has_fallen, *numbers])


def row_of(robot: str, condition: str, walks: list[WalkInTheTable]) -> dict[str, object]:
    ends = [walk.end for walk in walks]
    falls = sum(end.has_fallen for end in ends)
    return {
        "robot": robot,
        "condition": condition,
        "walks": len(ends),
        "falls": falls,
        "percent_of_falls": round(PERCENT * falls / len(ends), 2),
        "miss_of_the_speed": round(float(numpy.mean([end.miss_of_the_speed for end in ends])), 3),
        "miss_of_the_turning": round(float(numpy.mean([end.miss_of_the_turning for end in ends])), 3),
    }


def write_the_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verdict_of(row: dict[str, object]) -> str:
    falls_are_few = float(row["percent_of_falls"]) <= MOST_PERCENT_OF_FALLS
    if falls_are_few and float(row["miss_of_the_speed"]) <= MOST_VELOCITY_ERROR:
        return "걸음"
    return "걷지 못함"


def main() -> None:
    parser = argparse.ArgumentParser(description="보행 정책을 MuJoCo로 옮겨 걷게 한다.")
    parser.add_argument("--robots", nargs="+", default=list(WALKING_ROBOTS), choices=list(WALKING_ROBOTS))
    parser.add_argument("--walks", type=int, default=200, help="조건마다 걷는 횟수")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    all_walks: list[WalkInTheTable] = []
    rows = []
    with ProcessPoolExecutor(arguments.workers) as pool:
        for robot in arguments.robots:
            for condition in conditions_of(robot):
                walks = []
                for piece in pool.map(walk_a_piece, pieces_of(robot, condition, arguments.walks)):
                    walks.extend(piece)
                row = row_of(robot, condition, walks)
                print(
                    f"{robot:4s} {condition:22s} 넘어짐 {row['falls']}/{row['walks']}({row['percent_of_falls']}%) | "
                    f"빠르기의 차이 {row['miss_of_the_speed']}m/s | {verdict_of(row)}",
                    flush=True,
                )
                all_walks.extend(walks)
                rows.append(row)
                # 조건 하나가 끝날 때마다 적어 둔다. 도중에 멈춰도 거기까지는 남는다.
                write_the_walks(all_walks, arguments.output / "walks.csv")
                write_the_rows(rows, arguments.output / "walk_in_mujoco.csv")


if __name__ == "__main__":
    main()
