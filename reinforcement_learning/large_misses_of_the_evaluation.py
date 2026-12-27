"""학습을 마친 정책의 평가(목표 300개)에서, 크게 빗나간 목표를 시드마다 뽑는다.

'크게 빗나갔다'는 4초가 끝났을 때 손끝이 목표에서 5cm를 넘게 떨어져 있었다는 뜻이다
(tell_the_misses_on_the_desk_from_the_others.py의 규칙과 같다).
목표마다 한 줄을 찍는다: 시드, 에피소드, 몇 번째 목표인지, 목표의 자리, 끝의 오차,
마지막 1초 동안 가장 빨리 돈 관절의 속도.
--numbers-only를 주면 '시드 에피소드 목표' 세 수만 찍는다. 그 줄을 읽어 look_at_one_episode_of_the_reach_evaluation.py로
에피소드를 하나씩 다시 돌려 볼 때 쓴다. 목표는 그 도구가 찍는 것처럼 1부터 센다.

실행: python large_misses_of_the_evaluation.py --folder <시드 폴더들이 있는 폴더> [--numbers-only]
"""

import argparse
import csv
from pathlib import Path

NAME_OF_THE_TABLE_OF_THE_EVALUATION = "evaluation_of_the_reach_policy.csv"
DISTANCE_OF_A_LARGE_MISS_CM = 5.0
PREFIX_OF_THE_FOLDER_OF_A_SEED = "seed_"


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def large_misses_of(folder_of_a_seed: Path) -> list[dict[str, str]]:
    misses = []
    for row in rows_of(folder_of_a_seed / NAME_OF_THE_TABLE_OF_THE_EVALUATION):
        if float(row["distance_at_the_end_cm"]) > DISTANCE_OF_A_LARGE_MISS_CM:
            misses.append(row)
    return misses


def print_the_miss(name_of_the_seed: str, row: dict[str, str]) -> None:
    number_of_the_target = int(row["number_of_the_target"]) + 1
    fastest_joint = float(row["largest_speed_of_a_joint_in_the_last_second_rad_per_s"])
    print(
        f"  {name_of_the_seed} | 에피소드 {int(row['number_of_the_episode']):2d} | 목표 {number_of_the_target}"
        f" | 자리(m) [{float(row['target_x_m']):+.3f} {float(row['target_y_m']):+.3f} {float(row['target_z_m']):+.3f}]"
        f" | 끝의 오차 {float(row['distance_at_the_end_cm']):5.2f} cm"
        f" | 마지막 1초의 가장 빠른 관절 {fastest_joint:.2f} rad/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="평가에서 크게 빗나간 목표를 뽑는다.")
    parser.add_argument("--folder", type=Path, required=True, help="seed_1, seed_2 … 폴더가 든 폴더")
    parser.add_argument("--numbers-only", action="store_true", help="'시드 에피소드 목표' 세 수만 찍는다")
    arguments = parser.parse_args()

    total = 0
    for folder_of_a_seed in sorted(arguments.folder.glob(PREFIX_OF_THE_FOLDER_OF_A_SEED + "*")):
        misses = large_misses_of(folder_of_a_seed)
        total += len(misses)
        number_of_the_seed = folder_of_a_seed.name.removeprefix(PREFIX_OF_THE_FOLDER_OF_A_SEED)
        for row in misses:
            if arguments.numbers_only:
                print(number_of_the_seed, int(row["number_of_the_episode"]), int(row["number_of_the_target"]) + 1)
            else:
                print_the_miss(folder_of_a_seed.name, row)
    if not arguments.numbers_only:
        print(f"  합계: 5cm를 넘게 남긴 목표 {total}개")


if __name__ == "__main__":
    main()
