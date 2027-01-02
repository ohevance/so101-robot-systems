"""학습을 마친 정책의 평가(목표 300개)에서, 크게 빗나간 목표를 시드마다 찾아 출력한다.

'크게 빗나갔다'는 4초가 끝났을 때 손끝이 목표에서 5cm 넘게 떨어져 있었다는 뜻이다
(classify_large_misses.py의 규칙과 같다).
목표마다 한 줄을 출력한다: 시드, 에피소드, 몇 번째 목표인지, 목표의 위치, 마지막 오차,
마지막 1초 동안 가장 빠른 관절의 속도.
--numbers-only를 주면 '시드 에피소드 목표' 숫자 3개만 출력한다. 그 숫자를 inspect_reach_episode.py에 넣어 에피소드를
하나씩 다시 실행할 때 쓴다. 목표는 그 스크립트가 출력하는 것과 같이 1부터 센다.

실행: python list_large_misses.py --directory <시드 폴더들이 있는 폴더> [--numbers-only]
"""

import argparse
import csv
from pathlib import Path

EVALUATION_TABLE_NAME = "evaluation_of_the_reach_policy.csv"
LARGE_MISS_THRESHOLD_CM = 5.0
SEED_DIRECTORY_PREFIX = "seed_"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def find_large_misses(seed_directory: Path) -> list[dict[str, str]]:
    large_misses = []
    for row in read_rows(seed_directory / EVALUATION_TABLE_NAME):
        if float(row["final_error_cm"]) > LARGE_MISS_THRESHOLD_CM:
            large_misses.append(row)
    return large_misses


def print_miss(seed_name: str, row: dict[str, str]) -> None:
    target_index = int(row["target_index"]) + 1
    max_joint_speed_radps = float(row["last_second_max_joint_speed_radps"])
    print(
        f"  {seed_name} | 에피소드 {int(row['episode_index']):2d} | 목표 {target_index}"
        f" | 위치(m) [{float(row['target_x_m']):+.3f} {float(row['target_y_m']):+.3f} {float(row['target_z_m']):+.3f}]"
        f" | 마지막 오차 {float(row['final_error_cm']):5.2f} cm"
        f" | 마지막 1초의 최대 관절 속도 {max_joint_speed_radps:.2f} rad/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="평가에서 크게 빗나간 목표를 찾아 출력한다.")
    parser.add_argument("--directory", type=Path, required=True, help="seed_1, seed_2 … 폴더가 있는 폴더")
    parser.add_argument("--numbers-only", action="store_true", help="'시드 에피소드 목표' 숫자 3개만 출력한다")
    arguments = parser.parse_args()

    total = 0
    for seed_directory in sorted(arguments.directory.glob(SEED_DIRECTORY_PREFIX + "*")):
        large_misses = find_large_misses(seed_directory)
        total += len(large_misses)
        seed_text = seed_directory.name.removeprefix(SEED_DIRECTORY_PREFIX)
        for row in large_misses:
            if arguments.numbers_only:
                print(seed_text, int(row["episode_index"]), int(row["target_index"]) + 1)
            else:
                print_miss(seed_directory.name, row)
    if not arguments.numbers_only:
        print(f"  합계: 5cm를 넘게 남긴 목표 {total}개")


if __name__ == "__main__":
    main()
