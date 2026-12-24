"""크게 빗나간 목표 가운데, 팔이 책상에 닿아 있던 것이 몇 개인지 시드마다 센다.

시드의 폴더마다 평가 표(evaluation_of_the_reach_policy.csv)와, 책상에 1초 넘게 닿아 있던 목표의 목록
(desk_contacts.txt)을 읽어 짝을 맞춘다. 한 에피소드는 목표 세 개를 이어서 주고 그 사이에 팔을 되돌리지 않으므로,
몇 번째 목표에서 빗나갔는지도 센다.

- 크게 빗나갔다: 4초가 끝났을 때 손끝에서 목표까지 5cm를 넘게 남았다
- 조금 빗나갔다: 기준 오차 1.5cm는 넘었지만 5cm 이하다

실행: python tell_the_misses_on_the_desk_from_the_others.py <시드의 폴더가 든 폴더> [<폴더> ...]
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

NAME_OF_THE_TABLE = "evaluation_of_the_reach_policy.csv"
NAME_OF_THE_LIST_OF_CONTACTS = "desk_contacts.txt"
SHAPE_OF_A_LINE_OF_THE_LIST = r"에피소드 (\d+), 목표 (\d) \|"
CRITERION_CM = 1.5
ERROR_OF_A_LARGE_MISS_CM = 5.0
TARGETS_OF_ONE_EPISODE = 3


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="크게 빗나간 목표 가운데 책상에 닿아 있던 것을 센다.")
    parser.add_argument("folders", type=Path, nargs="+", help="seed_1, seed_2 … 폴더가 든 폴더")
    return parser.parse_args()


def targets_that_stayed_on_the_desk(file_of_the_list: Path) -> set[tuple[int, int]]:
    """책상에 1초 넘게 닿아 있던 목표들. (에피소드의 번호, 몇 번째 목표인가)의 짝이고, 목표는 1부터 센다."""
    text = file_of_the_list.read_text(encoding="utf-8")
    return {(int(episode), int(target)) for episode, target in re.findall(SHAPE_OF_A_LINE_OF_THE_LIST, text)}


def errors_of_the_targets(file_of_the_table: Path) -> dict[tuple[int, int], float]:
    """목표마다의 마지막 오차(cm). 표는 목표를 0부터 세므로 1을 더한다."""
    errors = {}
    with file_of_the_table.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = (int(row["number_of_the_episode"]), int(row["number_of_the_target"]) + 1)
            errors[key] = float(row["distance_at_the_end_cm"])
    return errors


def print_one_seed(folder: Path) -> None:
    errors = errors_of_the_targets(folder / NAME_OF_THE_TABLE)
    on_the_desk = targets_that_stayed_on_the_desk(folder / NAME_OF_THE_LIST_OF_CONTACTS)
    large_misses = [key for key, error in errors.items() if error > ERROR_OF_A_LARGE_MISS_CM]
    small_misses = [key for key, error in errors.items() if CRITERION_CM < error <= ERROR_OF_A_LARGE_MISS_CM]
    errors_away_from_the_desk = [error for key, error in errors.items() if key not in on_the_desk]
    large_misses_on_the_desk = [key for key in large_misses if key in on_the_desk]
    misses_by_order = []
    for order in range(1, TARGETS_OF_ONE_EPISODE + 1):
        misses_by_order.append(sum(1 for key in large_misses if key[1] == order))
    print(
        f"  {folder.name}: 크게 빗나감 {len(large_misses):>2}개(그 가운데 책상에 닿아 있던 것"
        f" {len(large_misses_on_the_desk):>2}개), 첫째·둘째·셋째 목표 {misses_by_order}"
        f" | 조금 빗나감 {len(small_misses):>2}개 | 책상에 1초 넘게 닿지 않은 목표"
        f" {len(errors_away_from_the_desk)}개의 평균 오차 {statistics.mean(errors_away_from_the_desk):.2f} cm"
    )


def main() -> None:
    arguments = parsed_arguments()
    print(f"크게 빗나감: {ERROR_OF_A_LARGE_MISS_CM:.0f}cm를 넘게 남김. 조금 빗나감: {CRITERION_CM}cm 넘고 5cm 이하.")
    for folder_of_the_seeds in arguments.folders:
        print(f"[{folder_of_the_seeds.name}]")
        for folder in sorted(folder_of_the_seeds.glob("seed_*")):
            print_one_seed(folder)


if __name__ == "__main__":
    main()
