"""크게 빗나간 목표 가운데, 팔이 책상에 닿아 있던 것이 몇 개인지 시드마다 센다.

시드의 폴더마다 평가 표(evaluation_of_the_reach_policy.csv)와, 책상에 1초 넘게 닿아 있던 목표의 목록
(desk_contacts.txt)을 읽어 같은 목표끼리 맞춘다. 한 에피소드는 목표 3개를 이어서 주고 그 사이에 팔을 시작 자세로
되돌리지 않으므로, 몇 번째 목표에서 빗나갔는지도 센다.

- 크게 빗나갔다: 4초가 끝났을 때 손끝에서 목표까지 5cm 넘게 남았다
- 조금 빗나갔다: 합격 기준 1.5cm는 넘었지만 5cm 이하다

실행: python classify_large_misses.py <시드 폴더들이 있는 폴더> [<폴더> ...]
"""

import argparse
import csv
import re
import statistics
from pathlib import Path

TABLE_NAME = "evaluation_of_the_reach_policy.csv"
CONTACT_LIST_NAME = "desk_contacts.txt"
CONTACT_LINE_PATTERN = r"에피소드 (\d+), 목표 (\d) \|"
SUCCESS_THRESHOLD_CM = 1.5
LARGE_MISS_THRESHOLD_CM = 5.0
TARGETS_PER_EPISODE = 3


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="크게 빗나간 목표 가운데 책상에 닿아 있던 것을 센다.")
    parser.add_argument("folders", type=Path, nargs="+", help="seed_1, seed_2 … 폴더가 있는 폴더")
    return parser.parse_args()


def read_desk_contact_targets(contact_list_file: Path) -> set[tuple[int, int]]:
    """책상에 1초 넘게 닿아 있던 목표들. (에피소드의 번호, 몇 번째 목표인지)의 쌍이고, 목표는 1부터 센다."""
    text = contact_list_file.read_text(encoding="utf-8")
    return {(int(episode), int(target)) for episode, target in re.findall(CONTACT_LINE_PATTERN, text)}


def read_target_errors(table_file: Path) -> dict[tuple[int, int], float]:
    """목표마다의 마지막 오차(cm). 표에서는 목표를 0부터 세므로 1을 더한다."""
    errors_cm = {}
    with table_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            target_key = (int(row["episode_index"]), int(row["target_index"]) + 1)
            errors_cm[target_key] = float(row["final_error_cm"])
    return errors_cm


def print_seed_summary(directory: Path) -> None:
    errors_cm = read_target_errors(directory / TABLE_NAME)
    desk_contact_targets = read_desk_contact_targets(directory / CONTACT_LIST_NAME)
    large_misses = [target_key for target_key, error in errors_cm.items() if error > LARGE_MISS_THRESHOLD_CM]
    small_misses = [
        target_key for target_key, error in errors_cm.items() if SUCCESS_THRESHOLD_CM < error <= LARGE_MISS_THRESHOLD_CM
    ]
    errors_without_contact = [
        error for target_key, error in errors_cm.items() if target_key not in desk_contact_targets
    ]
    large_misses_with_contact = [target_key for target_key in large_misses if target_key in desk_contact_targets]
    miss_counts_by_target = []
    for target_number in range(1, TARGETS_PER_EPISODE + 1):
        miss_counts_by_target.append(sum(1 for target_key in large_misses if target_key[1] == target_number))
    print(
        f"  {directory.name}: 크게 빗나감 {len(large_misses):>2}개(그 가운데 책상에 닿아 있던 것"
        f" {len(large_misses_with_contact):>2}개), 1·2·3번째 목표 {miss_counts_by_target}"
        f" | 조금 빗나감 {len(small_misses):>2}개 | 책상에 1초 넘게 닿지 않은 목표"
        f" {len(errors_without_contact)}개의 평균 오차 {statistics.mean(errors_without_contact):.2f} cm"
    )


def main() -> None:
    arguments = parse_arguments()
    print(
        f"크게 빗나감: {LARGE_MISS_THRESHOLD_CM:.0f}cm 넘게 남음. 조금 빗나감: {SUCCESS_THRESHOLD_CM}cm 넘고 5cm 이하."
    )
    for seeds_directory in arguments.folders:
        print(f"[{seeds_directory.name}]")
        for directory in sorted(seeds_directory.glob("seed_*")):
            print_seed_summary(directory)


if __name__ == "__main__":
    main()
