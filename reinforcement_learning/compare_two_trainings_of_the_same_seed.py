"""같은 명령, 같은 시드로 한 학습 둘이 같은 숫자를 냈는지 본다.

폴더마다 학습의 표(training_log.csv)와 평가 표(evaluation_of_the_reach_policy.csv)를 읽어 견준다.
학습의 표에서는 시간의 두 열(걸린 시간, 1초당 스텝)을 뺀다. 그 둘은 PC가 얼마나 바쁜지에 따라 달라진다.

실행: python compare_two_trainings_of_the_same_seed.py --first <결과 폴더> --second <결과 폴더>
"""

import argparse
import csv
from pathlib import Path

NAME_OF_THE_LOG = "training_log.csv"
NAME_OF_THE_TABLE_OF_THE_EVALUATION = "evaluation_of_the_reach_policy.csv"
COLUMNS_THAT_DEPEND_ON_THE_CLOCK = ("seconds_since_the_start", "steps_per_second")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="같은 시드로 한 학습 둘의 표를 견준다.")
    parser.add_argument("--first", type=Path, required=True, help="첫째 학습의 결과 폴더")
    parser.add_argument("--second", type=Path, required=True, help="둘째 학습의 결과 폴더")
    return parser.parse_args()


def rows_without_the_clock(file_of_the_table: Path) -> list[dict[str, str]]:
    """표를 읽고, 시간에 달린 열을 뺀다."""
    with file_of_the_table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for name_of_the_column in COLUMNS_THAT_DEPEND_ON_THE_CLOCK:
            row.pop(name_of_the_column, None)
    return rows


def print_the_comparison(title: str, first_rows: list[dict[str, str]], second_rows: list[dict[str, str]]) -> None:
    """두 표의 줄의 수와, 같은 자리의 줄 가운데 모든 칸이 같은 줄의 수를 찍는다."""
    same_rows = 0
    for first_row, second_row in zip(first_rows, second_rows, strict=False):
        if first_row == second_row:
            same_rows += 1
    print(f"  {title}: {len(first_rows)}줄과 {len(second_rows)}줄, 그 가운데 모든 칸이 같은 줄 {same_rows}개")


def main() -> None:
    arguments = parsed_arguments()
    print_the_comparison(
        "학습의 표(시간의 두 열을 뺌)",
        rows_without_the_clock(arguments.first / NAME_OF_THE_LOG),
        rows_without_the_clock(arguments.second / NAME_OF_THE_LOG),
    )
    print_the_comparison(
        "목표 300개의 평가 표",
        rows_without_the_clock(arguments.first / NAME_OF_THE_TABLE_OF_THE_EVALUATION),
        rows_without_the_clock(arguments.second / NAME_OF_THE_TABLE_OF_THE_EVALUATION),
    )


if __name__ == "__main__":
    main()
