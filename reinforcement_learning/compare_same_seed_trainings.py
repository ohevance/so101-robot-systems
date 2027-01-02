"""같은 명령과 같은 시드로 두 번 학습했을 때 숫자가 똑같이 나왔는지 확인한다.

폴더마다 학습 기록 표(training_log.csv)와 평가 표(evaluation_of_the_reach_policy.csv)를 읽어 비교한다.
학습 기록 표에서 시간과 관련된 두 열(지난 시간, 1초당 스텝)은 뺀다. 이 값은 PC가 얼마나 바쁜지에 따라 달라진다.

실행: python compare_same_seed_trainings.py --first <결과 폴더> --second <결과 폴더>
"""

import argparse
import csv
from pathlib import Path

LOG_FILE_NAME = "training_log.csv"
EVALUATION_TABLE_NAME = "evaluation_of_the_reach_policy.csv"
TIME_DEPENDENT_COLUMNS = ("elapsed_s", "steps_per_second")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="같은 시드로 두 번 학습한 결과의 표를 비교한다.")
    parser.add_argument("--first", type=Path, required=True, help="첫째 학습의 결과 폴더")
    parser.add_argument("--second", type=Path, required=True, help="둘째 학습의 결과 폴더")
    return parser.parse_args()


def read_rows_without_time_columns(table_file: Path) -> list[dict[str, str]]:
    """표를 읽고, 시간과 관련된 열을 뺀다."""
    with table_file.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for column_name in TIME_DEPENDENT_COLUMNS:
            row.pop(column_name, None)
    return rows


def print_comparison(title: str, first_rows: list[dict[str, str]], second_rows: list[dict[str, str]]) -> None:
    """두 표의 줄 수와, 모든 칸이 같은 줄의 수를 출력한다(같은 순서의 줄끼리 비교한다)."""
    identical_row_count = 0
    for first_row, second_row in zip(first_rows, second_rows, strict=False):
        if first_row == second_row:
            identical_row_count += 1
    print(f"  {title}: {len(first_rows)}줄과 {len(second_rows)}줄, 그 가운데 모든 칸이 같은 줄 {identical_row_count}개")


def main() -> None:
    arguments = parse_arguments()
    print_comparison(
        "학습 기록 표(시간과 관련된 두 열은 뺌)",
        read_rows_without_time_columns(arguments.first / LOG_FILE_NAME),
        read_rows_without_time_columns(arguments.second / LOG_FILE_NAME),
    )
    print_comparison(
        "목표 300개의 평가 표",
        read_rows_without_time_columns(arguments.first / EVALUATION_TABLE_NAME),
        read_rows_without_time_columns(arguments.second / EVALUATION_TABLE_NAME),
    )


if __name__ == "__main__":
    main()
