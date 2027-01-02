"""학습 기록 표에서, 오차가 한 번 줄어든 뒤에 다시 크게 튄 구간을 시드마다 센다.

'튀었다'는 것을 눈으로 정하지 않고 아래 규칙으로 정한다.

- 오차: 그 줄의 스텝 동안 끝난 목표들의 마지막 오차의 평균(탐색 잡음이 있는 명령). 2,048스텝마다 한 줄이다.
- 줄어들었다: 오차가 5cm 이하로 내려왔다. 여기부터 센다(그 전은 아직 학습이 되지 않은 것이다).
- 튀었다: 그 뒤에 오차가 10cm를 넘었다. 다시 5cm 이하로 내려오면 그 구간이 끝난다.

SAC의 표에는 행동 가치(action value)의 평균도 있다. 그래서 구간마다 이 값이 튀기 전(직전 5줄), 튄 첫 줄, 구간의
최댓값으로 어떻게 바뀌었는지와, 실제로 받은 보상으로 계산한 값이 어디까지 내려갔는지를 함께 출력한다.

실행: python count_error_excursions.py <시드 폴더들이 있는 폴더> [<폴더> ...]
"""

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

LOG_FILE_NAME = "training_log.csv"
ERROR_COLUMN = "mean_final_error_with_noise_cm"
EPISODE_RETURN_COLUMN = "mean_episode_return"
ACTION_VALUE_COLUMN = "mean_action_value"
LEARNED_ERROR_THRESHOLD_CM = 5.0
EXCURSION_ERROR_THRESHOLD_CM = 10.0
DISCOUNT = 0.99
STEPS_PER_EPISODE = 360
PRECEDING_ROW_COUNT = 5


@dataclass
class ErrorExcursion:
    """오차가 튄 구간 하나. 오차가 다시 줄어들지 않은 채 학습이 끝나면 has_recovered가 False다."""

    first_step: int
    last_step: int
    max_error_cm: float
    preceding_rows: list[dict[str, str]]
    rows: list[dict[str, str]]
    has_recovered: bool = False


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="오차가 줄어든 뒤에 다시 튄 구간을 시드마다 센다.")
    parser.add_argument("folders", type=Path, nargs="+", help="seed_1, seed_2 … 폴더가 있는 폴더")
    return parser.parse_args()


def read_rows_with_error(log_file: Path) -> list[dict[str, str]]:
    """표를 읽고, 끝난 에피소드가 없어서 오차가 비어 있는 줄을 뺀다."""
    with log_file.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    kept_rows = []
    for row in rows:
        if row[ERROR_COLUMN] != "":
            kept_rows.append(row)
    return kept_rows


def find_excursions(rows: list[dict[str, str]]) -> list[ErrorExcursion]:
    """줄을 순서대로 읽으며 튄 구간을 모은다."""
    excursions: list[ErrorExcursion] = []
    has_learned_once = False
    current_excursion: ErrorExcursion | None = None
    for index, row in enumerate(rows):
        error_cm = float(row[ERROR_COLUMN])
        completed_steps = int(row["environment_steps"])
        if error_cm <= LEARNED_ERROR_THRESHOLD_CM:
            has_learned_once = True
            if current_excursion is not None:
                current_excursion.has_recovered = True
                current_excursion = None
            continue
        if current_excursion is None and has_learned_once and error_cm > EXCURSION_ERROR_THRESHOLD_CM:
            preceding_rows = rows[max(0, index - PRECEDING_ROW_COUNT) : index]
            current_excursion = ErrorExcursion(completed_steps, completed_steps, error_cm, preceding_rows, [])
            excursions.append(current_excursion)
        if current_excursion is not None:
            current_excursion.last_step = completed_steps
            current_excursion.max_error_cm = max(current_excursion.max_error_cm, error_cm)
            current_excursion.rows.append(row)
    return excursions


def describe_action_values(excursion: ErrorExcursion) -> str:
    """행동 가치의 열이 있는 표(SAC)이면, 이 값이 튀기 전과 후에 어떻게 바뀌었는지 적는다."""
    if ACTION_VALUE_COLUMN not in excursion.rows[0]:
        return ""
    preceding_values = []
    for row in excursion.preceding_rows:
        preceding_values.append(float(row[ACTION_VALUE_COLUMN]))
    excursion_values = []
    values_from_rewards = []
    for row in excursion.rows:
        excursion_values.append(float(row[ACTION_VALUE_COLUMN]))
        episode_return = float(row[EPISODE_RETURN_COLUMN])
        values_from_rewards.append(episode_return / STEPS_PER_EPISODE / (1.0 - DISCOUNT))
    return (
        f" | 행동 가치의 평균: 직전 5줄 {statistics.mean(preceding_values):.1f}, 튄 첫 줄 {excursion_values[0]:.1f},"
        f" 최댓값 {max(excursion_values):.1f}"
        f" | 받은 보상으로 계산한 값의 최솟값 {min(values_from_rewards):.1f}"
    )


def print_seed_excursions(directory: Path) -> int:
    rows = read_rows_with_error(directory / LOG_FILE_NAME)
    excursions = find_excursions(rows)
    print(f"  {directory.name}: 튄 구간 {len(excursions)}개(표의 마지막 줄 {int(rows[-1]['environment_steps']):,}스텝)")
    for excursion in excursions:
        ending_text = "다시 줄어듦"
        if not excursion.has_recovered:
            ending_text = "줄어들지 않은 채 학습이 끝남"
        print(
            f"    {excursion.first_step:>7,}~{excursion.last_step:>7,}스텝"
            f" | 최대 오차 {excursion.max_error_cm:>5.2f} cm"
            f" | {ending_text}{describe_action_values(excursion)}"
        )
    return len(excursions)


def main() -> None:
    arguments = parse_arguments()
    print(
        f"오차가 {LEARNED_ERROR_THRESHOLD_CM:.0f}cm 이하로 내려온 뒤에"
        f" {EXCURSION_ERROR_THRESHOLD_CM:.0f}cm를 넘은 구간을 센다."
    )
    for seeds_directory in arguments.folders:
        print(f"[{seeds_directory.name}]")
        total = 0
        for directory in sorted(seeds_directory.glob("seed_*")):
            total += print_seed_excursions(directory)
        print(f"  합계 {total}개")


if __name__ == "__main__":
    main()
