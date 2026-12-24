"""학습의 표에서, 오차가 한 번 줄어든 뒤에 다시 크게 튄 구간을 시드마다 센다.

'튀었다'를 눈이 아니라 정한 규칙으로 센다.

- 오차: 그 줄에서 끝난 목표들의 마지막 오차의 평균(탐색 잡음이 있는 행동). 2,048스텝에 한 줄이다.
- 줄어들었다: 오차가 5cm 이하로 내려왔다. 여기부터 센다(그 전은 아직 배우지 못한 것이다).
- 튀었다: 그 뒤에 오차가 10cm를 넘었다. 다시 5cm 이하로 내려오면 그 구간이 끝난다.

SAC의 표에는 행동 가치의 평균도 있어, 구간마다 그 값이 튀기 전(앞의 다섯 줄), 튄 첫 줄, 구간의 가장 큰 값으로 어떻게
바뀌었는지와, 받은 보상으로 셈한 값이 어디까지 내려갔는지를 함께 찍는다.

실행: python count_the_excursions_of_the_error.py <시드의 폴더가 든 폴더> [<폴더> ...]
"""

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

NAME_OF_THE_LOG = "training_log.csv"
COLUMN_OF_THE_ERROR = "mean_distance_at_the_end_of_a_target_with_noise_cm"
COLUMN_OF_THE_SUM_OF_REWARDS = "mean_sum_of_rewards_of_an_episode"
COLUMN_OF_THE_ACTION_VALUE = "mean_action_value"
ERROR_THAT_COUNTS_AS_LEARNED_CM = 5.0
ERROR_THAT_COUNTS_AS_AN_EXCURSION_CM = 10.0
DISCOUNT = 0.99
STEPS_OF_ONE_EPISODE = 360
ROWS_TO_LOOK_AT_BEFORE_AN_EXCURSION = 5


@dataclass
class Excursion:
    """오차가 튄 구간 하나. 돌아오지 못한 채 학습이 끝나면 has_come_back이 False다."""

    first_step: int
    last_step: int
    largest_error_cm: float
    rows_before: list[dict[str, str]]
    rows: list[dict[str, str]]
    has_come_back: bool = False


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="오차가 줄어든 뒤에 다시 튄 구간을 시드마다 센다.")
    parser.add_argument("folders", type=Path, nargs="+", help="seed_1, seed_2 … 폴더가 든 폴더")
    return parser.parse_args()


def rows_with_an_error(file_of_the_log: Path) -> list[dict[str, str]]:
    """표를 읽고, 끝난 에피소드가 없어 오차가 비어 있는 줄을 뺀다."""
    with file_of_the_log.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    kept_rows = []
    for row in rows:
        if row[COLUMN_OF_THE_ERROR] != "":
            kept_rows.append(row)
    return kept_rows


def excursions_in(rows: list[dict[str, str]]) -> list[Excursion]:
    """줄을 차례로 읽으며 튄 구간을 모은다."""
    excursions: list[Excursion] = []
    has_learned_once = False
    current: Excursion | None = None
    for index, row in enumerate(rows):
        error_cm = float(row[COLUMN_OF_THE_ERROR])
        steps_done = int(row["steps_done"])
        if error_cm <= ERROR_THAT_COUNTS_AS_LEARNED_CM:
            has_learned_once = True
            if current is not None:
                current.has_come_back = True
                current = None
            continue
        if current is None and has_learned_once and error_cm > ERROR_THAT_COUNTS_AS_AN_EXCURSION_CM:
            rows_before = rows[max(0, index - ROWS_TO_LOOK_AT_BEFORE_AN_EXCURSION) : index]
            current = Excursion(steps_done, steps_done, error_cm, rows_before, [])
            excursions.append(current)
        if current is not None:
            current.last_step = steps_done
            current.largest_error_cm = max(current.largest_error_cm, error_cm)
            current.rows.append(row)
    return excursions


def words_about_the_action_values(excursion: Excursion) -> str:
    """행동 가치의 열이 있는 표(SAC)이면, 그 값이 튀기 전과 뒤에 어떻게 바뀌었는지 적는다."""
    if COLUMN_OF_THE_ACTION_VALUE not in excursion.rows[0]:
        return ""
    values_before = []
    for row in excursion.rows_before:
        values_before.append(float(row[COLUMN_OF_THE_ACTION_VALUE]))
    values_inside = []
    values_from_the_rewards = []
    for row in excursion.rows:
        values_inside.append(float(row[COLUMN_OF_THE_ACTION_VALUE]))
        sum_of_rewards = float(row[COLUMN_OF_THE_SUM_OF_REWARDS])
        values_from_the_rewards.append(sum_of_rewards / STEPS_OF_ONE_EPISODE / (1.0 - DISCOUNT))
    return (
        f" | 행동 가치의 평균: 앞의 다섯 줄 {statistics.mean(values_before):.1f}, 튄 첫 줄 {values_inside[0]:.1f},"
        f" 가장 큰 값 {max(values_inside):.1f}"
        f" | 받은 보상으로 셈한 값의 가장 작은 값 {min(values_from_the_rewards):.1f}"
    )


def print_the_excursions_of_one_seed(folder: Path) -> int:
    rows = rows_with_an_error(folder / NAME_OF_THE_LOG)
    excursions = excursions_in(rows)
    print(f"  {folder.name}: 튄 구간 {len(excursions)}개(표의 마지막 줄 {int(rows[-1]['steps_done']):,}스텝)")
    for excursion in excursions:
        ending = "돌아옴"
        if not excursion.has_come_back:
            ending = "돌아오지 못하고 학습이 끝남"
        print(
            f"    {excursion.first_step:>7,}~{excursion.last_step:>7,}스텝"
            f" | 가장 큰 오차 {excursion.largest_error_cm:>5.2f} cm"
            f" | {ending}{words_about_the_action_values(excursion)}"
        )
    return len(excursions)


def main() -> None:
    arguments = parsed_arguments()
    print(
        f"오차가 {ERROR_THAT_COUNTS_AS_LEARNED_CM:.0f}cm 이하로 내려온 뒤에"
        f" {ERROR_THAT_COUNTS_AS_AN_EXCURSION_CM:.0f}cm를 넘은 구간을 센다."
    )
    for folder_of_the_seeds in arguments.folders:
        print(f"[{folder_of_the_seeds.name}]")
        total = 0
        for folder in sorted(folder_of_the_seeds.glob("seed_*")):
            total += print_the_excursions_of_one_seed(folder)
        print(f"  합계 {total}개")


if __name__ == "__main__":
    main()
