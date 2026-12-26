"""하나씩 바꾼 SAC의 학습들에서, 결과가 그렇게 된 까닭을 짐작하게 해 주는 숫자를 변형마다 한 줄로 뽑는다.

look_inside_the_trainings_of_the_variants.py가 PPO의 표에서 하는 일을 SAC의 표에서 한다.
시드마다 학습의 표(training_log.csv), 쓴 설정값(settings.json), 목표 300개의 평가 표를 읽는다.

- 튄 구간: 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간(count_the_excursions_of_the_error.py의 규칙).
  시드들의 합과, 가장 적은 시드와 가장 많은 시드의 수를 적는다
- 튄 구간에 든 학습: 학습의 표의 줄 가운데 튄 구간 안에 있는 줄의 비율. 구간이 짧으면 수가 많아도 작다
- 가장 긴 구간: 튄 구간 가운데 가장 긴 것의 길이(스텝). 표의 한 줄이 2,048스텝이다
- 돌아오지 못한 구간: 오차가 다시 5cm 이하로 내려오기 전에 학습이 끝난 구간의 수
- 예측의 크기: 행동 가치의 예측(mean_action_value)을 '보상으로 얻을 수 있는 가장 큰 값'으로 나눈 것.
  한 스텝의 보상은 가까움의 항(가중치 0.5)이 가장 클 때도 0.5를 넘지 못하고, 시간이 다 되어 끝난 에피소드는
  끝으로 치지 않으므로, 가장 큰 값은 0.5 ÷ (1 − 할인율)이다.
- 받을 수 없는 예측: 예측의 크기가 1을 넘은 줄. 다만 정책의 엔트로피가 0보다 큰 줄은 세지 않는다.
  SAC의 행동 가치에는 엔트로피의 덤(엔트로피 계수 × 정책의 엔트로피)도 들어 있어, 엔트로피가 0보다 크면
  덤만으로 1을 넘을 수 있다(학습의 맨 앞과, 엔트로피 계수를 0.2로 고정한 학습). 엔트로피가 0 이하면 덤이
  0 이하이므로, 1을 넘은 예측은 받을 수 없는 값이다. 그런 줄의 수와, 그 가운데 튄 구간 안에 있는 줄의 수를 적는다.
- 가장 컸던 예측과 끝의 예측: 엔트로피가 0 이하인 줄 가운데 가장 컸던 크기와, 마지막 열 줄의 평균 크기
- 엔트로피 계수와 정책의 엔트로피: 마지막 열 줄의 평균
- 크게 빗나간 목표: 평가의 목표 300개 가운데 4초가 끝났을 때 5cm를 넘게 남은 목표의 수

수는 시드들의 합이고, 비율과 크기는 시드들의 가운데값(가장 작은 시드~가장 큰 시드)이다.

실행: python look_inside_the_sac_trainings_of_the_variants.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더>
"""

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from compare_the_reach_learning_of_ppo_and_sac import (
    NAME_OF_THE_LOG,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS,
    rows_of,
    text_of_the_range,
)
from count_the_excursions_of_the_error import COLUMN_OF_THE_ACTION_VALUE, excursions_in, rows_with_an_error
from sac import SettingsOfSac
from settings_from_the_command import NAME_OF_THE_FILE_OF_THE_SETTINGS
from so101_reach_environment import WEIGHT_OF_BEING_NEAR

COLUMN_OF_THE_STEPS = "steps_done"
COLUMN_OF_THE_ENTROPY_COEFFICIENT = "entropy_coefficient"
COLUMN_OF_THE_ENTROPY_OF_THE_POLICY = "entropy_of_the_policy"
COLUMN_OF_THE_DISTANCE_AT_THE_END = "distance_at_the_end_cm"
ERROR_OF_A_LARGE_MISS_CM = 5.0
NUMBER_OF_LAST_ROWS = 10
PERCENT = 100.0
NAME_OF_THE_ALGORITHM_IN_THE_SETTINGS = "SAC"
NAME_OF_THE_DEFAULT = "default"


@dataclass
class InsideOfOneTraining:
    """시드 하나의 학습에서 읽은 것."""

    number_of_excursions: int
    number_of_excursions_that_did_not_come_back: int
    percent_of_rows_in_excursions: float
    steps_of_the_longest_excursion: int
    number_of_rows_with_an_impossible_prediction: int
    number_of_those_rows_inside_excursions: int
    largest_prediction_over_the_most_possible: float
    last_prediction_over_the_most_possible: float
    entropy_coefficient_at_the_end: float
    entropy_of_the_policy_at_the_end: float
    number_of_large_misses: int


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="하나씩 바꾼 SAC의 학습이 어떻게 배웠는지를 변형마다 한 줄로 적는다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    return parser.parse_args()


def discount_used_in(folder_of_a_seed: Path) -> float:
    """그 학습이 쓴 할인율. 설정 파일이 없는 폴더(값을 바꿀 수 있게 하기 전의 결과)는 기본값이다."""
    file_of_the_settings = folder_of_a_seed / NAME_OF_THE_FILE_OF_THE_SETTINGS
    if not file_of_the_settings.exists():
        return SettingsOfSac().discount
    settings = json.loads(file_of_the_settings.read_text(encoding="utf-8"))
    return float(settings[NAME_OF_THE_ALGORITHM_IN_THE_SETTINGS]["values"]["discount"])


def most_possible_sum_of_rewards(discount: float) -> float:
    """스텝마다 가장 큰 보상을 끝없이 받을 때의, 할인한 보상의 합."""
    return WEIGHT_OF_BEING_NEAR / (1.0 - discount)


def numbers_in(rows: list[dict[str, str]], column: str) -> list[float]:
    """그 열의 값 가운데 숫자인 것만 모은다(신경망을 고치기 전의 줄에는 nan이 적혀 있다)."""
    numbers = []
    for row in rows:
        value = float(row[column])
        if not math.isnan(value):
            numbers.append(value)
    return numbers


def inside_of_the_training(
    rows_of_the_log: list[dict[str, str]], rows_of_the_evaluation: list[dict[str, str]], discount: float
) -> InsideOfOneTraining:
    """학습의 표(오차가 적힌 줄들)와 평가 표에서 시드 하나의 숫자를 뽑는다."""
    excursions = excursions_in(rows_of_the_log)
    number_of_rows_in_excursions = 0
    number_that_did_not_come_back = 0
    steps_of_the_longest_excursion = 0
    steps_of_one_row = int(rows_of_the_log[1][COLUMN_OF_THE_STEPS]) - int(rows_of_the_log[0][COLUMN_OF_THE_STEPS])
    steps_inside_excursions: set[int] = set()
    for excursion in excursions:
        number_of_rows_in_excursions += len(excursion.rows)
        if not excursion.has_come_back:
            number_that_did_not_come_back += 1
        steps_of_this_excursion = excursion.last_step - excursion.first_step + steps_of_one_row
        steps_of_the_longest_excursion = max(steps_of_the_longest_excursion, steps_of_this_excursion)
        for row in excursion.rows:
            steps_inside_excursions.add(int(row[COLUMN_OF_THE_STEPS]))
    most_possible = most_possible_sum_of_rewards(discount)
    largest_prediction = 0.0
    number_of_impossible_rows = 0
    number_of_impossible_rows_inside_excursions = 0
    for row in rows_of_the_log:
        prediction = float(row[COLUMN_OF_THE_ACTION_VALUE])
        if math.isnan(prediction) or float(row[COLUMN_OF_THE_ENTROPY_OF_THE_POLICY]) > 0.0:
            continue
        largest_prediction = max(largest_prediction, prediction / most_possible)
        if prediction > most_possible:
            number_of_impossible_rows += 1
            if int(row[COLUMN_OF_THE_STEPS]) in steps_inside_excursions:
                number_of_impossible_rows_inside_excursions += 1
    last_rows = rows_of_the_log[-NUMBER_OF_LAST_ROWS:]
    number_of_large_misses = 0
    for row in rows_of_the_evaluation:
        if float(row[COLUMN_OF_THE_DISTANCE_AT_THE_END]) > ERROR_OF_A_LARGE_MISS_CM:
            number_of_large_misses += 1
    return InsideOfOneTraining(
        number_of_excursions=len(excursions),
        number_of_excursions_that_did_not_come_back=number_that_did_not_come_back,
        percent_of_rows_in_excursions=PERCENT * number_of_rows_in_excursions / len(rows_of_the_log),
        steps_of_the_longest_excursion=steps_of_the_longest_excursion,
        number_of_rows_with_an_impossible_prediction=number_of_impossible_rows,
        number_of_those_rows_inside_excursions=number_of_impossible_rows_inside_excursions,
        largest_prediction_over_the_most_possible=largest_prediction,
        last_prediction_over_the_most_possible=statistics.mean(numbers_in(last_rows, COLUMN_OF_THE_ACTION_VALUE))
        / most_possible,
        entropy_coefficient_at_the_end=statistics.mean(numbers_in(last_rows, COLUMN_OF_THE_ENTROPY_COEFFICIENT)),
        entropy_of_the_policy_at_the_end=statistics.mean(numbers_in(last_rows, COLUMN_OF_THE_ENTROPY_OF_THE_POLICY)),
        number_of_large_misses=number_of_large_misses,
    )


def insides_of_all_seeds_in(folder: Path) -> list[InsideOfOneTraining]:
    insides = []
    for folder_of_a_seed in sorted(folder.glob(PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS)):
        rows_of_the_log = rows_with_an_error(folder_of_a_seed / NAME_OF_THE_LOG)
        rows_of_the_evaluation = rows_of(folder_of_a_seed / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
        insides.append(
            inside_of_the_training(rows_of_the_log, rows_of_the_evaluation, discount_used_in(folder_of_a_seed))
        )
    return insides


def line_of(insides: list[InsideOfOneTraining]) -> str:
    """시드들의 숫자를 모은 한 줄. 수는 합으로, 비율과 크기는 가운데값(가장 작은 값~가장 큰 값)으로 적는다."""
    total_of_excursions = 0
    total_that_did_not_come_back = 0
    steps_of_the_longest_excursion = 0
    total_of_impossible_rows = 0
    total_of_impossible_rows_inside_excursions = 0
    number_of_seeds_with_an_impossible_row = 0
    for inside in insides:
        total_of_excursions += inside.number_of_excursions
        total_that_did_not_come_back += inside.number_of_excursions_that_did_not_come_back
        steps_of_the_longest_excursion = max(steps_of_the_longest_excursion, inside.steps_of_the_longest_excursion)
        total_of_impossible_rows += inside.number_of_rows_with_an_impossible_prediction
        total_of_impossible_rows_inside_excursions += inside.number_of_those_rows_inside_excursions
        if inside.number_of_rows_with_an_impossible_prediction > 0:
            number_of_seeds_with_an_impossible_row += 1
    numbers_of_excursions = [inside.number_of_excursions for inside in insides]
    percents = [inside.percent_of_rows_in_excursions for inside in insides]
    largest_predictions = [inside.largest_prediction_over_the_most_possible for inside in insides]
    last_predictions = [inside.last_prediction_over_the_most_possible for inside in insides]
    coefficients = [inside.entropy_coefficient_at_the_end for inside in insides]
    entropies = [inside.entropy_of_the_policy_at_the_end for inside in insides]
    large_misses = [float(inside.number_of_large_misses) for inside in insides]
    return (
        f"튄 구간 {total_of_excursions:>2}개(시드마다 {min(numbers_of_excursions)}~{max(numbers_of_excursions)}개)"
        f" | 튄 구간에 든 학습 {text_of_the_range(percents, 1)}%"
        f" | 가장 긴 구간 {steps_of_the_longest_excursion:>7,}스텝"
        f" | 돌아오지 못한 구간 {total_that_did_not_come_back}개"
        f" | 받을 수 없는 예측을 한 줄 {total_of_impossible_rows:>3}개(시드 {number_of_seeds_with_an_impossible_row}개,"
        f" 튄 구간 안 {total_of_impossible_rows_inside_excursions}개)"
        f" | 가장 컸던 예측 {text_of_the_range(largest_predictions, 2)}배"
        f" | 끝의 예측 {text_of_the_range(last_predictions, 2)}배"
        f" | 엔트로피 계수 {text_of_the_range(coefficients, 4)}"
        f" | 정책의 엔트로피 {text_of_the_range(entropies, 2)}"
        f" | 크게 빗나간 목표 {text_of_the_range(large_misses, 0)}"
    )


def main() -> None:
    arguments = parsed_arguments()
    folders_of_the_variants = [folder for folder in sorted(arguments.variants.iterdir()) if folder.is_dir()]
    names = [NAME_OF_THE_DEFAULT] + [folder.name for folder in folders_of_the_variants]
    width = max(len(name) for name in names)
    print(f"{NAME_OF_THE_DEFAULT:<{width}} | {line_of(insides_of_all_seeds_in(arguments.default))}")
    for folder in folders_of_the_variants:
        print(f"{folder.name:<{width}} | {line_of(insides_of_all_seeds_in(folder))}")


if __name__ == "__main__":
    main()
