"""설정을 하나씩 바꾼 SAC의 학습에서, 결과가 그렇게 나온 이유를 추정하는 데 도움이 되는 숫자를 변형마다 한 줄로
출력한다.

analyze_ppo_variant_trainings.py가 PPO의 표로 하는 일을 SAC의 표로 한다.
시드마다 학습 기록 표(training_log.csv), 사용한 설정값(settings.json), 목표 300개의 평가 표를 읽는다.

- 튄 구간: 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간(count_error_excursions.py의 규칙).
  시드들의 합과, 가장 적은 시드와 가장 많은 시드의 수를 적는다
- 튄 구간의 비율: 학습 기록 표의 줄 가운데 튄 구간 안에 있는 줄의 비율. 구간이 짧으면 개수가 많아도 비율은 작다
- 가장 긴 구간: 튄 구간 가운데 가장 긴 것의 길이(스텝). 표의 한 줄이 2,048스텝이다
- 줄어들지 않은 구간: 오차가 다시 5cm 이하로 내려오기 전에 학습이 끝난 구간의 수
- 예측의 크기: 행동 가치의 예측(mean_action_value)을 '보상으로 받을 수 있는 최댓값'으로 나눈 것.
  한 스텝의 보상은 목표에 가까울 때 받는 항(가중치 0.5)이 가장 클 때도 0.5를 넘지 못한다. 시간이 다 되어 끝난
  에피소드는 과제가 끝난 것으로 계산하지 않으므로, 최댓값은 0.5 ÷ (1 − 할인율)이다.
- 나올 수 없는 예측: 예측의 크기가 1을 넘은 줄. 다만 정책의 엔트로피가 0보다 큰 줄은 세지 않는다.
  SAC의 행동 가치에는 엔트로피 항(엔트로피 계수 × 정책의 엔트로피)도 들어 있어서, 엔트로피가 0보다 크면 이 항 때문에
  1을 넘을 수 있다(학습의 맨 앞부분과, 엔트로피 계수를 0.2로 고정한 학습). 엔트로피가 0 이하이면 이 항도 0 이하이므로,
  1을 넘은 예측은 실제로 나올 수 없는 값이다. 그런 줄의 수와, 그 가운데 튄 구간 안에 있는 줄의 수를 적는다.
- 최대 예측과 마지막 예측: 엔트로피가 0 이하인 줄 가운데 가장 큰 값과, 마지막 10줄의 평균
- 엔트로피 계수와 정책의 엔트로피: 마지막 10줄의 평균
- 크게 빗나간 목표: 평가의 목표 300개 가운데 4초가 끝났을 때 5cm 넘게 남은 목표의 수

개수는 시드들의 합이고, 비율과 크기는 시드들의 중앙값(최솟값~최댓값)이다.

실행: python analyze_sac_variant_trainings.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더>
"""

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from command_line_settings import SETTINGS_FILE_NAME
from compare_ppo_and_sac import (
    EVALUATION_TABLE_NAME,
    LOG_FILE_NAME,
    SEED_DIRECTORY_PATTERN,
    format_median_and_range,
    read_rows,
)
from count_error_excursions import ACTION_VALUE_COLUMN, find_excursions, read_rows_with_error
from sac import SacSettings
from so101_reach_environment import NEARNESS_WEIGHT

STEPS_COLUMN = "environment_steps"
ENTROPY_COEFFICIENT_COLUMN = "entropy_coefficient"
POLICY_ENTROPY_COLUMN = "policy_entropy"
FINAL_ERROR_COLUMN = "final_error_cm"
LARGE_MISS_THRESHOLD_CM = 5.0
FINAL_ROW_COUNT = 10
PERCENT = 100.0
SAC_SETTINGS_KEY = "SAC"
DEFAULT_NAME = "default"


@dataclass
class TrainingAnalysis:
    """시드 하나의 학습에서 읽은 숫자."""

    excursion_count: int
    unrecovered_excursion_count: int
    excursion_row_percentage: float
    max_excursion_steps: int
    impossible_row_count: int
    impossible_row_count_in_excursions: int
    max_prediction_ratio: float
    final_prediction_ratio: float
    final_entropy_coefficient: float
    final_policy_entropy: float
    large_miss_count: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="설정을 하나씩 바꾼 SAC의 학습 과정을 변형마다 한 줄로 요약한다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    return parser.parse_args()


def read_discount(seed_directory: Path) -> float:
    """그 학습이 사용한 할인율. 설정 파일이 없는 폴더(설정값을 바꾸는 기능을 만들기 전의 결과)는 기본값이다."""
    settings_file = seed_directory / SETTINGS_FILE_NAME
    if not settings_file.exists():
        return SacSettings().discount
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    return float(settings[SAC_SETTINGS_KEY]["values"]["discount"])


def compute_max_discounted_return(discount: float) -> float:
    """스텝마다 보상을 최대로 계속 받을 때의, 할인한 보상의 합."""
    return NEARNESS_WEIGHT / (1.0 - discount)


def extract_numbers(rows: list[dict[str, str]], column: str) -> list[float]:
    """그 열에서 숫자인 값만 모은다(신경망을 업데이트하기 전의 줄에는 nan이 적혀 있다)."""
    numbers = []
    for row in rows:
        value = float(row[column])
        if not math.isnan(value):
            numbers.append(value)
    return numbers


def analyze_training(
    log_rows: list[dict[str, str]], evaluation_rows: list[dict[str, str]], discount: float
) -> TrainingAnalysis:
    """학습 기록 표(오차가 적힌 줄들)와 평가 표에서 시드 하나의 숫자를 계산한다."""
    excursions = find_excursions(log_rows)
    excursion_row_count = 0
    unrecovered_excursion_count = 0
    max_excursion_steps = 0
    steps_per_row = int(log_rows[1][STEPS_COLUMN]) - int(log_rows[0][STEPS_COLUMN])
    excursion_steps: set[int] = set()
    for excursion in excursions:
        excursion_row_count += len(excursion.rows)
        if not excursion.has_recovered:
            unrecovered_excursion_count += 1
        excursion_length_steps = excursion.last_step - excursion.first_step + steps_per_row
        max_excursion_steps = max(max_excursion_steps, excursion_length_steps)
        for row in excursion.rows:
            excursion_steps.add(int(row[STEPS_COLUMN]))
    max_discounted_return = compute_max_discounted_return(discount)
    max_prediction_ratio = 0.0
    impossible_row_count = 0
    impossible_row_count_in_excursions = 0
    for row in log_rows:
        prediction = float(row[ACTION_VALUE_COLUMN])
        if math.isnan(prediction) or float(row[POLICY_ENTROPY_COLUMN]) > 0.0:
            continue
        max_prediction_ratio = max(max_prediction_ratio, prediction / max_discounted_return)
        if prediction > max_discounted_return:
            impossible_row_count += 1
            if int(row[STEPS_COLUMN]) in excursion_steps:
                impossible_row_count_in_excursions += 1
    final_rows = log_rows[-FINAL_ROW_COUNT:]
    large_miss_count = 0
    for row in evaluation_rows:
        if float(row[FINAL_ERROR_COLUMN]) > LARGE_MISS_THRESHOLD_CM:
            large_miss_count += 1
    return TrainingAnalysis(
        excursion_count=len(excursions),
        unrecovered_excursion_count=unrecovered_excursion_count,
        excursion_row_percentage=PERCENT * excursion_row_count / len(log_rows),
        max_excursion_steps=max_excursion_steps,
        impossible_row_count=impossible_row_count,
        impossible_row_count_in_excursions=impossible_row_count_in_excursions,
        max_prediction_ratio=max_prediction_ratio,
        final_prediction_ratio=statistics.mean(extract_numbers(final_rows, ACTION_VALUE_COLUMN))
        / max_discounted_return,
        final_entropy_coefficient=statistics.mean(extract_numbers(final_rows, ENTROPY_COEFFICIENT_COLUMN)),
        final_policy_entropy=statistics.mean(extract_numbers(final_rows, POLICY_ENTROPY_COLUMN)),
        large_miss_count=large_miss_count,
    )


def analyze_all_seeds(directory: Path) -> list[TrainingAnalysis]:
    analyses = []
    for seed_directory in sorted(directory.glob(SEED_DIRECTORY_PATTERN)):
        log_rows = read_rows_with_error(seed_directory / LOG_FILE_NAME)
        evaluation_rows = read_rows(seed_directory / EVALUATION_TABLE_NAME)
        analyses.append(analyze_training(log_rows, evaluation_rows, read_discount(seed_directory)))
    return analyses


def format_analysis(analyses: list[TrainingAnalysis]) -> str:
    """시드들의 숫자를 모은 한 줄. 개수는 합으로, 비율과 크기는 중앙값(최솟값~최댓값)으로 적는다."""
    total_excursion_count = 0
    total_unrecovered_count = 0
    max_excursion_steps = 0
    total_impossible_row_count = 0
    total_impossible_row_count_in_excursions = 0
    seed_count_with_impossible_rows = 0
    for analysis in analyses:
        total_excursion_count += analysis.excursion_count
        total_unrecovered_count += analysis.unrecovered_excursion_count
        max_excursion_steps = max(max_excursion_steps, analysis.max_excursion_steps)
        total_impossible_row_count += analysis.impossible_row_count
        total_impossible_row_count_in_excursions += analysis.impossible_row_count_in_excursions
        if analysis.impossible_row_count > 0:
            seed_count_with_impossible_rows += 1
    excursion_counts = [analysis.excursion_count for analysis in analyses]
    excursion_percentages = [analysis.excursion_row_percentage for analysis in analyses]
    max_prediction_ratios = [analysis.max_prediction_ratio for analysis in analyses]
    final_prediction_ratios = [analysis.final_prediction_ratio for analysis in analyses]
    entropy_coefficients = [analysis.final_entropy_coefficient for analysis in analyses]
    policy_entropies = [analysis.final_policy_entropy for analysis in analyses]
    large_misses = [float(analysis.large_miss_count) for analysis in analyses]
    return (
        f"튄 구간 {total_excursion_count:>2}개(시드마다 {min(excursion_counts)}~{max(excursion_counts)}개)"
        f" | 튄 구간의 비율 {format_median_and_range(excursion_percentages, 1)}%"
        f" | 가장 긴 구간 {max_excursion_steps:>7,}스텝"
        f" | 줄어들지 않은 구간 {total_unrecovered_count}개"
        f" | 나올 수 없는 예측 {total_impossible_row_count:>3}개(시드 {seed_count_with_impossible_rows}개,"
        f" 튄 구간 안 {total_impossible_row_count_in_excursions}개)"
        f" | 최대 예측 {format_median_and_range(max_prediction_ratios, 2)}배"
        f" | 마지막 예측 {format_median_and_range(final_prediction_ratios, 2)}배"
        f" | 엔트로피 계수 {format_median_and_range(entropy_coefficients, 4)}"
        f" | 정책의 엔트로피 {format_median_and_range(policy_entropies, 2)}"
        f" | 크게 빗나간 목표 {format_median_and_range(large_misses, 0)}"
    )


def main() -> None:
    arguments = parse_arguments()
    variant_directories = [directory for directory in sorted(arguments.variants.iterdir()) if directory.is_dir()]
    names = [DEFAULT_NAME] + [directory.name for directory in variant_directories]
    width = max(len(name) for name in names)
    print(f"{DEFAULT_NAME:<{width}} | {format_analysis(analyze_all_seeds(arguments.default))}")
    for directory in variant_directories:
        print(f"{directory.name:<{width}} | {format_analysis(analyze_all_seeds(directory))}")


if __name__ == "__main__":
    main()
