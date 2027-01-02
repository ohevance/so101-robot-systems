"""설정을 하나씩 바꾼 PPO의 학습에서, 결과가 그렇게 나온 이유를 추정하는 데 도움이 되는 숫자를 변형마다 한 줄로
출력한다.

compare_variants.py의 표는 결과(오차, 기준을 처음 통과한 스텝)를 보여 주고, 이 스크립트는 학습 과정을 보여 준다.
시드마다 학습 기록 표(training_log.csv)와 목표 300개의 평가 표(evaluation_of_the_reach_policy.csv)를 읽는다.

- 정책이 바뀐 크기: 신경망을 한 번 업데이트할 때 정책이 얼마나 달라졌는가(approximate_kl_divergence). 학습의 앞쪽
  절반의 중앙값
- 잘린 비율: 확률의 비율이 클리핑 범위를 벗어난 경험의 비율(clipped_fraction). 학습의 앞쪽 절반의 중앙값
- 표준편차: 탐색에 쓰는 명령의 표준편차(action_standard_deviation). 학습이 끝났을 때의 값
- 학습 초반의 표준편차와 오차: 307,200스텝(학습의 30%쯤)에서의 표준편차와, 그때의 평가 오차(목표 30개, cm).
  아직 오차가 큰데 표준편차가 먼저 줄어들었으면, 더 나은 명령을 찾아볼 수 있는 범위가 남지 않은 것이다
- 계속 움직인 목표: 평가의 목표 300개 가운데, 마지막 1초에도 관절이 1 rad/s보다 빠르게 움직인 목표의 수
- 크게 빗나간 목표: 4초가 끝났을 때 손끝에서 목표까지 5cm 넘게 남은 목표의 수

숫자는 모두 시드들의 중앙값(최솟값~최댓값)이다.

실행: python analyze_ppo_variant_trainings.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더>
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from compare_ppo_and_sac import (
    EVALUATION_TABLE_NAME,
    LOG_FILE_NAME,
    MOVING_SPEED_THRESHOLD_RADPS,
    SEED_DIRECTORY_PATTERN,
    format_median_and_range,
    read_rows,
)

POLICY_CHANGE_COLUMN = "approximate_kl_divergence"
CLIPPED_FRACTION_COLUMN = "clipped_fraction"
STANDARD_DEVIATION_COLUMN = "action_standard_deviation"
STEPS_COLUMN = "environment_steps"
EVALUATION_ERROR_COLUMN = "evaluation_mean_error_cm"
EARLY_STAGE_STEPS = 307_200
FINAL_ERROR_COLUMN = "final_error_cm"
LAST_SECOND_SPEED_COLUMN = "last_second_max_joint_speed_radps"
LARGE_MISS_THRESHOLD_CM = 5.0
DEFAULT_NAME = "default"


@dataclass
class TrainingAnalysis:
    """시드 하나의 학습에서 읽은 숫자."""

    policy_change: float
    clipped_fraction: float
    final_standard_deviation: float
    early_standard_deviation: float
    early_error_cm: float
    moving_target_count: int
    large_miss_count: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="설정을 하나씩 바꾼 PPO의 학습 과정을 변형마다 한 줄로 요약한다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    return parser.parse_args()


def find_early_stage_row(log_rows: list[dict[str, str]]) -> dict[str, str]:
    """학습 초반(307,200스텝)까지의 줄 가운데 평가가 적힌 마지막 줄. 평가는 몇 줄에 한 번만 적힌다."""
    last_evaluation_row = log_rows[0]
    for row in log_rows:
        if int(row[STEPS_COLUMN]) > EARLY_STAGE_STEPS:
            break
        if row[EVALUATION_ERROR_COLUMN] != "":
            last_evaluation_row = row
    return last_evaluation_row


def analyze_training(log_rows: list[dict[str, str]], evaluation_rows: list[dict[str, str]]) -> TrainingAnalysis:
    """학습 기록 표와 평가 표의 줄들에서 시드 하나의 숫자 5개를 계산한다."""
    first_half_rows = log_rows[: len(log_rows) // 2]
    policy_changes = [float(row[POLICY_CHANGE_COLUMN]) for row in first_half_rows]
    clipped_fractions = [float(row[CLIPPED_FRACTION_COLUMN]) for row in first_half_rows]
    moving_target_count = 0
    large_miss_count = 0
    for row in evaluation_rows:
        if float(row[LAST_SECOND_SPEED_COLUMN]) > MOVING_SPEED_THRESHOLD_RADPS:
            moving_target_count += 1
        if float(row[FINAL_ERROR_COLUMN]) > LARGE_MISS_THRESHOLD_CM:
            large_miss_count += 1
    early_stage_row = find_early_stage_row(log_rows)
    return TrainingAnalysis(
        policy_change=statistics.median(policy_changes),
        clipped_fraction=statistics.median(clipped_fractions),
        final_standard_deviation=float(log_rows[-1][STANDARD_DEVIATION_COLUMN]),
        early_standard_deviation=float(early_stage_row[STANDARD_DEVIATION_COLUMN]),
        early_error_cm=float(early_stage_row[EVALUATION_ERROR_COLUMN]),
        moving_target_count=moving_target_count,
        large_miss_count=large_miss_count,
    )


def analyze_all_seeds(directory: Path) -> list[TrainingAnalysis]:
    analyses = []
    for seed_directory in sorted(directory.glob(SEED_DIRECTORY_PATTERN)):
        log_rows = read_rows(seed_directory / LOG_FILE_NAME)
        evaluation_rows = read_rows(seed_directory / EVALUATION_TABLE_NAME)
        analyses.append(analyze_training(log_rows, evaluation_rows))
    return analyses


def format_analysis(analyses: list[TrainingAnalysis]) -> str:
    """시드들의 숫자를 중앙값(최솟값~최댓값)으로 모은 한 줄."""
    policy_changes = [analysis.policy_change for analysis in analyses]
    clipped_fractions = [analysis.clipped_fraction for analysis in analyses]
    standard_deviations = [analysis.final_standard_deviation for analysis in analyses]
    early_standard_deviations = [analysis.early_standard_deviation for analysis in analyses]
    early_errors_cm = [analysis.early_error_cm for analysis in analyses]
    moving_target_counts = [float(analysis.moving_target_count) for analysis in analyses]
    large_misses = [float(analysis.large_miss_count) for analysis in analyses]
    return (
        f"정책이 바뀐 크기 {format_median_and_range(policy_changes, 4)}"
        f" | 클리핑된 비율 {format_median_and_range(clipped_fractions, 2)}"
        f" | 표준편차 {format_median_and_range(standard_deviations, 3)}"
        f" | 학습 초반의 표준편차 {format_median_and_range(early_standard_deviations, 2)}"
        f" | 학습 초반의 오차 {format_median_and_range(early_errors_cm, 2)} cm"
        f" | 계속 움직인 목표 {format_median_and_range(moving_target_counts, 0)}"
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
