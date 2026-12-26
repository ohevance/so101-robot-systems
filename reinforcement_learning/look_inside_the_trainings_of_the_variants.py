"""하나씩 바꾼 PPO의 학습들에서, 결과가 그렇게 된 까닭을 짐작하게 해 주는 숫자를 변형마다 한 줄로 뽑는다.

compare_the_variants.py의 표는 '얼마나 잘 배웠나'(오차, 처음 이른 스텝)를 적는다. 이 도구는 '어떻게 배웠나'를 적는다.
시드마다 학습의 표(training_log.csv)와 목표 300개의 평가 표(evaluation_of_the_reach_policy.csv)를 읽는다.

- 바뀐 크기: 신경망을 한 번 고칠 때 정책이 얼마나 달라졌는가(approximate_divergence). 학습의 앞쪽 절반의 가운데값
- 잘린 비율: 확률의 비율이 클리핑 범위를 벗어난 경험의 비율(fraction_of_clipped_ratios). 앞쪽 절반의 가운데값
- 표준편차: 탐색에 쓰는 행동의 표준편차(mean_standard_deviation_of_the_actions). 학습이 끝났을 때의 값
- 이른 때의 표준편차와 오차: 307,200스텝(학습의 30%쯤)에서의 표준편차와, 그때의 평가 오차(목표 30개, cm).
  아직 서툰데(오차가 큰데) 표준편차가 먼저 줄어 있으면, 더 나은 행동을 찾아볼 폭이 남지 않은 것이다
- 계속 움직인 목표: 평가의 목표 300개 가운데, 마지막 1초에도 관절이 1 rad/s보다 빨리 돈 목표의 수
- 크게 빗나간 목표: 4초가 끝났을 때 손끝에서 목표까지 5cm를 넘게 남은 목표의 수

숫자는 모두 시드들의 가운데값(가장 작은 시드~가장 큰 시드)이다.

실행: python look_inside_the_trainings_of_the_variants.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더>
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from compare_the_reach_learning_of_ppo_and_sac import (
    NAME_OF_THE_LOG,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS,
    SPEED_THAT_COUNTS_AS_STILL_MOVING,
    rows_of,
    text_of_the_range,
)

COLUMN_OF_THE_CHANGE_OF_THE_POLICY = "approximate_divergence"
COLUMN_OF_THE_CLIPPED_RATIOS = "fraction_of_clipped_ratios"
COLUMN_OF_THE_STANDARD_DEVIATION = "mean_standard_deviation_of_the_actions"
COLUMN_OF_THE_STEPS = "steps_done"
COLUMN_OF_THE_ERROR_OF_THE_EVALUATION = "mean_distance_of_the_evaluation_cm"
STEPS_OF_THE_EARLY_LOOK = 307_200
COLUMN_OF_THE_DISTANCE_AT_THE_END = "distance_at_the_end_cm"
COLUMN_OF_THE_SPEED_IN_THE_LAST_SECOND = "largest_speed_of_a_joint_in_the_last_second_rad_per_s"
ERROR_OF_A_LARGE_MISS_CM = 5.0
NAME_OF_THE_DEFAULT = "default"


@dataclass
class InsideOfOneTraining:
    """시드 하나의 학습에서 읽은 것."""

    change_of_the_policy: float
    fraction_of_clipped_ratios: float
    standard_deviation_at_the_end: float
    standard_deviation_at_the_early_look: float
    error_at_the_early_look: float
    number_still_moving: int
    number_of_large_misses: int


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="하나씩 바꾼 PPO의 학습이 어떻게 배웠는지를 변형마다 한 줄로 적는다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    return parser.parse_args()


def row_of_the_early_look(rows_of_the_log: list[dict[str, str]]) -> dict[str, str]:
    """이른 때(307,200스텝)까지의 줄 가운데 평가가 적힌 마지막 줄. 평가는 몇 줄에 한 번만 적힌다."""
    row_with_an_evaluation = rows_of_the_log[0]
    for row in rows_of_the_log:
        if int(row[COLUMN_OF_THE_STEPS]) > STEPS_OF_THE_EARLY_LOOK:
            break
        if row[COLUMN_OF_THE_ERROR_OF_THE_EVALUATION] != "":
            row_with_an_evaluation = row
    return row_with_an_evaluation


def inside_of_the_training(
    rows_of_the_log: list[dict[str, str]], rows_of_the_evaluation: list[dict[str, str]]
) -> InsideOfOneTraining:
    """학습의 표와 평가 표의 줄들에서 시드 하나의 숫자 다섯을 뽑는다."""
    first_half = rows_of_the_log[: len(rows_of_the_log) // 2]
    changes = [float(row[COLUMN_OF_THE_CHANGE_OF_THE_POLICY]) for row in first_half]
    clipped = [float(row[COLUMN_OF_THE_CLIPPED_RATIOS]) for row in first_half]
    number_still_moving = 0
    number_of_large_misses = 0
    for row in rows_of_the_evaluation:
        if float(row[COLUMN_OF_THE_SPEED_IN_THE_LAST_SECOND]) > SPEED_THAT_COUNTS_AS_STILL_MOVING:
            number_still_moving += 1
        if float(row[COLUMN_OF_THE_DISTANCE_AT_THE_END]) > ERROR_OF_A_LARGE_MISS_CM:
            number_of_large_misses += 1
    early_row = row_of_the_early_look(rows_of_the_log)
    return InsideOfOneTraining(
        change_of_the_policy=statistics.median(changes),
        fraction_of_clipped_ratios=statistics.median(clipped),
        standard_deviation_at_the_end=float(rows_of_the_log[-1][COLUMN_OF_THE_STANDARD_DEVIATION]),
        standard_deviation_at_the_early_look=float(early_row[COLUMN_OF_THE_STANDARD_DEVIATION]),
        error_at_the_early_look=float(early_row[COLUMN_OF_THE_ERROR_OF_THE_EVALUATION]),
        number_still_moving=number_still_moving,
        number_of_large_misses=number_of_large_misses,
    )


def insides_of_all_seeds_in(folder: Path) -> list[InsideOfOneTraining]:
    insides = []
    for folder_of_a_seed in sorted(folder.glob(PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS)):
        rows_of_the_log = rows_of(folder_of_a_seed / NAME_OF_THE_LOG)
        rows_of_the_evaluation = rows_of(folder_of_a_seed / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
        insides.append(inside_of_the_training(rows_of_the_log, rows_of_the_evaluation))
    return insides


def line_of(insides: list[InsideOfOneTraining]) -> str:
    """시드들의 숫자를 가운데값(가장 작은 값~가장 큰 값)으로 모은 한 줄."""
    changes = [inside.change_of_the_policy for inside in insides]
    clipped = [inside.fraction_of_clipped_ratios for inside in insides]
    deviations = [inside.standard_deviation_at_the_end for inside in insides]
    early_deviations = [inside.standard_deviation_at_the_early_look for inside in insides]
    early_errors = [inside.error_at_the_early_look for inside in insides]
    still_moving = [float(inside.number_still_moving) for inside in insides]
    large_misses = [float(inside.number_of_large_misses) for inside in insides]
    return (
        f"바뀐 크기 {text_of_the_range(changes, 4)}"
        f" | 잘린 비율 {text_of_the_range(clipped, 2)}"
        f" | 표준편차 {text_of_the_range(deviations, 3)}"
        f" | 이른 때의 표준편차 {text_of_the_range(early_deviations, 2)}"
        f" | 이른 때의 오차 {text_of_the_range(early_errors, 2)} cm"
        f" | 계속 움직인 목표 {text_of_the_range(still_moving, 0)}"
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
