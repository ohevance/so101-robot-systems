"""커리큘럼에서 늦게 나온 목표일수록 오차가 큰지 확인한다.

커리큘럼은 목표를 무작위로 고르는 범위를 시작 자세의 손끝 근처(전체의 10%)에서 전체로 넓혀 간다. 범위가 전체의 몇
%까지 넓어져야 그 목표가 범위에 들어오는지(필요한 비율)를 목표마다 계산하면, 학습에서 일찍 나온 목표와 늦게 나온
목표를 나눌 수 있다. 평가는 전체 범위에서 무작위로 고른 목표 300개로 하므로, 평가 표의 목표를 이 비율에 따라 네
묶음으로 나눈다.

묶음: 필요한 비율이 50% 미만, 50~75%, 75~90%, 90% 이상. 정책의 폴더마다 한 줄을 출력하고, 묶음마다
목표의 수, 평균 오차(cm), 합격 기준(1.5cm)을 넘은 목표의 수를 적는다.

실행: python analyze_errors_by_curriculum_order.py <평가 표가 있는 폴더> [<폴더> ...]
"""

import argparse
import statistics
from pathlib import Path

import numpy
from compare_ppo_and_sac import (
    EVALUATION_TABLE_NAME,
    SUCCESS_THRESHOLD_CM,
    read_rows,
)
from so101_reach_environment import (
    MAX_TARGET_POSITION,
    MIN_TARGET_POSITION,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)

TARGET_POSITION_COLUMNS = ("target_x_m", "target_y_m", "target_z_m")
FINAL_ERROR_COLUMN = "final_error_cm"
# 묶음의 경계(필요한 비율). 마지막 묶음에는 1.0도 들어간다.
GROUP_LOWER_BOUNDS = (0.0, 0.5, 0.75, 0.9)
PERCENT = 100


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="커리큘럼에서 늦게 나온 목표일수록 오차가 큰지 확인한다.")
    parser.add_argument("folders", type=Path, nargs="+", help="evaluation_of_the_reach_policy.csv가 있는 폴더")
    return parser.parse_args()


def get_initial_gripper_position() -> numpy.ndarray:
    """시작 자세에서의 손끝의 위치(m). 커리큘럼의 범위는 이 위치를 중심으로 넓어진다."""
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    position = environment.initial_gripper_position.copy()
    environment.close()
    return position


def compute_required_range_fraction(target: numpy.ndarray, initial_position: numpy.ndarray) -> float:
    """목표가 범위에 들어오려면 범위가 전체의 얼마(0~1)까지 넓어져야 하는지 계산한다.

    범위는 전체 범위 안에서 시작 위치에 가장 가까운 점을 남기고 각 변을 같은 비율로 넓힌 것이다
    (so101_reach_environment.compute_target_range). 그래서 축마다 필요한 비율을 구해 가장 큰 것을 쓴다.
    """
    min_position = numpy.asarray(MIN_TARGET_POSITION)
    max_position = numpy.asarray(MAX_TARGET_POSITION)
    nearest_point = numpy.clip(initial_position, min_position, max_position)
    range_fractions = []
    for axis in range(len(target)):
        if target[axis] >= nearest_point[axis]:
            available_distance = max_position[axis] - nearest_point[axis]
            required_distance = target[axis] - nearest_point[axis]
        else:
            available_distance = nearest_point[axis] - min_position[axis]
            required_distance = nearest_point[axis] - target[axis]
        if available_distance > 0.0:
            range_fractions.append(required_distance / available_distance)
    return float(max(range_fractions))


def find_group_index(range_fraction: float) -> int:
    """필요한 비율이 속한 묶음의 번호(0부터). 경계의 값은 위쪽 묶음에 넣는다."""
    group_index = 0
    for index, lower_bound in enumerate(GROUP_LOWER_BOUNDS):
        if range_fraction >= lower_bound:
            group_index = index
    return group_index


def group_errors(evaluation_rows: list[dict[str, str]], initial_position: numpy.ndarray) -> list[list[float]]:
    """평가 표에 있는 목표들의 마지막 오차(cm)를 묶음마다 모은다."""
    errors_cm: list[list[float]] = [[] for _ in GROUP_LOWER_BOUNDS]
    for row in evaluation_rows:
        target = numpy.array([float(row[column]) for column in TARGET_POSITION_COLUMNS])
        range_fraction = compute_required_range_fraction(target, initial_position)
        errors_cm[find_group_index(range_fraction)].append(float(row[FINAL_ERROR_COLUMN]))
    return errors_cm


def format_group(group_index: int, errors_cm: list[float]) -> str:
    name = f"{GROUP_LOWER_BOUNDS[group_index] * PERCENT:.0f}%부터"
    if not errors_cm:
        return f"{name} 목표 없음"
    failed_target_count = sum(1 for error in errors_cm if error > SUCCESS_THRESHOLD_CM)
    return (
        f"{name} {len(errors_cm):3d}개 평균 {statistics.mean(errors_cm):5.2f} cm,"
        f" 기준을 넘은 목표 {failed_target_count:3d}개"
    )


def main() -> None:
    arguments = parse_arguments()
    initial_position = get_initial_gripper_position()
    print(f"시작 자세의 손끝(m): [{initial_position[0]:+.4f} {initial_position[1]:+.4f} {initial_position[2]:+.4f}]")
    for directory in arguments.folders:
        errors_cm = group_errors(read_rows(directory / EVALUATION_TABLE_NAME), initial_position)
        texts = [format_group(group_index, group_errors_cm) for group_index, group_errors_cm in enumerate(errors_cm)]
        print(f"{directory.parent.name}/{directory.name:<8} | " + " | ".join(texts))


if __name__ == "__main__":
    main()
