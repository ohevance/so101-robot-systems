"""평가의 목표를 '커리큘럼이 그 목표까지 넓어진 때'로 나눠, 늦게 나온 목표일수록 오차가 큰지 본다.

커리큘럼은 목표를 뽑는 범위를 시작 자세의 손끝 가까이(전체의 10%)에서 전체로 넓혀 간다. 범위가 전체의 몇 %가 돼야
그 목표가 범위에 들어오는가(필요한 넓이)를 목표마다 셈하면, 학습에서 일찍 나온 목표와 늦게 나온 목표를 가를 수 있다.
평가는 처음부터 전체 범위에서 뽑은 목표 300개로 하므로, 평가 표의 목표를 이 넓이로 네 묶음으로 나눈다.

묶음: 필요한 넓이가 50% 미만, 50~75%, 75~90%, 90% 이상. 정책의 폴더마다 한 줄에, 묶음마다
목표의 수, 평균 오차(cm), 기준 오차(1.5cm) 밖인 목표의 수를 적는다.

실행: python look_at_the_errors_by_when_the_curriculum_reached_a_target.py <평가 표가 있는 폴더> [<폴더> ...]
"""

import argparse
import statistics
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    CRITERION_IN_CENTIMETERS,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    rows_of,
)
from so101_reach_environment import (
    HIGHEST_POSITION_OF_A_TARGET,
    LOWEST_POSITION_OF_A_TARGET,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)

COLUMNS_OF_THE_POSITION_OF_A_TARGET = ("target_x_m", "target_y_m", "target_z_m")
COLUMN_OF_THE_DISTANCE_AT_THE_END = "distance_at_the_end_cm"
# 묶음의 경계(필요한 넓이). 마지막 묶음은 1.0까지 넣는다.
EDGES_OF_THE_GROUPS = (0.0, 0.5, 0.75, 0.9)
PERCENT = 100


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="커리큘럼이 늦게 보여 준 목표일수록 오차가 큰지 본다.")
    parser.add_argument("folders", type=Path, nargs="+", help="evaluation_of_the_reach_policy.csv가 있는 폴더")
    return parser.parse_args()


def position_of_the_gripper_at_the_start() -> numpy.ndarray:
    """시작 자세에서의 손끝의 자리(m). 커리큘럼의 범위가 이 자리를 가운데 두고 넓어진다."""
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    position = environment.position_of_the_gripper_at_the_start.copy()
    environment.close()
    return position


def share_of_the_range_needed_for(target: numpy.ndarray, start: numpy.ndarray) -> float:
    """목표가 범위에 들어오려면 범위가 전체의 얼마(0~1)까지 넓어져야 하는가.

    범위는 전체 범위 안에서 시작 자리에 가장 가까운 점을 남기고 각 변을 같은 비율로 넓힌 것이다
    (so101_reach_environment.range_of_the_targets_around). 그래서 축마다 필요한 비율을 구해 가장 큰 것을 고른다.
    """
    lowest = numpy.asarray(LOWEST_POSITION_OF_A_TARGET)
    highest = numpy.asarray(HIGHEST_POSITION_OF_A_TARGET)
    nearest_point = numpy.clip(start, lowest, highest)
    shares = []
    for axis in range(len(target)):
        if target[axis] >= nearest_point[axis]:
            room = highest[axis] - nearest_point[axis]
            needed = target[axis] - nearest_point[axis]
        else:
            room = nearest_point[axis] - lowest[axis]
            needed = nearest_point[axis] - target[axis]
        if room > 0.0:
            shares.append(needed / room)
    return float(max(shares))


def number_of_the_group_of(share: float) -> int:
    """필요한 넓이가 속한 묶음의 번호(0부터). 경계의 값은 위쪽 묶음에 넣는다."""
    number = 0
    for index, edge in enumerate(EDGES_OF_THE_GROUPS):
        if share >= edge:
            number = index
    return number


def errors_by_group(rows_of_the_evaluation: list[dict[str, str]], start: numpy.ndarray) -> list[list[float]]:
    """평가 표의 목표들의 끝의 오차(cm)를 묶음마다 모은다."""
    errors: list[list[float]] = [[] for _ in EDGES_OF_THE_GROUPS]
    for row in rows_of_the_evaluation:
        target = numpy.array([float(row[column]) for column in COLUMNS_OF_THE_POSITION_OF_A_TARGET])
        share = share_of_the_range_needed_for(target, start)
        errors[number_of_the_group_of(share)].append(float(row[COLUMN_OF_THE_DISTANCE_AT_THE_END]))
    return errors


def text_of_the_group(number: int, errors: list[float]) -> str:
    name = f"{EDGES_OF_THE_GROUPS[number] * PERCENT:.0f}%부터"
    if not errors:
        return f"{name} 목표 없음"
    number_outside = sum(1 for error in errors if error > CRITERION_IN_CENTIMETERS)
    return f"{name} {len(errors):3d}개 평균 {statistics.mean(errors):5.2f} cm, 기준 밖 {number_outside:3d}개"


def main() -> None:
    arguments = parsed_arguments()
    start = position_of_the_gripper_at_the_start()
    print(f"시작 자세의 손끝(m): [{start[0]:+.4f} {start[1]:+.4f} {start[2]:+.4f}]")
    for folder in arguments.folders:
        errors = errors_by_group(rows_of(folder / NAME_OF_THE_TABLE_OF_THE_EVALUATION), start)
        texts = [text_of_the_group(number, errors_of_a_group) for number, errors_of_a_group in enumerate(errors)]
        print(f"{folder.parent.name}/{folder.name:<8} | " + " | ".join(texts))


if __name__ == "__main__":
    main()
