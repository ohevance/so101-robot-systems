"""평가의 목표 300개를 다시 돌리며, 손끝이 목표에 언제 들어왔고 들어온 뒤에 그 자리에 머물렀는지를 잰다.

평가 표(evaluation_of_the_reach_policy.csv)에는 목표마다 4초가 끝났을 때의 거리만 있다. 끝의 거리가 같아도
'늦게 도착한 것'과 '일찍 도착했다가 다시 멀어진 것'은 다른 일이라, 스텝마다의 거리로 둘을 가른다.
평가와 같은 목표(정해 둔 시드)를 탐색 잡음 없이 돌린다.

목표마다 재는 것
- 처음 들어온 때: 손끝이 기준 오차(1.5cm) 안에 처음 들어온 때. 목표가 바뀐 뒤로 몇 초인가로 적는다
- 가장 가까웠던 거리와, 4초가 끝났을 때의 거리
- 팔의 어느 몸체든 책상에 닿아 있던 스텝의 수

정책의 폴더마다 찍는 한 줄
- 들어온 목표의 수와, 처음 들어온 때의 가운데값(초)
- 가장 가까웠던 거리의 가운데값과 끝의 거리의 가운데값(cm)
- 다시 멀어진 목표: 끝의 거리가 가장 가까웠던 거리보다 0.5cm 넘게 큰 목표의 수
- 책상에 1초(30스텝) 넘게 닿아 있던 목표의 수

같은 폴더 아래의 정책들(시드들)을 이어서 주면, 그 묶음의 끝에 시드들의 가운데값(가장 작은 값~가장 큰 값)을
한 줄 더 찍는다.

실행: python measure_the_arrival_and_the_stay_of_the_reach_policies.py <policy.pt가 있는 폴더> [<폴더> ...]
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import text_of_the_range
from look_at_the_reach_policy import EPISODES_OF_THE_EVALUATION
from so101_reach_environment import (
    KEY_OF_THE_TARGETS_IN_THE_OPTIONS,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    So101ReachEnvironment,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    ReachPolicy,
    environment_for_the_policy_of,
    load_the_policy,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND

CENTIMETERS_PER_METER = 100.0
DISTANCE_THAT_COUNTS_AS_MOVING_AWAY_IN_METERS = 0.005
WIDTH_OF_THE_NAME = 40


@dataclass
class CourseOfOneTarget:
    """목표 하나에 준 4초 동안 잰 것. 거리는 m다. 한 번도 들어오지 못했으면 first_step_inside는 None이다."""

    first_step_inside: int | None
    smallest_distance: float
    distance_at_the_end: float
    steps_on_the_desk: int

    def moved_away_again(self) -> bool:
        """끝의 거리가 가장 가까웠던 거리보다 0.5cm 넘게 크면, 도착한 뒤에 다시 멀어진 것으로 센다."""
        return self.distance_at_the_end - self.smallest_distance > DISTANCE_THAT_COUNTS_AS_MOVING_AWAY_IN_METERS


@dataclass
class SummaryOfOnePolicy:
    """정책 하나로 돌린 목표들에서 뽑은 숫자. 하나도 들어오지 못했으면 처음 들어온 때는 None이다."""

    number_of_targets: int
    number_that_arrived: int
    median_seconds_of_the_arrival: float | None
    median_smallest_distance_cm: float
    median_distance_at_the_end_cm: float
    number_that_moved_away: int
    number_that_stayed_on_the_desk: int


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="목표에 언제 들어왔고 들어온 뒤에 머물렀는지를 정책마다 잰다.")
    parser.add_argument("folders", type=Path, nargs="+", help="policy.pt가 있는 폴더")
    return parser.parse_args()


def course_from(distances_of_the_steps: list[float], steps_on_the_desk: int) -> CourseOfOneTarget:
    """목표 하나의 스텝마다의 거리(m)에서, 처음 들어온 스텝(1부터 셈)과 가장 가까웠던 거리와 끝의 거리를 뽑는다."""
    first_step_inside = None
    for number_of_the_step, distance in enumerate(distances_of_the_steps, start=1):
        if distance <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS:
            first_step_inside = number_of_the_step
            break
    return CourseOfOneTarget(
        first_step_inside=first_step_inside,
        smallest_distance=min(distances_of_the_steps),
        distance_at_the_end=distances_of_the_steps[-1],
        steps_on_the_desk=steps_on_the_desk,
    )


def courses_of_one_episode(
    policy: ReachPolicy, environment: So101ReachEnvironment, targets: numpy.ndarray
) -> list[CourseOfOneTarget]:
    """한 에피소드를 돌려, 목표 세 개마다 잰 것을 차례로 돌려준다."""
    observation, _ = environment.reset(options={KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
    courses = []
    distances_of_this_target: list[float] = []
    steps_on_the_desk = 0
    episode_is_over = False
    while not episode_is_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        episode_is_over = terminated or truncated
        distances_of_this_target.append(float(information["distance_in_meters"]))
        if environment.arm_touches_the_desk():
            steps_on_the_desk += 1
        if information["time_for_this_target_is_over"]:
            courses.append(course_from(distances_of_this_target, steps_on_the_desk))
            distances_of_this_target = []
            steps_on_the_desk = 0
    return courses


def courses_of_the_evaluation_in(folder: Path) -> list[CourseOfOneTarget]:
    """폴더의 정책으로 평가의 에피소드 100개(목표 300개)를 돌린다."""
    policy, facts_of_the_training = load_the_policy(folder / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(facts_of_the_training)
    all_targets = targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)
    courses = []
    for number_of_the_episode in range(EPISODES_OF_THE_EVALUATION):
        courses.extend(courses_of_one_episode(policy, environment, all_targets[number_of_the_episode]))
    environment.close()
    return courses


def summary_of(courses: list[CourseOfOneTarget]) -> SummaryOfOnePolicy:
    """정책 하나의 목표들에서 잰 것을 숫자 몇 개로 모은다."""
    seconds_of_the_arrivals = []
    number_that_moved_away = 0
    number_that_stayed_on_the_desk = 0
    for course in courses:
        if course.first_step_inside is not None:
            seconds_of_the_arrivals.append(course.first_step_inside / CONTROL_STEPS_PER_SECOND)
        if course.moved_away_again():
            number_that_moved_away += 1
        if course.steps_on_the_desk > CONTROL_STEPS_PER_SECOND:
            number_that_stayed_on_the_desk += 1
    median_seconds_of_the_arrival = None
    if seconds_of_the_arrivals:
        median_seconds_of_the_arrival = statistics.median(seconds_of_the_arrivals)
    smallest_distances = [course.smallest_distance * CENTIMETERS_PER_METER for course in courses]
    distances_at_the_end = [course.distance_at_the_end * CENTIMETERS_PER_METER for course in courses]
    return SummaryOfOnePolicy(
        number_of_targets=len(courses),
        number_that_arrived=len(seconds_of_the_arrivals),
        median_seconds_of_the_arrival=median_seconds_of_the_arrival,
        median_smallest_distance_cm=statistics.median(smallest_distances),
        median_distance_at_the_end_cm=statistics.median(distances_at_the_end),
        number_that_moved_away=number_that_moved_away,
        number_that_stayed_on_the_desk=number_that_stayed_on_the_desk,
    )


def line_of_one_policy(summary: SummaryOfOnePolicy) -> str:
    text_of_the_arrival = "   -"
    if summary.median_seconds_of_the_arrival is not None:
        text_of_the_arrival = f"{summary.median_seconds_of_the_arrival:4.2f}초"
    return (
        f"들어온 목표 {summary.number_that_arrived:3d}/{summary.number_of_targets}"
        f" | 처음 들어온 때 {text_of_the_arrival}"
        f" | 가장 가까웠던 거리 {summary.median_smallest_distance_cm:5.2f} cm"
        f" | 끝의 거리 {summary.median_distance_at_the_end_cm:5.2f} cm"
        f" | 다시 멀어진 목표 {summary.number_that_moved_away:3d}개"
        f" | 책상에 1초 넘게 닿은 목표 {summary.number_that_stayed_on_the_desk:3d}개"
    )


def line_of_the_seeds(summaries: list[SummaryOfOnePolicy]) -> str:
    """같은 폴더 아래의 정책들(시드들)의 가운데값(가장 작은 값~가장 큰 값). 하나도 들어오지 못한 시드는 때에서 뺀다."""
    numbers_that_arrived = []
    seconds_of_the_arrivals = []
    smallest_distances = []
    distances_at_the_end = []
    numbers_that_moved_away = []
    numbers_that_stayed_on_the_desk = []
    for summary in summaries:
        numbers_that_arrived.append(float(summary.number_that_arrived))
        if summary.median_seconds_of_the_arrival is not None:
            seconds_of_the_arrivals.append(summary.median_seconds_of_the_arrival)
        smallest_distances.append(summary.median_smallest_distance_cm)
        distances_at_the_end.append(summary.median_distance_at_the_end_cm)
        numbers_that_moved_away.append(float(summary.number_that_moved_away))
        numbers_that_stayed_on_the_desk.append(float(summary.number_that_stayed_on_the_desk))
    text_of_the_arrival = "-"
    if seconds_of_the_arrivals:
        text_of_the_arrival = f"{text_of_the_range(seconds_of_the_arrivals, 2)}초"
    return (
        f"들어온 목표 {text_of_the_range(numbers_that_arrived, 0)}"
        f" | 처음 들어온 때 {text_of_the_arrival}"
        f" | 가장 가까웠던 거리 {text_of_the_range(smallest_distances, 2)} cm"
        f" | 끝의 거리 {text_of_the_range(distances_at_the_end, 2)} cm"
        f" | 다시 멀어진 목표 {text_of_the_range(numbers_that_moved_away, 0)}개"
        f" | 책상에 1초 넘게 닿은 목표 {text_of_the_range(numbers_that_stayed_on_the_desk, 0)}개"
    )


def print_the_line_of_the_seeds(name_of_the_group: str, summaries: list[SummaryOfOnePolicy]) -> None:
    """시드가 둘 이상인 묶음이면, 그 묶음의 가운데값과 범위를 한 줄 더 찍는다."""
    if len(summaries) > 1:
        name = f"{name_of_the_group}/시드 {len(summaries)}개"
        print(f"{name:<{WIDTH_OF_THE_NAME}} | {line_of_the_seeds(summaries)}", flush=True)


def main() -> None:
    arguments = parsed_arguments()
    name_of_the_group = ""
    summaries_of_the_group: list[SummaryOfOnePolicy] = []
    for folder in arguments.folders:
        if folder.parent.name != name_of_the_group:
            print_the_line_of_the_seeds(name_of_the_group, summaries_of_the_group)
            name_of_the_group = folder.parent.name
            summaries_of_the_group = []
        summary = summary_of(courses_of_the_evaluation_in(folder))
        summaries_of_the_group.append(summary)
        name = f"{folder.parent.name}/{folder.name}"
        print(f"{name:<{WIDTH_OF_THE_NAME}} | {line_of_one_policy(summary)}", flush=True)
    print_the_line_of_the_seeds(name_of_the_group, summaries_of_the_group)


if __name__ == "__main__":
    main()
