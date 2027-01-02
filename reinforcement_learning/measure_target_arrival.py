"""평가의 목표 300개를 다시 실행하면서, 손끝이 목표에 언제 도착했고 도착한 뒤에 그 위치에 머물렀는지 측정한다.

평가 표(evaluation_of_the_reach_policy.csv)에는 목표마다 4초가 끝났을 때의 거리만 있다. 마지막 거리가 같아도
'늦게 도착한 것'과 '일찍 도착했다가 다시 멀어진 것'은 다르므로, 스텝마다의 거리로 둘을 구분한다.
평가와 같은 목표(고정한 시드)를 탐색 잡음 없이 실행한다.

목표마다 측정하는 것
- 처음 도착한 시간: 손끝이 합격 기준(1.5cm) 안에 처음 들어온 시간. 목표가 바뀐 뒤로 몇 초인지로 적는다
- 가장 가까웠던 거리와, 4초가 끝났을 때의 거리
- 팔의 어느 부분이든 책상에 닿아 있던 스텝의 수

정책의 폴더마다 출력하는 한 줄
- 도착한 목표의 수와, 처음 도착한 시간의 중앙값(초)
- 가장 가까웠던 거리의 중앙값과 마지막 거리의 중앙값(cm)
- 다시 멀어진 목표: 마지막 거리가 가장 가까웠던 거리보다 0.5cm 넘게 큰 목표의 수
- 책상에 1초(30스텝) 넘게 닿아 있던 목표의 수

같은 폴더 아래의 정책들(시드들)을 이어서 주면, 그 묶음의 끝에 시드들의 중앙값(최솟값~최댓값)을
한 줄 더 출력한다.

실행: python measure_target_arrival.py <policy.pt가 있는 폴더> [<폴더> ...]
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy
from compare_ppo_and_sac import format_median_and_range
from evaluate_reach_policy import EVALUATION_EPISODE_COUNT
from so101_reach_environment import (
    SUCCESS_THRESHOLD_M,
    TARGETS_OPTION_KEY,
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
MOVED_AWAY_THRESHOLD_M = 0.005
NAME_WIDTH = 40


@dataclass
class TargetTrajectory:
    """목표 하나를 따라가는 4초 동안 측정한 값. 거리의 단위는 m다. 한 번도 도착하지 못했으면 first_arrival_step은
    None이다."""

    first_arrival_step: int | None
    min_distance_m: float
    final_distance_m: float
    desk_contact_steps: int

    def has_moved_away(self) -> bool:
        """마지막 거리가 가장 가까웠던 거리보다 0.5cm 넘게 크면, 도착한 뒤에 다시 멀어진 것으로 본다."""
        return self.final_distance_m - self.min_distance_m > MOVED_AWAY_THRESHOLD_M


@dataclass
class PolicySummary:
    """정책 하나의 목표들을 요약한 숫자. 한 번도 도착하지 못했으면 처음 도착한 시간은 None이다."""

    target_count: int
    arrival_count: int
    median_arrival_time_s: float | None
    median_min_distance_cm: float
    median_final_distance_cm: float
    moved_away_count: int
    desk_contact_count: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="목표에 언제 도착했고 도착한 뒤에 머물렀는지를 정책마다 측정한다.")
    parser.add_argument("folders", type=Path, nargs="+", help="policy.pt가 있는 폴더")
    return parser.parse_args()


def summarize_trajectory(step_distances_m: list[float], desk_contact_steps: int) -> TargetTrajectory:
    """목표 하나의 스텝마다의 거리(m)에서, 처음 도착한 스텝(1부터 셈), 가장 가까웠던 거리, 마지막 거리를 계산한다."""
    first_arrival_step = None
    for step_number, distance in enumerate(step_distances_m, start=1):
        if distance <= SUCCESS_THRESHOLD_M:
            first_arrival_step = step_number
            break
    return TargetTrajectory(
        first_arrival_step=first_arrival_step,
        min_distance_m=min(step_distances_m),
        final_distance_m=step_distances_m[-1],
        desk_contact_steps=desk_contact_steps,
    )


def run_episode(
    policy: ReachPolicy, environment: So101ReachEnvironment, targets: numpy.ndarray
) -> list[TargetTrajectory]:
    """한 에피소드를 실행해, 목표 세 개마다 측정한 것을 순서대로 돌려준다."""
    observation, _ = environment.reset(options={TARGETS_OPTION_KEY: targets})
    trajectories = []
    target_distances_m: list[float] = []
    desk_contact_steps = 0
    is_episode_over = False
    while not is_episode_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        is_episode_over = terminated or truncated
        target_distances_m.append(float(information["distance_m"]))
        if environment.is_arm_touching_desk():
            desk_contact_steps += 1
        if information["time_for_this_target_is_over"]:
            trajectories.append(summarize_trajectory(target_distances_m, desk_contact_steps))
            target_distances_m = []
            desk_contact_steps = 0
    return trajectories


def run_evaluation(directory: Path) -> list[TargetTrajectory]:
    """폴더의 정책으로 평가의 에피소드 100개(목표 300개)를 실행한다."""
    policy, training_facts = load_the_policy(directory / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(training_facts)
    all_targets = targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)
    trajectories = []
    for episode_index in range(EVALUATION_EPISODE_COUNT):
        trajectories.extend(run_episode(policy, environment, all_targets[episode_index]))
    environment.close()
    return trajectories


def summarize_policy(trajectories: list[TargetTrajectory]) -> PolicySummary:
    """정책 하나의 목표들에서 측정한 값을 숫자 몇 개로 요약한다."""
    arrival_times_s = []
    moved_away_count = 0
    desk_contact_count = 0
    for trajectory in trajectories:
        if trajectory.first_arrival_step is not None:
            arrival_times_s.append(trajectory.first_arrival_step / CONTROL_STEPS_PER_SECOND)
        if trajectory.has_moved_away():
            moved_away_count += 1
        if trajectory.desk_contact_steps > CONTROL_STEPS_PER_SECOND:
            desk_contact_count += 1
    median_arrival_time_s = None
    if arrival_times_s:
        median_arrival_time_s = statistics.median(arrival_times_s)
    min_distances_cm = [trajectory.min_distance_m * CENTIMETERS_PER_METER for trajectory in trajectories]
    final_distances_cm = [trajectory.final_distance_m * CENTIMETERS_PER_METER for trajectory in trajectories]
    return PolicySummary(
        target_count=len(trajectories),
        arrival_count=len(arrival_times_s),
        median_arrival_time_s=median_arrival_time_s,
        median_min_distance_cm=statistics.median(min_distances_cm),
        median_final_distance_cm=statistics.median(final_distances_cm),
        moved_away_count=moved_away_count,
        desk_contact_count=desk_contact_count,
    )


def format_policy_summary(summary: PolicySummary) -> str:
    arrival_text = "   -"
    if summary.median_arrival_time_s is not None:
        arrival_text = f"{summary.median_arrival_time_s:4.2f}초"
    return (
        f"도착한 목표 {summary.arrival_count:3d}/{summary.target_count}"
        f" | 처음 도착한 시간 {arrival_text}"
        f" | 가장 가까웠던 거리 {summary.median_min_distance_cm:5.2f} cm"
        f" | 마지막 거리 {summary.median_final_distance_cm:5.2f} cm"
        f" | 다시 멀어진 목표 {summary.moved_away_count:3d}개"
        f" | 책상에 1초 넘게 닿은 목표 {summary.desk_contact_count:3d}개"
    )


def format_seed_summaries(summaries: list[PolicySummary]) -> str:
    """같은 폴더 아래의 정책들(시드들)의 중앙값(최솟값~최댓값). 한 번도 도착하지 못한 시드는 도착한 시간 계산에서
    뺀다."""
    arrival_counts = []
    arrival_times_s = []
    min_distances_cm = []
    final_distances_cm = []
    moved_away_counts = []
    desk_contact_counts = []
    for summary in summaries:
        arrival_counts.append(float(summary.arrival_count))
        if summary.median_arrival_time_s is not None:
            arrival_times_s.append(summary.median_arrival_time_s)
        min_distances_cm.append(summary.median_min_distance_cm)
        final_distances_cm.append(summary.median_final_distance_cm)
        moved_away_counts.append(float(summary.moved_away_count))
        desk_contact_counts.append(float(summary.desk_contact_count))
    arrival_text = "-"
    if arrival_times_s:
        arrival_text = f"{format_median_and_range(arrival_times_s, 2)}초"
    return (
        f"도착한 목표 {format_median_and_range(arrival_counts, 0)}"
        f" | 처음 도착한 시간 {arrival_text}"
        f" | 가장 가까웠던 거리 {format_median_and_range(min_distances_cm, 2)} cm"
        f" | 마지막 거리 {format_median_and_range(final_distances_cm, 2)} cm"
        f" | 다시 멀어진 목표 {format_median_and_range(moved_away_counts, 0)}개"
        f" | 책상에 1초 넘게 닿은 목표 {format_median_and_range(desk_contact_counts, 0)}개"
    )


def print_seed_summaries(group_name: str, summaries: list[PolicySummary]) -> None:
    """시드가 2개 이상인 묶음이면, 그 묶음의 중앙값과 범위를 한 줄 더 출력한다."""
    if len(summaries) > 1:
        name = f"{group_name}/시드 {len(summaries)}개"
        print(f"{name:<{NAME_WIDTH}} | {format_seed_summaries(summaries)}", flush=True)


def main() -> None:
    arguments = parse_arguments()
    group_name = ""
    group_summaries: list[PolicySummary] = []
    for directory in arguments.folders:
        if directory.parent.name != group_name:
            print_seed_summaries(group_name, group_summaries)
            group_name = directory.parent.name
            group_summaries = []
        summary = summarize_policy(run_evaluation(directory))
        group_summaries.append(summary)
        name = f"{directory.parent.name}/{directory.name}"
        print(f"{name:<{NAME_WIDTH}} | {format_policy_summary(summary)}", flush=True)
    print_seed_summaries(group_name, group_summaries)


if __name__ == "__main__":
    main()
