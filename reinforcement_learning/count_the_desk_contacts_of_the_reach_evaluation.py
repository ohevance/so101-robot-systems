"""평가의 목표 300개를 다시 돌리며, 팔이 책상에 닿은 목표와 끝까지 흔들린 목표를 센다.

빗나간 목표 하나가 '집게가 책상에 눌려 걸린 것'으로 보였을 때, 책상에 닿는 일이 얼마나 잦은지 보려고 쓴다.
평가와 같은 목표(정해 둔 시드)를 탐색 잡음 없이 돌리고, 목표마다 아래를 적는다.

- 그 목표의 4초(제어 120스텝) 가운데 팔의 어느 몸체든 책상(desk)에 닿아 있던 스텝의 수
- 4초가 끝났을 때의 거리와, 마지막 1초 동안 가장 빨리 돈 관절의 속도

책상에 1초(30스텝) 넘게 닿아 있던 목표는 한 줄씩 찍는다.

실행: python count_the_desk_contacts_of_the_reach_evaluation.py --folder <policy.pt가 있는 폴더>
"""

import argparse
from pathlib import Path

import numpy
from look_at_the_reach_policy import EPISODES_OF_THE_EVALUATION
from so101_reach_environment import (
    KEY_OF_THE_TARGETS_IN_THE_OPTIONS,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import NAME_OF_THE_POLICY_FILE, ReachPolicy, load_the_policy, targets_of_the_evaluation
from so101_table_environment import CONTROL_STEPS_PER_SECOND

CENTIMETERS_PER_METER = 100.0
INDEX_OF_THE_WORLD_BODY = 0
SPEED_THAT_COUNTS_AS_STILL_MOVING = 1.0


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="평가의 목표마다 책상에 닿은 스텝과 마지막 1초의 속도를 센다.")
    parser.add_argument("--folder", type=Path, required=True, help="policy.pt가 있는 폴더")
    return parser.parse_args()


def arm_touches_the_desk(environment: So101ReachEnvironment) -> bool:
    """팔의 어느 몸체든 world에 붙은 것(책상)에 닿아 있으면(파고든 깊이가 0 이상이면) 참."""
    for index in range(environment.data.ncon):
        contact = environment.data.contact[index]
        if contact.dist > 0.0:
            continue
        first_is_the_desk = int(environment.model.geom_bodyid[contact.geom1]) == INDEX_OF_THE_WORLD_BODY
        second_is_the_desk = int(environment.model.geom_bodyid[contact.geom2]) == INDEX_OF_THE_WORLD_BODY
        if first_is_the_desk != second_is_the_desk:
            return True
    return False


def rows_of_one_episode(
    policy: ReachPolicy, environment: So101ReachEnvironment, targets: numpy.ndarray, number_of_the_episode: int
) -> list[dict[str, float]]:
    """한 에피소드를 돌려 목표마다 한 줄(책상에 닿은 스텝의 수, 끝의 거리, 마지막 1초의 가장 빠른 속도)을 만든다."""
    observation, _ = environment.reset(options={KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
    rows = []
    steps_on_the_desk = 0
    speeds_of_this_target = []
    episode_is_over = False
    while not episode_is_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        episode_is_over = terminated or truncated
        if arm_touches_the_desk(environment):
            steps_on_the_desk += 1
        speeds_of_this_target.append(information["largest_speed_of_a_joint"])
        if information["time_for_this_target_is_over"]:
            number_of_the_target = information["number_of_the_target"]
            rows.append(
                {
                    "number_of_the_episode": number_of_the_episode,
                    "number_of_the_target": number_of_the_target,
                    "height_of_the_target": float(targets[number_of_the_target][2]),
                    "steps_on_the_desk": steps_on_the_desk,
                    "distance_at_the_end": information["distance_in_meters"],
                    "largest_speed_in_the_last_second": max(speeds_of_this_target[-CONTROL_STEPS_PER_SECOND:]),
                }
            )
            steps_on_the_desk = 0
            speeds_of_this_target = []
    return rows


def main() -> None:
    arguments = parsed_arguments()
    policy, facts_of_the_training = load_the_policy(arguments.folder / NAME_OF_THE_POLICY_FILE)
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    all_targets = targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)
    rows = []
    for number_of_the_episode in range(EPISODES_OF_THE_EVALUATION):
        rows.extend(rows_of_one_episode(policy, environment, all_targets[number_of_the_episode], number_of_the_episode))
    environment.close()

    print(f"[정책] 학습의 기록: {facts_of_the_training}")
    print(f"[목표 {len(rows)}개]")
    touched_at_all = 0
    touched_for_more_than_a_second = 0
    outside_the_criterion = 0
    still_moving = 0
    for row in rows:
        if row["steps_on_the_desk"] > 0:
            touched_at_all += 1
        if row["distance_at_the_end"] > LARGEST_ERROR_OF_A_SUCCESS_IN_METERS:
            outside_the_criterion += 1
        if row["largest_speed_in_the_last_second"] > SPEED_THAT_COUNTS_AS_STILL_MOVING:
            still_moving += 1
        if row["steps_on_the_desk"] > CONTROL_STEPS_PER_SECOND:
            touched_for_more_than_a_second += 1
            print(
                f"  책상에 1초 넘게 닿음: 에피소드 {row['number_of_the_episode']}"
                f", 목표 {row['number_of_the_target'] + 1}"
                f" | 목표의 높이 {row['height_of_the_target'] * CENTIMETERS_PER_METER:4.1f} cm"
                f" | 닿은 스텝 {row['steps_on_the_desk']:3d}"
                f" | 끝의 거리 {row['distance_at_the_end'] * CENTIMETERS_PER_METER:6.2f} cm"
            )
    print(f"  팔이 책상에 한 스텝이라도 닿은 목표: {touched_at_all}개")
    print(f"  책상에 1초(30스텝) 넘게 닿아 있던 목표: {touched_for_more_than_a_second}개")
    print(f"  4초가 끝났을 때 기준 오차 밖인 목표: {outside_the_criterion}개")
    print(f"  마지막 1초 동안 관절이 1 rad/s보다 빨리 돈 목표: {still_moving}개")


if __name__ == "__main__":
    main()
