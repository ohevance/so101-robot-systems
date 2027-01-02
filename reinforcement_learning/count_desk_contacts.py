"""평가의 목표 300개를 다시 실행하면서, 팔이 책상에 닿은 목표와 끝까지 흔들린 목표를 센다.

빗나간 목표 하나가 '집게가 책상에 눌려 걸린 것'으로 보였을 때, 팔이 책상에 얼마나 자주 닿는지 확인하려고 만들었다.
평가와 같은 목표(고정한 시드)를 탐색 잡음 없이 실행하고, 목표마다 아래를 기록한다.

- 그 목표를 따라가는 4초(제어 120스텝) 가운데 팔의 어느 부분이든 책상(desk)에 닿아 있던 스텝의 수
- 4초가 끝났을 때 목표까지 남은 거리와, 마지막 1초 동안 가장 빠른 관절의 속도

책상에 1초(30스텝) 넘게 닿아 있던 목표는 한 줄씩 출력한다.

실행: python count_desk_contacts.py --directory <policy.pt가 있는 폴더>
"""

import argparse
from pathlib import Path

import numpy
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
MOVING_SPEED_THRESHOLD_RADPS = 1.0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="평가의 목표마다 책상에 닿은 스텝과 마지막 1초의 속도를 센다.")
    parser.add_argument("--directory", type=Path, required=True, help="policy.pt가 있는 폴더")
    return parser.parse_args()


def run_episode(
    policy: ReachPolicy, environment: So101ReachEnvironment, targets: numpy.ndarray, episode_index: int
) -> list[dict[str, float]]:
    """한 에피소드를 실행해 목표마다 한 줄(책상에 닿은 스텝의 수, 마지막 거리, 마지막 1초의 최대 관절 속도)을
    만든다."""
    observation, _ = environment.reset(options={TARGETS_OPTION_KEY: targets})
    rows = []
    desk_contact_steps = 0
    target_joint_speeds = []
    is_episode_over = False
    while not is_episode_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        is_episode_over = terminated or truncated
        if environment.is_arm_touching_desk():
            desk_contact_steps += 1
        target_joint_speeds.append(information["max_joint_speed_radps"])
        if information["time_for_this_target_is_over"]:
            target_index = information["target_index"]
            rows.append(
                {
                    "episode_index": episode_index,
                    "target_index": target_index,
                    "target_height_m": float(targets[target_index][2]),
                    "desk_contact_steps": desk_contact_steps,
                    "final_distance_m": information["distance_m"],
                    "last_second_max_joint_speed_radps": max(target_joint_speeds[-CONTROL_STEPS_PER_SECOND:]),
                }
            )
            desk_contact_steps = 0
            target_joint_speeds = []
    return rows


def main() -> None:
    arguments = parse_arguments()
    policy, training_facts = load_the_policy(arguments.directory / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(training_facts)
    all_targets = targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)
    rows = []
    for episode_index in range(EVALUATION_EPISODE_COUNT):
        rows.extend(run_episode(policy, environment, all_targets[episode_index], episode_index))
    environment.close()

    print(f"[정책] 학습 기록: {training_facts}")
    print(f"[목표 {len(rows)}개]")
    contact_count = 0
    long_contact_count = 0
    failed_target_count = 0
    moving_target_count = 0
    for row in rows:
        if row["desk_contact_steps"] > 0:
            contact_count += 1
        if row["final_distance_m"] > SUCCESS_THRESHOLD_M:
            failed_target_count += 1
        if row["last_second_max_joint_speed_radps"] > MOVING_SPEED_THRESHOLD_RADPS:
            moving_target_count += 1
        if row["desk_contact_steps"] > CONTROL_STEPS_PER_SECOND:
            long_contact_count += 1
            print(
                f"  책상에 1초 넘게 닿음: 에피소드 {row['episode_index']}"
                f", 목표 {row['target_index'] + 1}"
                f" | 목표의 높이 {row['target_height_m'] * CENTIMETERS_PER_METER:4.1f} cm"
                f" | 닿은 스텝 {row['desk_contact_steps']:3d}"
                f" | 마지막 거리 {row['final_distance_m'] * CENTIMETERS_PER_METER:6.2f} cm"
            )
    print(f"  팔이 책상에 한 스텝이라도 닿은 목표: {contact_count}개")
    print(f"  책상에 1초(30스텝) 넘게 닿아 있던 목표: {long_contact_count}개")
    print(f"  4초가 끝났을 때 합격 기준(1.5cm)을 넘은 목표: {failed_target_count}개")
    print(f"  마지막 1초 동안 관절이 1 rad/s보다 빠르게 움직인 목표: {moving_target_count}개")


if __name__ == "__main__":
    main()
