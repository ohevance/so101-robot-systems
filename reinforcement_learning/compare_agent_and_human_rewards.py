"""에이전트가 고른 보상으로 학습한 정책과 사람이 설계한 보상으로 학습한 정책을, 같은 평가 에피소드로 비교한다.

두 쪽 모두 같은 책상, 같은 모터 값, 같은 신경망, 같은 PPO 설정, 같은 환경 스텝 수로 학습한 정책이어야 한다.
정책마다 두 구역에서 에피소드 300개씩 평가한다(evaluate_policies_on_real_table.py와 같은 평가 에피소드다).

    python compare_agent_and_human_rewards.py --scene <장면 json> --motors <모터 json> \
        --agent <폴더>/seed_*/policy.pt --human <폴더>/seed_*/correction.pt --output <표 csv>
"""

import argparse
import csv
from pathlib import Path

import numpy
from motors_of_the_so101 import load_the_motors
from normalized_policy import load_policy
from real_table_environment import (
    EPISODES_PER_POSITION,
    EVALUATION_AREAS,
    TableEvaluation,
    build_real_table,
    compute_success_rate,
    compute_success_rate_per_position,
    load_scene,
    make_evaluation_episodes,
    meets_criteria,
)
from residual_action import ImitationWithResidual

AGENT_REWARD_LABEL = "agent"
HUMAN_REWARD_LABEL = "person"
PERCENT = 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 고른 보상과 사람이 설계한 보상을 비교한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--agent", type=Path, nargs="+", required=True)
    parser.add_argument("--human", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes-per-position", type=int, default=EPISODES_PER_POSITION)
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    rows = []
    for area in EVALUATION_AREAS:
        episodes = make_evaluation_episodes(real_table, area, arguments.episodes_per_position)
        evaluation = TableEvaluation(real_table, episodes, motors)
        for reward_label, policy_paths in (
            (AGENT_REWARD_LABEL, arguments.agent),
            (HUMAN_REWARD_LABEL, arguments.human),
        ):
            for policy_number, policy_path in enumerate(sorted(policy_paths), start=1):
                policy, _ = load_policy(policy_path)
                results = evaluation.run(ImitationWithResidual(None, policy, len(episodes)))
                success_rate = compute_success_rate(results)
                durations_s = [result.duration_s for result in results if result.is_success]
                median_duration_s = ""
                if durations_s:
                    median_duration_s = round(float(numpy.median(durations_s)), 2)
                min_position_rate = min(compute_success_rate_per_position(results).values())
                rows.append(
                    [
                        area,
                        reward_label,
                        policy_number,
                        len(results),
                        success_rate,
                        min_position_rate,
                        median_duration_s,
                        meets_criteria(results),
                    ]
                )
                print(f"  {area} | {reward_label} {policy_number}: 성공률 {success_rate * PERCENT:.1f}%", flush=True)
    column_names = ["area", "reward", "policy", "episodes", "success_rate", "min_success_rate_per_position"]
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([*column_names, "median_success_duration_s", "meets_criteria"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
