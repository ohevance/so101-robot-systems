"""시뮬레이션 회귀 시험을 모두 돌리고 표를 찍는다. 코드를 고친 뒤에 전에 되던 것이 여전히 되는지 본다.

사용: python check_the_regression_of_the_simulation.py [--episodes-of-the-policy 100]

세 묶음을 저장소에 남겨 둔 기준과 견준다.
  다시 돌리기, 새로 조종하기: regression_checks_of_the_table_task.py (기준은 baseline_of_the_simulation 폴더)
  저장된 정책: regression_checks_of_the_reach_policy.py (기준은 results/2026-12-24/reach_ppo의 평가 표)

달라진 것이 하나라도 있으면 종료 코드 1로 끝난다. 고친 것이 결과를 바꾸려는 것이었다면 기준을 새로 남긴다
(baseline_of_the_simulation/README.md).
"""

import argparse
import platform
import sys
import time

import mujoco
import numpy
import torch
from instruction_sets_of_the_processor import (
    NAME_OF_THE_SETTING_OF_MKL,
    name_of_this_processor,
    setting_of_mkl,
    words_about_the_instruction_sets_of_this_processor,
)
from regression_checks_of_the_reach_policy import (
    FOLDER_OF_THE_REPOSITORY,
    FOLDER_OF_THE_STORED_POLICY,
    GROUP_OF_THE_STORED_POLICY,
    TolerancesOfTheReachPolicy,
    checks_of_the_stored_policy,
    number_of_episodes_in_the_stored_table,
)
from regression_checks_of_the_table_task import (
    FOLDER_OF_THE_BASELINE,
    GROUP_OF_THE_NEW_ATTEMPTS,
    GROUP_OF_THE_REPLAYS,
    TolerancesOfTheTableTask,
    attempts_of_the_baseline,
    checks_of_the_table_task,
)
from result_of_a_regression_check import ResultOfARegressionCheck, lines_of_the_table_of, number_of_failures_in
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment

EXIT_CODE_WHEN_SOMETHING_CHANGED = 1
EVERY_EPISODE_OF_THE_STORED_TABLE = 0
GROUPS_IN_THE_ORDER_OF_THE_SUMMARY = (GROUP_OF_THE_REPLAYS, GROUP_OF_THE_NEW_ATTEMPTS, GROUP_OF_THE_STORED_POLICY)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="시뮬레이션 회귀 시험을 모두 돌린다.")
    parser.add_argument(
        "--episodes-of-the-policy",
        type=int,
        default=EVERY_EPISODE_OF_THE_STORED_TABLE,
        help="저장된 정책을 평가할 에피소드의 수. 0이면 저장된 표의 에피소드를 모두 쓴다",
    )
    return parser.parse_args()


def print_the_versions(facts_of_a_baseline_attempt: dict[str, object]) -> None:
    print("[버전] 지금과, 기준을 남길 때")
    print(
        f"  지금: Python {platform.python_version()}, MuJoCo {mujoco.__version__}, "
        f"numpy {numpy.__version__}, torch {torch.__version__}"
    )
    version_of_python = facts_of_a_baseline_attempt["version_of_python"]
    version_of_mujoco = facts_of_a_baseline_attempt["version_of_mujoco"]
    version_of_numpy = facts_of_a_baseline_attempt["version_of_numpy"]
    print(f"  기준의 시도: Python {version_of_python}, MuJoCo {version_of_mujoco}, numpy {version_of_numpy}")
    print(f"  지금의 CPU: {name_of_this_processor()}")
    print(f"  지금의 CPU가 가진 명령어 집합: {words_about_the_instruction_sets_of_this_processor()}")
    print(f"  {NAME_OF_THE_SETTING_OF_MKL}: {setting_of_mkl()}")


def print_the_summary(results: list[ResultOfARegressionCheck]) -> None:
    print("[요약] 묶음마다 견준 것과 달라진 것")
    for group in GROUPS_IN_THE_ORDER_OF_THE_SUMMARY:
        results_of_the_group = []
        for result in results:
            if result.group == group:
                results_of_the_group.append(result)
        number_of_failures = number_of_failures_in(results_of_the_group)
        print(f"  {group}: 견준 것 {len(results_of_the_group)}개, 달라진 것 {number_of_failures}개")


def main() -> None:
    arguments = parsed_arguments()
    started = time.perf_counter()
    attempts = attempts_of_the_baseline()
    print(f"[기준] 남겨 둔 시도 {len(attempts)}개: teleop_eval/{FOLDER_OF_THE_BASELINE.name}")
    print(f"[기준] 저장된 정책과 평가 표: {FOLDER_OF_THE_STORED_POLICY.relative_to(FOLDER_OF_THE_REPOSITORY)}")
    print_the_versions(attempts[0].facts)

    model = build_the_model_of_the_environment()
    environment = So101TableEnvironment(model)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    results = checks_of_the_table_task(attempts, environment, follower, TolerancesOfTheTableTask())
    seconds_of_the_table_task = time.perf_counter() - started

    number_of_episodes = arguments.episodes_of_the_policy
    if number_of_episodes == EVERY_EPISODE_OF_THE_STORED_TABLE:
        number_of_episodes = number_of_episodes_in_the_stored_table()
    results.extend(
        checks_of_the_stored_policy(FOLDER_OF_THE_STORED_POLICY, number_of_episodes, TolerancesOfTheReachPolicy())
    )
    seconds_of_the_policy = time.perf_counter() - started - seconds_of_the_table_task

    print("[견준 것]")
    for line in lines_of_the_table_of(results):
        print(f"  {line}")
    print_the_summary(results)
    print(f"[시간] 과제 환경의 두 묶음 {seconds_of_the_table_task:.1f}초, 저장된 정책 {seconds_of_the_policy:.1f}초")
    number_of_failures = number_of_failures_in(results)
    if number_of_failures > 0:
        print(f"[결과] 달라진 것이 {number_of_failures}개 있습니다. 고친 것 때문인지 확인하십시오.")
        sys.exit(EXIT_CODE_WHEN_SOMETHING_CHANGED)
    print(f"[결과] 견준 것 {len(results)}개가 모두 통과했습니다(기준과 같거나, 허용하는 차이 안).")


if __name__ == "__main__":
    main()
