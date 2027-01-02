"""울퉁불퉁한 바닥에서의 보행을 영상으로 만든다.

울퉁불퉁한 바닥에서 추가 학습하기 전의 정책과 추가 학습한 후의 정책이 걷는 모습을 나란히 보인다.
추가 학습하기 전의 정책은 지연을 넣어 추가 학습한 정책이다. 평평한 바닥에서만 학습했다.

영상의 순서
  1. 무엇을 하는 영상인지, 정상이면 어떻게 보이고 문제가 있으면 어떻게 보이는지.
  2. 로봇마다: 왼쪽은 평평한 바닥에서만 학습한 정책, 오른쪽은 울퉁불퉁한 바닥에서 추가 학습한 정책.
     바닥은 밝을수록 높다.
     왼쪽 정책이 넘어진 에피소드를 고르고, 같은 조건을 오른쪽 정책에 준다.
  3. 결과 표(walk_on_bumps.csv)에서 읽은 숫자.

실행: python render_walking_video_on_uneven_terrain.py --table <walk_on_bumps.csv> --policies <폴더> --seed 1
      --height-cm 6 --output <영상.mp4>
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy
from evaluate_walking_in_mujoco import CENTIMETERS_PER_METER, TERRAIN_HEIGHTS_CM
from explained_video import (
    BLUE,
    FRAMES_PER_SECOND,
    GREEN,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    ExplainedVideo,
    RowOfACard,
    card,
)
from render_sim_to_sim_walking_video import ROBOT_DISPLAY_NAMES
from render_walking_video_with_action_delay import BeforeAfterScene, add_before_after_scene, format_fall_counts
from train_walking_on_uneven_terrain import METHOD_UNEVEN_TERRAIN
from train_walking_with_action_delay import METHOD_DELAY_WITH_ACTION_HISTORY, make_training_settings
from walking_actor_critic import POLICY_FILE_NAME
from walking_robots import WALKING_ROBOTS, WalkingRobot

# 이 바닥에서는 추가 학습 전의 정책도 열 번 가운데 아홉 번은 넘어지지 않는다.
# 그래서 넘어지는 에피소드를 찾으려고 실행해 보는 횟수를, 지연 영상(40번)보다 크게 잡는다.
MAX_SEARCH_SEEDS_ON_TERRAIN = 400


def make_cards(
    rows: list[dict[str, str]], robots: list[WalkingRobot], height_cm: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    first_card = card(
        "울퉁불퉁한 바닥에서도 걷도록 추가 학습하기",
        [
            RowOfACard(
                "무엇",
                BLUE,
                f"높이 차이가 최대 {height_cm}cm인 바닥입니다. 정책은 바닥의 모양을 입력으로 받지 않습니다.",
            ),
            RowOfACard(
                "정상이면", GREEN, "넘어지지 않고, 파란 화살표(실제 속도)가 초록 화살표(명령한 속도)를 따라갑니다."
            ),
            RowOfACard("문제이면", RED, "발이 높은 곳에 걸리거나 낮은 곳을 헛디뎌 넘어집니다."),
            RowOfACard("볼 곳", BLUE, "왼쪽은 추가 학습 전, 오른쪽은 추가 학습 후입니다. 바닥은 밝을수록 높습니다."),
        ],
    )
    condition = f"bumps_{height_cm}cm"
    result_rows = []
    for robot in robots:
        baseline_text = format_fall_counts(rows, robot.name, METHOD_DELAY_WITH_ACTION_HISTORY, condition)
        finetuned_text = format_fall_counts(rows, robot.name, METHOD_UNEVEN_TERRAIN, condition)
        result_rows.append(
            RowOfACard(
                ROBOT_DISPLAY_NAMES[robot.name],
                BLUE,
                f"넘어진 횟수: 추가 학습 전 {baseline_text}, 추가 학습 후 {finetuned_text}",
            )
        )
    conclusion = (
        "평평한 바닥에서 시작해 조금씩 더 울퉁불퉁한 바닥에서 추가 학습했습니다. "
        "정책은 바닥의 모양을 입력으로 받지 않지만, 관절의 각도와 몸통의 기울기로 알아냅니다."
    )
    return first_card, card("결과와 뜻", [*result_rows, RowOfACard("뜻", BLUE, conclusion)])


def find_policy_path(directory: Path, robot: WalkingRobot, method: str, seed: int) -> Path:
    return directory / f"{robot.name}_{method}_seed_{seed}" / POLICY_FILE_NAME


def main() -> None:
    parser = argparse.ArgumentParser(
        description="울퉁불퉁한 바닥에서 추가 학습 전과 후의 보행을 비교하는 영상을 만든다."
    )
    parser.add_argument("--table", type=Path, required=True, help="compare_walking_on_uneven_terrain.py가 만든 표")
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--robots", nargs="+", default=list(WALKING_ROBOTS), choices=list(WALKING_ROBOTS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--height-cm", type=int, default=8, choices=list(TERRAIN_HEIGHTS_CM))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.table.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    robots = [WALKING_ROBOTS[name] for name in arguments.robots]
    first_card, last_card = make_cards(rows, robots, arguments.height_cm)
    video = ExplainedVideo(arguments.output)
    video.add(first_card, SECONDS_OF_THE_FIRST_CARD)
    terrain_height_m = arguments.height_cm / CENTIMETERS_PER_METER
    for robot in robots:
        scene = BeforeAfterScene(
            robot,
            replace(make_training_settings(robot), push_velocity_mps=0.0, terrain_height_m=terrain_height_m),
            baseline_policy_path=find_policy_path(
                arguments.policies, robot, METHOD_DELAY_WITH_ACTION_HISTORY, arguments.seed
            ),
            finetuned_policy_path=find_policy_path(arguments.policies, robot, METHOD_UNEVEN_TERRAIN, arguments.seed),
            title=f"{ROBOT_DISPLAY_NAMES[robot.name]}: 높이 차이가 최대 {arguments.height_cm}cm인 바닥",
            baseline_caption="평평한 바닥에서만 학습한 정책",
            finetuned_caption="울퉁불퉁한 바닥에서 추가 학습한 후",
            max_search_seeds=MAX_SEARCH_SEEDS_ON_TERRAIN,
        )
        add_before_after_scene(video, scene)
    video.add(last_card, SECONDS_OF_THE_LAST_CARD)
    video.close()
    print(f"[영상] 저장: {arguments.output} ({video.frame_count / FRAMES_PER_SECOND:.1f}초)")


if __name__ == "__main__":
    main()
