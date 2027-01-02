"""집어 넣기 정책을 로봇 모델의 팔과 기록에 맞춘 팔에서 실행하고, 설명이 들어간 영상을 만든다.

앞의 절반: 같은 정책을 두 팔에서 실행한다. 로봇 모델의 팔에서는 블록을 넣고, 모터의 값을 실제 팔의 기록에서 찾은
팔에서는 넣지 못하는 것을 보여 준다.
뒤의 절반: 기록에 맞춘 팔에서 두 정책을 실행한다. 학습한 팔이 하나는 로봇 모델의 팔, 하나는 기록에 맞춘 팔이다.
결과의 숫자는 300번 평가의 표에서 읽는다. --after에 정책을 여러 개 주면 기록에 맞춘 팔에서 가장 많이 성공한 것을 쓴다.

실행: MUJOCO_GL=egl python render_pick_policies_on_two_arms_video.py
      --before <정책 폴더> --after <정책 폴더> [...] --motors <평가에 쓰는 모터 값의 json>
      --table <policies_on_three_arms.csv> --output <영상 파일>
"""

import argparse
import csv
from pathlib import Path

from evaluate_pick_policies_on_three_arms import (
    CONDITION_TEXTS,
    RECORDS_ARM,
    ROBOT_FILE_ARM,
    get_training_condition,
)
from explained_video import (
    BLUE,
    GREEN,
    LESS_DARK,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    ExplainedVideo,
    RowOfACard,
    card,
)
from motors_of_the_so101 import load_the_motors
from render_pick_policy_video import PolicyPanel, add_episode_per_position
from so101_pick_policy import MIN_SUCCESS_RATE, NAME_OF_THE_POLICY_FILE, load_the_policy

FIRST_HALF_HEADING = "같은 정책을 두 팔에서: 모터가 달라지면 어떻게 되는가"
SECOND_HALF_HEADING = "실제 기록에 맞춘 팔에서: 다시 학습시키면 되는가"
# 앞의 절반은 오른쪽이 매번 같은 이유로 멈춘다. 블록 위치 3곳이면 충분히 알 수 있다.
FIRST_HALF_POSITION_NUMBERS = (1, 3, 5)
PERCENT = 100.0


def convert_to_percent(table: Path, policy: str, arm: str) -> float:
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["policy"] == policy and row["arm"] == arm:
                return float(row["success_rate"]) * PERCENT
    raise ValueError(f"표에 그 줄이 없습니다: {policy}, {arm}")


def choose_best_policy(directories: list[Path], table: Path) -> Path:
    """기록에 맞춘 팔에서 가장 많이 성공한 정책."""
    best = directories[0]
    for directory in directories[1:]:
        if convert_to_percent(table, directory.name, RECORDS_ARM) > convert_to_percent(table, best.name, RECORDS_ARM):
            best = directory
    return best


def describe_training(directory: Path) -> str:
    """정책을 어느 팔로 학습했는지."""
    _, metadata = load_the_policy(directory / NAME_OF_THE_POLICY_FILE)
    return CONDITION_TEXTS[get_training_condition(metadata)]


def choose_color(percent: float) -> tuple[int, int, int]:
    """합격 기준(85%) 이상이면 초록, 아니면 빨강."""
    if percent >= MIN_SUCCESS_RATE * PERCENT:
        return GREEN
    return RED


def main() -> None:
    parser = argparse.ArgumentParser(description="집어 넣기 정책을 두 팔에서 실행한 영상을 만든다.")
    parser.add_argument("--before", type=Path, required=True, help="로봇 모델의 팔로 학습한 정책의 폴더")
    parser.add_argument("--after", type=Path, nargs="+", required=True, help="기록에 맞춘 팔로 학습한 정책의 폴더들")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    after = choose_best_policy(arguments.after, arguments.table)
    video = ExplainedVideo(arguments.output)
    rows = [
        RowOfACard("무엇", LESS_DARK, "12월 27일에 학습한 정책이 두 팔에서 블록을 옮깁니다. 정책은 같습니다."),
        RowOfACard("왼쪽", BLUE, "로봇 모델의 팔: 모터의 버티는 힘이 아주 강합니다. 이 팔로 학습했습니다."),
        RowOfACard(
            "오른쪽", BLUE, "기록에 맞춘 팔: 모터 값을 실제 팔의 기록에서 찾았습니다. 버티는 힘이 약해 조금 처집니다."
        ),
        RowOfACard("볼 곳", LESS_DARK, "빨간 블록이 초록 상자에 들어가면 정상(초록), 멈추면 문제(빨강)입니다."),
    ]
    video.add(card(FIRST_HALF_HEADING, rows), duration_s=SECONDS_OF_THE_FIRST_CARD)
    panels = [
        PolicyPanel(arguments.before, "로봇 모델의 팔"),
        PolicyPanel(arguments.before, "기록에 맞춘 팔", motors),
    ]
    add_episode_per_position(video, panels, FIRST_HALF_HEADING, FIRST_HALF_POSITION_NUMBERS)

    rows = [
        RowOfACard("무엇", LESS_DARK, "이번에는 양쪽 모두 기록에 맞춘 팔입니다. 정책이 다릅니다."),
        RowOfACard("왼쪽", BLUE, f"이전 정책({describe_training(arguments.before)})"),
        RowOfACard("오른쪽", BLUE, f"처음부터 다시 학습한 정책({describe_training(after)})"),
        RowOfACard("볼 곳", LESS_DARK, "빨간 블록이 초록 상자에 들어가면 정상(초록), 멈추면 문제(빨강)입니다."),
    ]
    video.add(card(SECOND_HALF_HEADING, rows), duration_s=SECONDS_OF_THE_FIRST_CARD)
    panels = [
        PolicyPanel(arguments.before, describe_training(arguments.before), motors),
        PolicyPanel(after, describe_training(after), motors),
    ]
    add_episode_per_position(video, panels, SECOND_HALF_HEADING)

    before = arguments.before.name
    robot_file_result = convert_to_percent(arguments.table, before, ROBOT_FILE_ARM)
    records_result = convert_to_percent(arguments.table, before, RECORDS_ARM)
    retrained_result = convert_to_percent(arguments.table, after.name, RECORDS_ARM)
    rows = [
        RowOfACard(
            "이전 정책",
            choose_color(robot_file_result),
            f"로봇 모델의 팔에서 300번 가운데 {robot_file_result:.1f}% 성공.",
        ),
        RowOfACard(
            "팔을 바꾸면", choose_color(records_result), f"기록에 맞춘 팔에서 300번 가운데 {records_result:.1f}% 성공."
        ),
        RowOfACard(
            "다시 학습하면",
            choose_color(retrained_result),
            f"기록에 맞춘 팔에서 300번 가운데 {retrained_result:.1f}% 성공. 기준은 85% 이상.",
        ),
        RowOfACard("남은 일", BLUE, "기록에 맞춘 팔도 시뮬레이션입니다. 실제 팔에서 확인하는 일이 남았습니다."),
    ]
    video.add(card("결과: 실제 팔의 모터에 맞춰 다시 학습시키기", rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
