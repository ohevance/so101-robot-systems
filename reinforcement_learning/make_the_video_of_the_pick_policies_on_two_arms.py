"""집어 넣기 정책을 로봇 파일의 팔과 기록의 팔에서 돌린, 설명이 들어간 영상을 만든다.

앞의 반: 같은 정책을 두 팔에서 돌린다. 로봇 파일의 팔에서는 넣고, 실제 팔의 기록에서 모터의 값을 찾은 팔에서는
넣지 못하는 것을 보인다.
뒤의 반: 기록의 팔에서 두 정책을 돌린다. 하나는 로봇 파일의 팔로 배운 것, 하나는 기록의 팔로 배운 것이다.
결과의 숫자는 300번 평가의 표에서 읽는다. --after에 정책을 여럿 주면 기록의 팔에서 가장 많이 성공한 것을 쓴다.

실행: MUJOCO_GL=egl python make_the_video_of_the_pick_policies_on_two_arms.py
      --before <정책 폴더> --after <정책 폴더> [...] --motors <시험에 쓰는 모터 값의 json>
      --table <policies_on_three_arms.csv> --output <영상 파일>
"""

import argparse
import csv
from pathlib import Path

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
from make_the_video_of_the_pick_policies import PanelOfAPolicy, add_one_trial_on_each_place
from motors_of_the_so101 import load_the_motors
from so101_pick_policy import LEAST_SHARE_OF_SUCCESSES, NAME_OF_THE_POLICY_FILE, load_the_policy
from try_the_pick_policies_on_three_arms import (
    ARM_OF_THE_RECORDS,
    ARM_OF_THE_ROBOT_FILE,
    WORDS_OF_THE_CONDITIONS,
    condition_of,
)

HEADING_OF_THE_FIRST_HALF = "같은 정책을 두 팔에서: 모터가 달라지면 어떻게 되는가"
HEADING_OF_THE_SECOND_HALF = "실제 기록에 맞춘 팔에서: 다시 가르치면 되는가"
# 앞의 반은 오른쪽이 매번 같은 까닭으로 멈춘다. 세 자리면 알 수 있다.
PLACES_OF_THE_FIRST_HALF = (1, 3, 5)
PERCENT = 100.0


def percent_of(table: Path, policy: str, arm: str) -> float:
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["policy"] == policy and row["arm"] == arm:
                return float(row["share_of_successes"]) * PERCENT
    raise ValueError(f"표에 그 줄이 없습니다: {policy}, {arm}")


def best_on_the_records(folders: list[Path], table: Path) -> Path:
    """기록의 팔에서 가장 많이 성공한 정책."""
    best = folders[0]
    for folder in folders[1:]:
        if percent_of(table, folder.name, ARM_OF_THE_RECORDS) > percent_of(table, best.name, ARM_OF_THE_RECORDS):
            best = folder
    return best


def words_of_the_training(folder: Path) -> str:
    """정책이 어느 팔로 배웠는가."""
    _, facts = load_the_policy(folder / NAME_OF_THE_POLICY_FILE)
    return WORDS_OF_THE_CONDITIONS[condition_of(facts)]


def color_of(percent: float) -> tuple[int, int, int]:
    """기준(85%)에 닿으면 초록, 아니면 빨강."""
    if percent >= LEAST_SHARE_OF_SUCCESSES * PERCENT:
        return GREEN
    return RED


def main() -> None:
    parser = argparse.ArgumentParser(description="집어 넣기 정책을 두 팔에서 돌린 영상을 만든다.")
    parser.add_argument("--before", type=Path, required=True, help="로봇 파일의 팔로 배운 정책의 폴더")
    parser.add_argument("--after", type=Path, nargs="+", required=True, help="기록의 팔로 배운 정책의 폴더들")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    motors = load_the_motors(arguments.motors)
    after = best_on_the_records(arguments.after, arguments.table)
    video = ExplainedVideo(arguments.output)
    rows = [
        RowOfACard("무엇", LESS_DARK, "12월 27일에 학습한 정책이 두 팔에서 블록을 옮깁니다. 정책은 같습니다."),
        RowOfACard("왼쪽", BLUE, "로봇 파일의 팔: 버티는 힘이 아주 센 모터입니다. 이 팔로 배웠습니다."),
        RowOfACard(
            "오른쪽", BLUE, "기록의 팔: 실제 팔의 기록에 맞춘 모터입니다. 버티는 힘이 약해 조금 처지고 늦습니다."
        ),
        RowOfACard("볼 곳", LESS_DARK, "빨간 블록이 초록 상자에 들어가면 정상(초록), 멈추면 문제(빨강)입니다."),
    ]
    video.add(card(HEADING_OF_THE_FIRST_HALF, rows), seconds=SECONDS_OF_THE_FIRST_CARD)
    panels = [
        PanelOfAPolicy(arguments.before, "로봇 파일의 팔"),
        PanelOfAPolicy(arguments.before, "기록의 팔", motors),
    ]
    add_one_trial_on_each_place(video, panels, HEADING_OF_THE_FIRST_HALF, PLACES_OF_THE_FIRST_HALF)

    rows = [
        RowOfACard("무엇", LESS_DARK, "이번에는 두 쪽 모두 기록의 팔입니다. 정책이 다릅니다."),
        RowOfACard("왼쪽", BLUE, f"앞의 정책({words_of_the_training(arguments.before)})"),
        RowOfACard("오른쪽", BLUE, f"처음부터 다시 배운 정책({words_of_the_training(after)})"),
        RowOfACard("볼 곳", LESS_DARK, "빨간 블록이 초록 상자에 들어가면 정상(초록), 멈추면 문제(빨강)입니다."),
    ]
    video.add(card(HEADING_OF_THE_SECOND_HALF, rows), seconds=SECONDS_OF_THE_FIRST_CARD)
    panels = [
        PanelOfAPolicy(arguments.before, words_of_the_training(arguments.before), motors),
        PanelOfAPolicy(after, words_of_the_training(after), motors),
    ]
    add_one_trial_on_each_place(video, panels, HEADING_OF_THE_SECOND_HALF)

    before = arguments.before.name
    on_the_robot_file = percent_of(arguments.table, before, ARM_OF_THE_ROBOT_FILE)
    on_the_records = percent_of(arguments.table, before, ARM_OF_THE_RECORDS)
    learned_again = percent_of(arguments.table, after.name, ARM_OF_THE_RECORDS)
    rows = [
        RowOfACard(
            "앞의 정책", color_of(on_the_robot_file), f"로봇 파일의 팔에서 300번 가운데 {on_the_robot_file:.1f}% 성공."
        ),
        RowOfACard("팔을 바꾸면", color_of(on_the_records), f"기록의 팔에서 300번 가운데 {on_the_records:.1f}% 성공."),
        RowOfACard(
            "다시 배우면",
            color_of(learned_again),
            f"기록의 팔에서 300번 가운데 {learned_again:.1f}% 성공. 기준은 85% 이상.",
        ),
        RowOfACard("아직", BLUE, "기록의 팔도 시뮬레이션입니다. 실제 팔에서 확인하는 일이 남았습니다."),
    ]
    video.add(card("결과: 실제 팔의 모터에 맞춰 다시 가르치기", rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
