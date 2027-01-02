"""명령(action)이 모터에 40ms 늦게 도착할 때의 보행을 영상으로 만든다.

추가 학습 전의 정책과 추가 학습 후의 정책이 걷는 모습을 나란히 보인다.

영상의 순서
  1. 무엇을 하는 영상인지, 정상이면 어떻게 보이고 문제가 있으면 어떻게 보이는지.
  2. 로봇마다: 왼쪽은 추가 학습 전, 오른쪽은 지연을 넣어 추가 학습한 후. 걸으라고 준 속도와 출발 상태는 같다.
     추가 학습 전의 정책이 넘어진 에피소드를 고르고, 같은 조건을 추가 학습 후의 정책에 준다.
  3. 결과 표(walk_with_delay.csv)에서 읽은 숫자.

실행: python render_walking_video_with_action_delay.py --table <walk_with_delay.csv> --policies <폴더> --seed 1
      --output <영상.mp4>
정책은 <폴더>/<로봇>_delay_and_memory_seed_<번호>/policy.pt에서 읽는다.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from compare_walking_with_action_delay import METHOD_BASELINE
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
from mujoco_walking_simulation import CONTROL_TIMESTEP_S, SimulationSettings
from render_sim_to_sim_walking_video import (
    END_HOLD_DURATION_S,
    FIRST_SEARCH_SEED,
    MAX_SEARCH_SEEDS,
    MIN_SHOWN_COMMAND_SPEED_MPS,
    ROBOT_DISPLAY_NAMES,
    SHOWN_EPISODE_DURATION_S,
    EpisodeRenderer,
    RecordedEpisode,
    VideoPanel,
    compose_frame,
    get_status_label,
    record_episode,
)
from train_walking_with_action_delay import METHOD_DELAY_WITH_ACTION_HISTORY, make_training_settings
from walking_actor_critic import POLICY_FILE_NAME
from walking_robots import WALKING_ROBOTS, WalkingRobot

SHOWN_DELAY_STEPS = 2
SHOWN_CONDITION = f"delay_{SHOWN_DELAY_STEPS}"
SHOWN_DELAY_MS = round(SHOWN_DELAY_STEPS * CONTROL_TIMESTEP_S * 1000.0)
# 넘어진 뒤의 모습도 잠깐 보여야 한다. 그래서 장면이 끝나기 1초 전까지 넘어진 에피소드를 고른다.
LATEST_SHOWN_FALL_TIME_S = SHOWN_EPISODE_DURATION_S - 1.0


@dataclass(frozen=True)
class BeforeAfterScene:
    """나란히 보일 두 에피소드의 설정. 걸으라고 준 속도, 출발 상태, 바닥은 같고 정책만 다르다."""

    robot: WalkingRobot
    settings: SimulationSettings
    baseline_policy_path: Path | None  # 없으면 Isaac Lab에서 학습한 정책을 쓴다
    finetuned_policy_path: Path
    title: str
    baseline_caption: str
    finetuned_caption: str
    # 추가 학습 전의 정책이 넘어지는 에피소드를 찾으려고 실행해 보는 에피소드 수의 최댓값
    max_search_seeds: int = MAX_SEARCH_SEEDS


def find_falling_episode(scene: BeforeAfterScene) -> tuple[int, RecordedEpisode]:
    """추가 학습 전의 정책이 넘어지는 첫 에피소드와 그 시드를 찾는다.

    넘어지는 에피소드가 없으면, 걸으라고 준 속도가 충분히 빠른 첫 에피소드를 돌려준다.
    """
    moving_episodes: list[tuple[int, RecordedEpisode]] = []
    for seed in range(FIRST_SEARCH_SEED, FIRST_SEARCH_SEED + scene.max_search_seeds):
        episode = record_episode(scene.robot, scene.settings, seed, scene.baseline_policy_path)
        if numpy.linalg.norm(episode.frames[0].target_velocity[:2]) < MIN_SHOWN_COMMAND_SPEED_MPS:
            continue
        if episode.result.has_fallen and episode.result.duration_s <= LATEST_SHOWN_FALL_TIME_S:
            return seed, episode
        if not moving_episodes:
            moving_episodes.append((seed, episode))
    return moving_episodes[0]


def add_before_after_scene(video: ExplainedVideo, scene: BeforeAfterScene) -> None:
    """두 정책을 같은 시드로 실행한다. 그래서 걸으라고 준 속도와 출발 상태가 같고, 다른 것은 정책 하나뿐이다."""
    seed, baseline = find_falling_episode(scene)
    finetuned = record_episode(scene.robot, scene.settings, seed, scene.finetuned_policy_path)
    renderer = EpisodeRenderer(scene.robot, scene.settings)
    subtitle = "두 로봇에게 걸으라고 준 속도와 출발 상태는 같습니다. 다른 것은 정책 하나뿐입니다."
    if baseline.result.has_fallen:
        subtitle = "추가 학습 전의 정책이 넘어진 경우를 골라, 같은 조건을 추가 학습한 정책에 줬습니다."
    video_frame = numpy.zeros(0)
    for index in range(round(SHOWN_EPISODE_DURATION_S * FRAMES_PER_SECOND)):
        time_s = index / FRAMES_PER_SECOND
        panels = []
        for episode, caption in ((baseline, scene.baseline_caption), (finetuned, scene.finetuned_caption)):
            label, color = get_status_label(episode, time_s, SHOWN_EPISODE_DURATION_S - 1.0 / FRAMES_PER_SECOND)
            panels.append(VideoPanel(renderer.render(episode.get_frame_at(time_s)), caption, label, color))
        video_frame = compose_frame(scene.title, subtitle, panels)
        video.add(video_frame)
    video.add(video_frame, END_HOLD_DURATION_S)
    renderer.close()


def format_fall_counts(rows: list[dict[str, str]], robot_name: str, method: str, condition: str) -> str:
    """에피소드 수와 넘어진 횟수를 글로 만든다. 시드가 여러 개이면 모두 더한다."""
    matching_rows = [
        row for row in rows if (row["robot"], row["method"], row["condition"]) == (robot_name, method, condition)
    ]
    episodes, falls = (
        sum(int(row["episodes"]) for row in matching_rows),
        sum(int(row["falls"]) for row in matching_rows),
    )
    return f"{episodes}번 가운데 {falls}번"


def make_cards(rows: list[dict[str, str]], robots: list[WalkingRobot]) -> tuple[numpy.ndarray, numpy.ndarray]:
    first_card = card(
        "명령이 늦게 도착해도 넘어지지 않게 추가 학습하기",
        [
            RowOfACard("무엇", BLUE, f"정책이 보낸 명령이 모터에 {SHOWN_DELAY_MS}ms 늦게 도착할 때 걷는 모습입니다."),
            RowOfACard(
                "정상이면", GREEN, "넘어지지 않고, 파란 화살표(실제 속도)가 초록 화살표(명령한 속도)를 따라갑니다."
            ),
            RowOfACard(
                "문제이면",
                RED,
                "비틀거리다 넘어집니다. 명령이 도착했을 때는 로봇의 자세가 이미 달라져 있기 때문입니다.",
            ),
            RowOfACard("볼 곳", BLUE, "왼쪽은 추가 학습 전, 오른쪽은 지연을 넣어 추가 학습한 후입니다."),
        ],
    )
    result_rows = []
    for robot in robots:
        baseline_text = format_fall_counts(rows, robot.name, METHOD_BASELINE, SHOWN_CONDITION)
        finetuned_text = format_fall_counts(rows, robot.name, METHOD_DELAY_WITH_ACTION_HISTORY, SHOWN_CONDITION)
        result_rows.append(
            RowOfACard(
                ROBOT_DISPLAY_NAMES[robot.name],
                BLUE,
                f"넘어진 횟수: 추가 학습 전 {baseline_text}, 추가 학습 후 {finetuned_text}",
            )
        )
    conclusion = (
        "넘어진 원인은 처음 학습할 때 지연이 없었던 것입니다. "
        "지연을 넣어 추가 학습하고, 직전에 보낸 명령 3개를 정책의 입력에 넣었습니다."
    )
    return first_card, card("결과와 뜻", [*result_rows, RowOfACard("뜻", BLUE, conclusion)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="명령에 지연이 있을 때, 추가 학습 전과 후의 보행을 비교하는 영상을 만든다."
    )
    parser.add_argument("--table", type=Path, required=True, help="compare_walking_with_action_delay.py가 만든 표")
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--robots", nargs="+", default=list(WALKING_ROBOTS), choices=list(WALKING_ROBOTS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.table.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    robots = [WALKING_ROBOTS[name] for name in arguments.robots]
    first_card, last_card = make_cards(rows, robots)
    video = ExplainedVideo(arguments.output)
    video.add(first_card, SECONDS_OF_THE_FIRST_CARD)
    for robot in robots:
        policy_directory = arguments.policies / f"{robot.name}_{METHOD_DELAY_WITH_ACTION_HISTORY}_seed_{arguments.seed}"
        settings = replace(make_training_settings(robot), push_velocity_mps=0.0, action_delay_steps=SHOWN_DELAY_STEPS)
        scene = BeforeAfterScene(
            robot,
            settings,
            baseline_policy_path=None,
            finetuned_policy_path=policy_directory / POLICY_FILE_NAME,
            title=f"{ROBOT_DISPLAY_NAMES[robot.name]}: 명령이 모터에 {SHOWN_DELAY_MS}ms 늦게 도착할 때",
            baseline_caption="추가 학습 전",
            finetuned_caption="지연을 넣어 추가 학습한 후",
        )
        add_before_after_scene(video, scene)
    video.add(last_card, SECONDS_OF_THE_LAST_CARD)
    video.close()
    print(f"[영상] 저장: {arguments.output} ({video.frame_count / FRAMES_PER_SECOND:.1f}초)")


if __name__ == "__main__":
    main()
