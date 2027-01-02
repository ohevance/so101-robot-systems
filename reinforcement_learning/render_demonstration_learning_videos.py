"""시범으로 학습한 두 가지 방법을 비교하는, 설명이 들어간 영상을 만든다.

- residual: 첫째는 시범만 모방한 정책(ACT), 둘째는 그 정책의 출력에 강화학습으로 학습한 보정을 더한 정책.
- tracking: 첫째는 가장 가까운 시범의 명령을 그대로 재생한 것, 둘째는 시범을 따라갈수록 보상을 받도록 학습한 정책.

시범의 위치들 사이(wide)에서 평가한다. 평가 에피소드 300개에서 블록 위치 다섯 곳마다 앞의 3개씩, 모두 15개를 보여 준다.
잘된 것만 고르지 않으려고 순서대로 앞의 것을 쓴다. 두 방법은 같은 블록 위치와 같은 팔 자세에서 시작한다.
먼저 첫째 방법이 실패한 에피소드 하나를 두 방법으로 나란히 가까이에서 보여 주고,
그다음에 방법마다 에피소드 15개를 동시에 보여 준다.
초록은 상자에 넣음, 빨강은 넣지 못함, 파랑은 하는 중이다. 마지막 카드의 숫자는 에피소드 300개를 평가한 표에서 읽는다.

    python render_demonstration_learning_videos.py --pair residual --scene <장면 json> --motors <모터 json> \
        --policies <정책 폴더> --seed 1 --summary <policies_on_the_real_desk.csv> --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy
from act_imitation_policy import load_imitation_policy
from demonstration_selection import collect_successful_demonstrations
from demonstration_tracking_environment import build_reference_motions
from episode_video_panels import (
    FINAL_HOLD_DURATION_S,
    GRID_STEPS_PER_FRAME,
    IMAGE_TOP_PX,
    RecordedEvaluation,
    TableRenderer,
    compute_frame_duration_s,
    make_blank_frame,
)
from evaluate_policies_on_real_table import (
    IMITATION_POLICY_NAME,
    REPLAY_NAME,
    RESIDUAL_POLICY_NAME,
    TRACKING_POLICY_NAME,
    PolicyFactory,
    make_imitation_policy_factory,
    make_replay_policy_factory,
    make_tracking_policy_factory,
)
from explained_video import (
    BLUE,
    GREEN,
    LESS_DARK,
    LIGHT_GRAY,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
)
from motors_of_the_so101 import MotorValues, load_the_motors
from normalized_policy import load_policy
from PIL import Image
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    EPISODES_PER_POSITION,
    MIN_SUCCESS_RATE,
    EvaluationEpisode,
    RealTable,
    TableEvaluation,
    build_real_table,
    load_scene,
    make_evaluation_episodes,
)
from train_act_on_demonstrations import IMITATION_FILE_NAME
from train_residual_policy_with_ppo import RESIDUAL_POLICY_FILE_NAME
from train_tracking_policy_with_ppo import TRACKING_POLICY_FILE_NAME

RESIDUAL_PAIR = "residual"
TRACKING_PAIR = "tracking"

# 가까이 보기: 화면을 반으로 나눠 두 방법을 나란히 보여 준다.
CLOSE_UP_WIDTH_PX = 640
CLOSE_UP_HEIGHT_PX = 480

# 동시에 보기: 열은 블록의 위치이고, 행은 그 위치의 첫째, 둘째, 셋째 에피소드다.
SHOWN_EPISODES_PER_POSITION = 3
CELL_WIDTH_PX = 256
CELL_HEIGHT_PX = 170
CELL_BORDER_PX = 6
CLOSE_UP_STEPS_PER_FRAME = 2
PERCENT = 100.0

METHOD_ORDINALS = ("첫째", "둘째")


@dataclass(frozen=True)
class VideoPair:
    """나란히 보여 줄 두 방법과, 영상에 넣을 글."""

    heading: str
    policy_names: tuple[str, str]
    titles: tuple[str, str]
    description: str
    difference: str
    meaning: str


PAIRS = {
    RESIDUAL_PAIR: VideoPair(
        heading="시범만 모방한 정책과, 강화학습으로 학습한 보정을 더한 정책",
        policy_names=(IMITATION_POLICY_NAME, RESIDUAL_POLICY_NAME),
        titles=("시범만 모방한 정책", "모방 정책 + 강화학습 보정"),
        description="시범을 모방한 정책이, 시뮬레이션에서 시범에 없던 위치에 놓인 블록을 상자로 옮깁니다.",
        difference="첫째는 시범만 모방했고, 둘째는 그 정책의 출력에 강화학습으로 학습한 작은 보정을 더했습니다.",
        meaning="시범에 없던 위치에서 실패하던 동작을, 성공했을 때만 주는 보상으로 학습해서 고쳤습니다.",
    ),
    TRACKING_PAIR: VideoPair(
        heading="시범을 그대로 재생한 것과, 시범을 따라가도록 학습한 정책",
        policy_names=(REPLAY_NAME, TRACKING_POLICY_NAME),
        titles=("가장 가까운 시범을 재생", "시범을 따라가도록 학습한 정책"),
        description="사람의 시범을 따라 할 기준 동작으로 삼아, 시범에 없던 위치에 놓인 블록을 상자로 옮깁니다.",
        difference="첫째는 사람이 준 명령을 그대로 재생하고, 둘째는 시범과 같이 움직일수록 보상을 받도록 학습했습니다.",
        meaning="시범을 그대로 외운 것이 아니라, 블록이 옮겨진 만큼 손의 위치를 바꿔서 따라갑니다.",
    ),
}


def add_close_up(
    video: ExplainedVideo, recordings: Sequence[RecordedEvaluation], renderer: TableRenderer, heading: str
) -> None:
    """첫째 방법이 실패한 에피소드 가운데 첫 번째 것을, 두 방법으로 나란히 보여 준다."""
    episode_index = 0
    shown_text = "가까이 보기: 첫 번째 에피소드"
    for candidate in range(recordings[0].episode_count):
        if not recordings[0].has_succeeded(candidate, recordings[0].get_last_step()):
            episode_index = candidate
            shown_text = "가까이 보기: 첫째 방법이 실패한 에피소드"
            break
    subtitle = f"{shown_text} | 볼 곳: 빨간 블록이 초록 상자에 들어가는지 | 2배속 재생"
    last_step = max(recording.get_last_shown_step(episode_index) for recording in recordings)

    def render_frame(step: int) -> numpy.ndarray:
        frame, draw = make_blank_frame(heading, subtitle)
        for index, recording in enumerate(recordings):
            left_px = index * CLOSE_UP_WIDTH_PX
            draw.text((left_px + 14, 82), recording.title, fill=LIGHT_GRAY, font=bold_font(24))
            frame.paste(renderer.render(recording.get_state_at(episode_index, step)), (left_px, IMAGE_TOP_PX))
            state_label, color = recording.get_label_and_color(episode_index, step)
            top_px = IMAGE_TOP_PX + CLOSE_UP_HEIGHT_PX + 16
            label_box = (left_px + 6, top_px, left_px + CLOSE_UP_WIDTH_PX - 6, top_px + 60)
            draw_a_filled_label(draw, label_box, state_label, color, bold_font(28))
        return numpy.asarray(frame)

    for step in range(0, last_step, CLOSE_UP_STEPS_PER_FRAME):
        video.add(render_frame(step), duration_s=compute_frame_duration_s(CLOSE_UP_STEPS_PER_FRAME))
    video.add(render_frame(last_step), duration_s=FINAL_HOLD_DURATION_S)


def add_episode_grid(video: ExplainedVideo, recording: RecordedEvaluation, renderer: TableRenderer) -> None:
    """한 방법의 에피소드 15개를 동시에 보여 준다. 끝난 에피소드의 화면은 다시 렌더링하지 않는다."""
    subtitle = "세로 한 줄이 블록 위치 하나 | 파랑: 하는 중, 초록: 상자에 넣음, 빨강: 넣지 못함 | 2배속 재생"
    finished_images: dict[int, Image.Image] = {}

    def render_episode_image(episode_index: int, step: int) -> Image.Image:
        if episode_index in finished_images:
            return finished_images[episode_index]
        image = renderer.render(recording.get_state_at(episode_index, step))
        if step >= recording.get_last_shown_step(episode_index):
            finished_images[episode_index] = image
        return image

    def render_frame(step: int) -> numpy.ndarray:
        heading = f"{recording.title}: 에피소드 {recording.episode_count}개를 동시에"
        frame, draw = make_blank_frame(heading, subtitle)
        for episode_index in range(recording.episode_count):
            position_index, row = divmod(episode_index, SHOWN_EPISODES_PER_POSITION)
            left_px = position_index * CELL_WIDTH_PX
            top_px = IMAGE_TOP_PX + row * CELL_HEIGHT_PX
            if row == 0:
                draw.text((left_px + 10, 84), f"블록 위치 {position_index + 1}", fill=LIGHT_GRAY, font=bold_font(21))
            _, color = recording.get_label_and_color(episode_index, step)
            draw.rectangle(
                (left_px + 1, top_px + 1, left_px + CELL_WIDTH_PX - 2, top_px + CELL_HEIGHT_PX - 2), fill=color
            )
            frame.paste(render_episode_image(episode_index, step), (left_px + CELL_BORDER_PX, top_px + CELL_BORDER_PX))
        top_px = IMAGE_TOP_PX + SHOWN_EPISODES_PER_POSITION * CELL_HEIGHT_PX + 14
        count_text = f"상자에 넣은 에피소드: {recording.episode_count}개 가운데 {recording.count_successes_at(step)}개"
        draw.text((14, top_px), count_text, fill=WHITE, font=bold_font(34))
        return numpy.asarray(frame)

    for step in range(0, recording.get_last_step(), GRID_STEPS_PER_FRAME):
        video.add(render_frame(step), duration_s=compute_frame_duration_s(GRID_STEPS_PER_FRAME))
    video.add(render_frame(recording.get_last_step()), duration_s=FINAL_HOLD_DURATION_S)


def read_seed_rows(summary_path: Path, policy_name: str) -> list[dict[str, str]]:
    """시범의 위치들 사이(wide)에서 평가한 결과를 시드마다 한 줄씩 읽는다.

    시범의 재생은 학습하는 것이 없으므로 한 줄뿐이다.
    """
    with summary_path.open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["policy"] == policy_name]
    rows = [row for row in rows if row["area"] == AREA_BETWEEN_DEMONSTRATIONS]
    if not rows:
        raise ValueError(f"결과 표에 이 정책이 없습니다: {policy_name}")
    return rows


def read_success_percent(row: dict[str, str]) -> float:
    return float(row["success_rate"]) * PERCENT


def find_median_seed(summary_path: Path, policy_name: str) -> int:
    """성공률이 중앙값인 시드.

    영상 하나로 모든 시드를 대표해야 하므로, 가장 좋은 시드도 가장 나쁜 시드도 고르지 않는다.
    """
    rows = sorted(read_seed_rows(summary_path, policy_name), key=read_success_percent)
    return int(rows[len(rows) // 2]["seed"])


def format_seed_summary(title: str, rows: list[dict[str, str]]) -> str:
    """시드가 여러 개이면 성공률의 중앙값, 최솟값, 최댓값과 기준을 통과한 시드의 수를 적는다."""
    criterion_text = f"합격 기준 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상"
    percents = sorted(read_success_percent(row) for row in rows)
    if len(rows) == 1:
        return f"{title}: 에피소드 300개 가운데 {percents[0]:.1f}% 성공({criterion_text})."
    passed_count = sum(row["meets_criteria"] == "True" for row in rows)
    median_percent = percents[len(percents) // 2]
    return (
        f"{title}: 정책 {len(rows)}개의 성공률 중앙값 {median_percent:.1f}%({percents[0]:.1f}~{percents[-1]:.1f}). "
        f"{len(rows)}개 가운데 {passed_count}개가 기준을 통과함({criterion_text})."
    )


def build_last_card_rows(pair: VideoPair, summary_path: Path, seed: int) -> list[RowOfACard]:
    """영상에 나온 정책 하나가 아니라, 학습한 모든 시드의 결과를 적는다.

    절반이 넘는 시드가 기준을 통과해야 초록색이다.
    """
    card_rows = []
    majority_passed = []
    for ordinal, title, policy_name in zip(METHOD_ORDINALS, pair.titles, pair.policy_names, strict=True):
        seed_rows = read_seed_rows(summary_path, policy_name)
        passed_count = sum(row["meets_criteria"] == "True" for row in seed_rows)
        majority_passed.append(2 * passed_count > len(seed_rows))
        color = RED
        if majority_passed[-1]:
            color = GREEN
        card_rows.append(RowOfACard(ordinal, color, format_seed_summary(title, seed_rows)))
    if majority_passed == [False, True]:
        meaning = pair.meaning
    elif majority_passed[1]:
        meaning = "두 방법 모두 기준을 통과했습니다."
    else:
        meaning = "강화학습으로 학습한 정책도 아직 기준에 못 미칩니다."
    card_rows.append(RowOfACard("뜻", BLUE, meaning))
    video_rows = [row for row in read_seed_rows(summary_path, pair.policy_names[1]) if int(row["seed"]) == seed]
    if len(video_rows) == 1:
        shown_percent = read_success_percent(video_rows[0])
        text = f"{pair.titles[1]} 가운데 성공률이 중앙값인 정책입니다({shown_percent:.1f}%)."
        card_rows.append(RowOfACard("이 영상", LESS_DARK, text))
    return card_rows


def build_first_card(pair: VideoPair) -> numpy.ndarray:
    card_rows = [
        RowOfACard("무엇", LESS_DARK, pair.description),
        RowOfACard("다른 점", BLUE, pair.difference),
        RowOfACard("정상이면", GREEN, "블록을 쥐고, 들어서, 상자에 넣고 집게를 벌림"),
        RowOfACard("문제이면", RED, "블록을 쥐지 못하거나, 들다가 떨어뜨림"),
    ]
    return card(pair.heading, card_rows)


def select_first_episodes_per_position(real_table: RealTable) -> list[EvaluationEpisode]:
    """시범의 위치들 사이(wide)의 평가 에피소드 300개에서, 블록 위치마다 앞의 3개씩 고른다.

    블록 위치의 번호 순서대로 늘어놓는다.
    """
    episodes_by_position: dict[int, list[EvaluationEpisode]] = {}
    for episode in make_evaluation_episodes(real_table, AREA_BETWEEN_DEMONSTRATIONS, EPISODES_PER_POSITION):
        episodes_by_position.setdefault(episode.position_number, []).append(episode)
    selected = []
    for position_number in sorted(episodes_by_position):
        selected.extend(episodes_by_position[position_number][:SHOWN_EPISODES_PER_POSITION])
    return selected


def make_policy_factories(
    pair: VideoPair, directory: Path, seed: int, real_table: RealTable, motors: MotorValues, device: str
) -> list[PolicyFactory]:
    """첫째 방법과 둘째 방법의 정책을 만드는 함수들."""
    if pair.policy_names[0] == REPLAY_NAME:
        references = build_reference_motions(collect_successful_demonstrations(real_table.scene, motors))
        tracking_policy, _ = load_policy(directory / TRACKING_POLICY_NAME / f"seed_{seed}" / TRACKING_POLICY_FILE_NAME)
        return [
            make_replay_policy_factory(real_table, motors),
            make_tracking_policy_factory(tracking_policy, references),
        ]
    imitation_policy = load_imitation_policy(
        directory / IMITATION_POLICY_NAME / f"seed_{seed}" / IMITATION_FILE_NAME, device
    )
    residual_policy, _ = load_policy(directory / RESIDUAL_POLICY_NAME / f"seed_{seed}" / RESIDUAL_POLICY_FILE_NAME)
    return [
        make_imitation_policy_factory(imitation_policy, None),
        make_imitation_policy_factory(imitation_policy, residual_policy),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="시범으로 학습한 두 가지 방법을 비교하는 영상을 만든다.")
    parser.add_argument("--pair", choices=sorted(PAIRS), required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="지정하지 않으면 둘째 방법에서 성공률이 중앙값인 시드")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()

    pair = PAIRS[arguments.pair]
    seed = arguments.seed
    if seed is None:
        seed = find_median_seed(arguments.summary, pair.policy_names[1])
    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    episodes = select_first_episodes_per_position(real_table)
    factories = make_policy_factories(pair, arguments.policies, seed, real_table, motors, arguments.device)
    recordings = []
    for ordinal, title, create_policy in zip(METHOD_ORDINALS, pair.titles, factories, strict=True):
        evaluation = TableEvaluation(real_table, episodes, motors)
        recordings.append(RecordedEvaluation(f"{ordinal}. {title}", evaluation, create_policy(episodes)))

    video = ExplainedVideo(arguments.output)
    video.add(build_first_card(pair), duration_s=SECONDS_OF_THE_FIRST_CARD)
    render_environment = TableEvaluation(real_table, episodes, motors).environment
    renderer = TableRenderer(render_environment, CLOSE_UP_WIDTH_PX, CLOSE_UP_HEIGHT_PX, uses_shadows=True)
    add_close_up(video, recordings, renderer, pair.heading)
    cell_image_width_px = CELL_WIDTH_PX - 2 * CELL_BORDER_PX
    cell_image_height_px = CELL_HEIGHT_PX - 2 * CELL_BORDER_PX
    small_renderer = TableRenderer(render_environment, cell_image_width_px, cell_image_height_px, uses_shadows=False)
    for recording in recordings:
        add_episode_grid(video, recording, small_renderer)
    last_card_rows = build_last_card_rows(pair, arguments.summary, seed)
    video.add(card("결과: 시범에 없던 위치에 놓인 블록", last_card_rows), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
