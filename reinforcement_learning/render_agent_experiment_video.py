"""에이전트가 한 실험을 설명이 들어간 영상으로 만든다.

1. 회차마다: 왼쪽에 에이전트가 쓴 후보들의 이름, 이유, 성공률. 오른쪽에 그 회차에서 가장 좋았던 후보로 학습한 팔 6개.
2. 에이전트가 고른 후보와 사람이 설계한 보상의 결과.
3. 다른 팔로 옮기기: 왼쪽은 맞추기 전의 정책, 오른쪽은 에이전트가 맞춘 뒤의 정책. 모터 값이 다른 팔 6개에서 실행한다.
4. 마지막 카드: 결과와 그 의미.

다른 팔로 옮긴 정책을 학습한 보상은 결과 폴더의 reward_of_the_adaptation.txt에 적혀 있다(agent 또는 person).
보여 주는 에피소드 6개는 평가(시범의 위치들 사이, 300개)의 처음 6개다. 잘된 것만 고르지 않는다.
초록은 상자에 넣음, 빨강은 넣지 못함, 파랑은 하는 중이다. 2배속으로 재생한다.

    python render_agent_experiment_video.py --scene <장면 json> --motors <모터 json> --results <결과 폴더> \
        --output <영상 파일>
"""

import argparse
import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy
from compare_agent_and_human_rewards import AGENT_REWARD_LABEL, HUMAN_REWARD_LABEL
from episode_video_panels import (
    FINAL_HOLD_DURATION_S,
    GRID_STEPS_PER_FRAME,
    IMAGE_TOP_PX,
    RecordedEvaluation,
    TableRenderer,
    compute_frame_duration_s,
    make_blank_frame,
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
    WIDTH_OF_THE_VIDEO,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    lines_that_fit,
    regular_font,
)
from motors_of_the_so101 import MotorValues, load_the_motors
from normalized_policy import load_policy
from PIL import Image, ImageDraw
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
from residual_action import ImitationWithResidual
from train_candidate import POLICY_FILE_NAME

SHOWN_EPISODE_COUNT = 6
EPISODE_COLUMN_COUNT = 2
HALF_WIDTH_PX = WIDTH_OF_THE_VIDEO // 2
CELL_WIDTH_PX = 318
CELL_HEIGHT_PX = 172
CELL_BORDER_PX = 5
CANDIDATE_ROW_HEIGHT_PX = 140
MAX_REASON_LINES = 3
PERCENT = 100.0
ADAPTATION_CSV_NAME = "adaptation.csv"
MIDDLE_CARD_DURATION_S = 6.0
ADAPTATION_REWARD_FILE_NAME = "reward_of_the_adaptation.txt"
REWARD_TITLES = {
    AGENT_REWARD_LABEL: "에이전트가 고른 보상으로 학습한 정책",
    HUMAN_REWARD_LABEL: "사람이 설계한 보상으로 학습한 정책",
}


@dataclass(frozen=True)
class DisplayedCandidate:
    """표의 한 줄: 에이전트가 쓴 후보 하나."""

    name: str
    reason: str
    success_rate: float | None
    directory: Path


class EpisodeImageGrid:
    """한 가지 정책의 에피소드 6개를 두 열로 배치한 그림. 끝난 에피소드는 다시 그리지 않는다."""

    def __init__(self, recording: RecordedEvaluation, renderer: TableRenderer) -> None:
        self.recording = recording
        self.renderer = renderer
        self.finished_images: dict[int, Image.Image] = {}

    def draw_into(self, image: Image.Image, draw: ImageDraw.ImageDraw, left_edge_px: int, step: int) -> None:
        for episode_index in range(self.recording.episode_count):
            row, column = divmod(episode_index, EPISODE_COLUMN_COUNT)
            left_px = left_edge_px + column * CELL_WIDTH_PX
            top_px = IMAGE_TOP_PX + row * CELL_HEIGHT_PX
            _, color = self.recording.get_label_and_color(episode_index, step)
            draw.rectangle(
                (left_px + 1, top_px + 1, left_px + CELL_WIDTH_PX - 2, top_px + CELL_HEIGHT_PX - 2), fill=color
            )
            image.paste(self.render(episode_index, step), (left_px + CELL_BORDER_PX, top_px + CELL_BORDER_PX))
        top_px = IMAGE_TOP_PX + (SHOWN_EPISODE_COUNT // EPISODE_COLUMN_COUNT) * CELL_HEIGHT_PX + 14
        text = (
            f"상자에 넣은 에피소드: {self.recording.episode_count}개 가운데 {self.recording.count_successes_at(step)}개"
        )
        draw.text((left_edge_px + 8, top_px), text, fill=WHITE, font=bold_font(29))

    def render(self, episode_index: int, step: int) -> Image.Image:
        if episode_index in self.finished_images:
            return self.finished_images[episode_index]
        image = self.renderer.render(self.recording.get_state_at(episode_index, step))
        if step >= self.recording.get_last_shown_step(episode_index):
            self.finished_images[episode_index] = image
        return image


def record_policy_evaluation(
    policy_path: Path, real_table: RealTable, motors: MotorValues, episodes: list[EvaluationEpisode]
) -> RecordedEvaluation:
    policy, _ = load_policy(policy_path)
    evaluation = TableEvaluation(real_table, episodes, motors)
    return RecordedEvaluation(policy_path.parent.name, evaluation, ImitationWithResidual(None, policy, len(episodes)))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_round_candidates(results: Path) -> dict[int, list[DisplayedCandidate]]:
    candidates_by_round: dict[int, list[DisplayedCandidate]] = {}
    for row in read_rows(results / "experiment/candidates.csv"):
        success_rate = None
        if row["success_rate"]:
            success_rate = float(row["success_rate"])
        directory = results / f"experiment/round_{row['round']}" / row["candidate"]
        candidate = DisplayedCandidate(row["candidate"], row["reason"], success_rate, directory)
        candidates_by_round.setdefault(int(row["round"]), []).append(candidate)
    return candidates_by_round


def get_success_color(success_rate: float | None) -> tuple[int, int, int]:
    if success_rate is None or success_rate == 0.0:
        return RED
    if success_rate >= MIN_SUCCESS_RATE:
        return GREEN
    return BLUE


def format_success_rate(success_rate: float | None) -> str:
    if success_rate is None:
        return "검사에서 거부됨"
    return f"성공률 {success_rate * PERCENT:.0f}%"


def draw_candidate_list(
    draw: ImageDraw.ImageDraw, candidates: Sequence[DisplayedCandidate], best_candidate: DisplayedCandidate
) -> None:
    for index, candidate in enumerate(candidates):
        top_px = IMAGE_TOP_PX + index * CANDIDATE_ROW_HEIGHT_PX
        box = (10, top_px, HALF_WIDTH_PX - 12, top_px + CANDIDATE_ROW_HEIGHT_PX - 10)
        draw.rounded_rectangle(box, radius=8, fill=LESS_DARK)
        name = candidate.name
        if candidate is best_candidate:
            name += "  (오른쪽)"
        draw.text((24, top_px + 8), name, fill=WHITE, font=bold_font(22))
        label_box = (HALF_WIDTH_PX - 176, top_px + 8, HALF_WIDTH_PX - 24, top_px + 42)
        draw_a_filled_label(
            draw,
            label_box,
            format_success_rate(candidate.success_rate),
            get_success_color(candidate.success_rate),
            bold_font(21),
        )
        lines = lines_that_fit(candidate.reason, regular_font(19), HALF_WIDTH_PX - 60)
        for number, line in enumerate(lines[:MAX_REASON_LINES]):
            draw.text((24, top_px + 46 + number * 26), line, fill=LIGHT_GRAY, font=regular_font(19))


def add_round(
    video: ExplainedVideo,
    heading: str,
    candidates: list[DisplayedCandidate],
    best_candidate: DisplayedCandidate,
    image_grid: EpisodeImageGrid,
) -> None:
    text = "왼쪽: 후보의 이름과 이유, 에피소드 100개의 성공률 | 오른쪽: 가장 좋았던 후보로 학습한 팔 6개, 2배속 재생"

    def render_frame(step: int) -> numpy.ndarray:
        image, draw = make_blank_frame(heading, text)
        draw_candidate_list(draw, candidates, best_candidate)
        image_grid.draw_into(image, draw, HALF_WIDTH_PX + 2, step)
        return numpy.asarray(image)

    add_playback(video, render_frame, image_grid.recording.get_last_step())


def add_playback(video: ExplainedVideo, render_frame: Callable[[int], numpy.ndarray], last_step: int) -> None:
    for step in range(0, last_step, GRID_STEPS_PER_FRAME):
        video.add(render_frame(step), duration_s=compute_frame_duration_s(GRID_STEPS_PER_FRAME))
    video.add(render_frame(last_step), duration_s=FINAL_HOLD_DURATION_S)


def add_arm_transfer(
    video: ExplainedVideo, before_grid: EpisodeImageGrid, after_grid: EpisodeImageGrid, policy_title: str
) -> None:
    text = f"{policy_title}, 모터 값이 다른 팔 6개 | 파랑: 하는 중, 초록: 상자에 넣음, 빨강: 넣지 못함 | 2배속 재생"

    def render_frame(step: int) -> numpy.ndarray:
        image, draw = make_blank_frame("다른 팔로 옮기기: 맞추기 전과 후", text)
        titles = ("맞추기 전: 시뮬레이션에서 학습한 그대로", "에이전트가 시뮬레이션을 고치고 추가로 학습시킨 뒤")
        for index, (title, image_grid) in enumerate(zip(titles, (before_grid, after_grid), strict=True)):
            left_px = index * HALF_WIDTH_PX
            draw.text((left_px + 10, 84), title, fill=LIGHT_GRAY, font=bold_font(21))
            image_grid.draw_into(image, draw, left_px + 2, step)
        return numpy.asarray(image)

    add_playback(video, render_frame, max(before_grid.recording.get_last_step(), after_grid.recording.get_last_step()))


def compute_median_success_rate(rows: list[dict[str, str]], reward_label: str) -> float:
    success_rates = []
    for row in rows:
        if row["reward"] == reward_label and row["area"] == AREA_BETWEEN_DEMONSTRATIONS:
            success_rates.append(float(row["success_rate"]))
    return float(numpy.median(success_rates))


def build_comparison_card(results: Path) -> numpy.ndarray:
    rows = read_rows(results / "rewards_of_the_agent_and_a_person.csv")
    agent_median_rate = compute_median_success_rate(rows, AGENT_REWARD_LABEL)
    human_median_rate = compute_median_success_rate(rows, HUMAN_REWARD_LABEL)
    criterion_text = f"합격 기준 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상"
    lines = [
        RowOfACard(
            "에이전트",
            get_success_color(agent_median_rate),
            f"에이전트가 고른 보상으로 학습한 정책 3개의 성공률 중앙값 "
            f"{agent_median_rate * PERCENT:.1f}%({criterion_text}).",
        ),
        RowOfACard(
            "사람",
            get_success_color(human_median_rate),
            f"사람이 다섯 단계로 설계한 보상으로 학습한 정책 3개의 성공률 중앙값 {human_median_rate * PERCENT:.1f}%.",
        ),
        RowOfACard("조건", LESS_DARK, "두 쪽 모두 1,000만 스텝을 학습했고, 같은 에피소드 300개로 평가했습니다."),
    ]
    return card("에이전트가 고른 보상과 사람이 설계한 보상", lines)


Adaptation = list[dict[str, str]]


def load_adaptations(results: Path) -> dict[int, Adaptation]:
    """정책(시드)마다, 다른 팔에 맞춘 회차별 기록. 첫 줄은 맞추기 전이다."""
    adaptations = {}
    for directory in sorted((results / "adaptation").glob("seed_*")):
        adaptation_csv_path = directory / ADAPTATION_CSV_NAME
        if adaptation_csv_path.is_file():
            adaptations[int(directory.name.rsplit("_", 1)[1])] = read_rows(adaptation_csv_path)
    return adaptations


def get_success_rate(row: dict[str, str]) -> float:
    return float(row["arm_success_rate"])


def get_final_success_rate(seed_and_rows: tuple[int, Adaptation]) -> float:
    return get_success_rate(seed_and_rows[1][-1])


def find_median_seed(adaptations: dict[int, Adaptation]) -> int:
    """마지막 성공률이 중앙값인 정책의 시드.

    영상 하나가 모든 정책을 대표하므로, 가장 좋은 정책도 가장 나쁜 정책도 고르지 않는다.
    """
    ordered_adaptations = sorted(adaptations.items(), key=get_final_success_rate)
    return ordered_adaptations[len(ordered_adaptations) // 2][0]


def get_best_success_rate_after_round(rows: Adaptation) -> float:
    """다른 팔에 맞춘 회차들 가운데 가장 높았던 성공률. 첫 줄(맞추기 전)은 넣지 않는다."""
    return max(get_success_rate(row) for row in rows[1:])


def format_percents(success_rates: Sequence[float]) -> str:
    return ", ".join(f"{success_rate * PERCENT:.1f}%" for success_rate in success_rates)


def build_last_card(adaptations: dict[int, Adaptation], shown_seed: int) -> numpy.ndarray:
    """정책 하나가 아니라, 다른 팔에 맞춘 모든 정책의 결과를 적는다. 판정은 마지막 회차의 중앙값으로 한다."""
    seeds = sorted(adaptations)
    initial_rates = [get_success_rate(adaptations[seed][0]) for seed in seeds]
    final_rates = [get_success_rate(adaptations[seed][-1]) for seed in seeds]
    best_rates = [get_best_success_rate_after_round(adaptations[seed]) for seed in seeds]
    initial_median, final_median = float(numpy.median(initial_rates)), float(numpy.median(final_rates))
    round_count = len(adaptations[shown_seed]) - 1
    if final_median >= MIN_SUCCESS_RATE:
        meaning = "두 팔이 다르게 움직이는 것을 보고 시뮬레이션의 모터 값을 고쳐서, 다른 팔에서도 성공하게 했습니다."
    elif final_median > initial_median:
        meaning = "시뮬레이션의 모터 값을 고친 뒤에 좋아졌지만, 마지막 회차의 중앙값은 합격 기준에 못 미칩니다."
    else:
        meaning = "시뮬레이션의 모터 값을 고쳤지만 좋아지지 않았습니다."
    criterion_text = f"합격 기준 {MIN_SUCCESS_RATE * PERCENT:.0f}% 이상"
    shown_rows = adaptations[shown_seed]
    shown_change = (
        f"{get_success_rate(shown_rows[0]) * PERCENT:.1f}% → {get_success_rate(shown_rows[-1]) * PERCENT:.1f}%"
    )
    lines = [
        RowOfACard(
            "맞추기 전",
            get_success_color(initial_median),
            f"정책 {len(seeds)}개가 다른 팔에서 {format_percents(initial_rates)} 성공(에피소드 300개씩).",
        ),
        RowOfACard(
            "맞춘 뒤",
            get_success_color(final_median),
            f"{round_count}회차 뒤 {format_percents(final_rates)}. "
            f"중앙값 {final_median * PERCENT:.1f}%({criterion_text}). "
            f"가장 좋았던 회차에는 {format_percents(best_rates)}.",
        ),
        RowOfACard("의미", BLUE, meaning),
        RowOfACard("이 영상", LESS_DARK, f"마지막 성공률이 중앙값인 정책입니다({shown_change})."),
        RowOfACard(
            "참고", LESS_DARK, "여기서 다른 팔은 모터 값을 실제 팔과 같게 맞춘 시뮬레이션입니다. 실제 팔이 아닙니다."
        ),
    ]
    return card("결과: 다른 팔로 옮기기", lines)


def build_first_card() -> numpy.ndarray:
    lines = [
        RowOfACard(
            "무엇",
            LESS_DARK,
            "언어 모델이 로봇 학습의 보상을 코드로 쓰고, 학습을 실행하고, 결과를 읽고 고치는 일을 반복합니다.",
        ),
        RowOfACard(
            "사람이 한 일",
            LESS_DARK,
            "과제를 글로 적어 주고, 에이전트가 쓴 보상이 성공한 시범을 따라가는 동안 계속 커지는지 확인하는 검사를 "
            "만들었습니다. 사람이 설계한 보상은 보여 주지 않았습니다.",
        ),
        RowOfACard("정상이면", GREEN, "회차가 지날수록 팔이 블록을 쥐고, 들고, 상자에 넣는 횟수가 늘어남"),
        RowOfACard("문제이면", RED, "블록 앞에서 멈추거나, 블록을 쥔 채로 놓지 않음"),
    ]
    return card("보상을 스스로 쓰고 고치는 에이전트", lines)


def find_adapted_policy_path(directory: Path) -> Path:
    """가장 마지막 회차에서 학습한 정책."""
    policy_paths = sorted(directory.glob(f"round_*/training/{POLICY_FILE_NAME}"))
    if not policy_paths:
        raise FileNotFoundError(f"다른 팔에 맞춘 뒤의 정책이 없습니다: {directory}")
    return policy_paths[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 한 실험을 영상으로 만든다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="다른 팔로 옮기는 장면에서 보여 줄 정책. 지정하지 않으면 마지막 성공률이 중앙값인 정책",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    results = arguments.results
    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    episodes = make_evaluation_episodes(real_table, AREA_BETWEEN_DEMONSTRATIONS, EPISODES_PER_POSITION)[
        :SHOWN_EPISODE_COUNT
    ]
    width = CELL_WIDTH_PX - 2 * CELL_BORDER_PX
    height = CELL_HEIGHT_PX - 2 * CELL_BORDER_PX
    render_environment = TableEvaluation(real_table, episodes, motors).environment
    renderer = TableRenderer(render_environment, width, height, uses_shadows=False)

    video = ExplainedVideo(arguments.output)
    video.add(build_first_card(), duration_s=SECONDS_OF_THE_FIRST_CARD)
    candidates_by_round = load_round_candidates(results)
    for round_number, candidates in sorted(candidates_by_round.items()):
        trained_candidates = [candidate for candidate in candidates if candidate.success_rate is not None]
        if not trained_candidates:
            continue
        best_candidate = max(trained_candidates, key=get_success_rate_or_zero)
        recording = record_policy_evaluation(
            best_candidate.directory / "training" / POLICY_FILE_NAME, real_table, motors, episodes
        )
        heading = f"{round_number}회차(전체 {max(candidates_by_round)}회차): 에이전트가 쓴 후보 {len(candidates)}개"
        add_round(video, heading, candidates, best_candidate, EpisodeImageGrid(recording, renderer))
    video.add(build_comparison_card(results), duration_s=MIDDLE_CARD_DURATION_S)

    adaptations = load_adaptations(results)
    seed = arguments.seed
    if seed is None:
        seed = find_median_seed(adaptations)
    policy_path_before = results / f"policies/on_the_robot_file/seed_{seed}" / POLICY_FILE_NAME
    reward_label = (results / ADAPTATION_REWARD_FILE_NAME).read_text(encoding="utf-8").strip()
    adaptation_directory = results / f"adaptation/seed_{seed}"
    recordings = []
    for policy_path in (policy_path_before, find_adapted_policy_path(adaptation_directory)):
        recordings.append(
            EpisodeImageGrid(record_policy_evaluation(policy_path, real_table, motors, episodes), renderer)
        )
    add_arm_transfer(video, recordings[0], recordings[1], REWARD_TITLES[reward_label])
    video.add(build_last_card(adaptations, seed), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


def get_success_rate_or_zero(candidate: DisplayedCandidate) -> float:
    if candidate.success_rate is None:
        return 0.0
    return candidate.success_rate


if __name__ == "__main__":
    main()
