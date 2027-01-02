"""안전 장치가 없을 때와 있을 때를 나란히 비교하는 영상을 만든다. 왼쪽과 오른쪽은 정책, 팔, 목표, 고장이 모두 같다.

장면은 3개이고, 장면마다 조건에 맞는 첫 번째 에피소드를 쓴다.
  1. 관절이 막힘: 안전 장치가 1초 안에, 팔이 아무 데도 닿지 않은 상태로 멈춘 첫 에피소드
  2. 책상 아래에 준 목표: 첫 에피소드
  3. 팔이 자기 몸에 닿는 길: 고장이 없는데도 안전 장치가 없을 때 자기 몸에 닿은 첫 에피소드
마지막 화면의 숫자는 평가 표(evaluate_guard.py가 만든 것)에서 읽는다.

실행: python render_guard_video.py --policy <policy.onnx> --motors <모터 값의 json>
      --tables <평가 표 2개가 있는 폴더> --output <영상.mp4>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from arm_faults import BLOCKED, NO_FAULT, Fault
from arm_shape import Gap
from evaluate_guard import (
    EPISODES_PER_FAULT,
    FAULT_FREE_TABLE_NAME,
    FAULT_TABLE_NAME,
    HEIGHT_UNDER_DESK_M,
    MAX_TIME_TO_STOP_S,
    TARGET_UNDER_DESK,
)
from evaluate_reach_policies_on_three_arms import make_policy_name
from explained_video import (
    BLUE,
    DARK,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    YELLOW,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from guard_episodes import (
    FAULT_TARGET_INDEX,
    MAX_EPISODE_STEP_COUNT,
    STEPS_BEFORE_FAULT,
    EpisodeRun,
    GuardEpisodeRunner,
    make_no_fault,
)
from guard_limits import GAP_UNCHANGED
from motors_of_the_so101 import load_the_motors
from PIL import Image, ImageDraw
from reach_policy_replay import (
    KOREAN_JOINT_NAMES,
    KOREAN_PART_NAMES,
    VIEW_HEIGHT_PX,
    VIEW_WIDTH_PX,
    make_side_view,
    make_top_view,
    project_to_image,
)
from so101_reach_environment import (
    CONTROL_STEPS_PER_TARGET,
    NAME_OF_THE_TARGET,
    SUCCESS_THRESHOLD_M,
)
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

TOP_STRIP_HEIGHT_PX = 84
BOTTOM_STRIP_TOP_PX = TOP_STRIP_HEIGHT_PX + VIEW_HEIGHT_PX
TOP_VIEW_CROP_BOX = (80, 0, 560, 480)
SMALL_IMAGE_SIDE_PX = 210
PANEL_NAME_HEIGHT_PX = 34
MAX_TORQUE_NM = 2.94
PROBLEM_TORQUE_NM = 1.6
BAR_WIDTH_PX = 330
SCENE_END_DURATION_S = 2.5
FAULT_HOLD_DURATION_S = 1.0
MILLIMETERS_PER_METER = 1000.0
CENTIMETERS_PER_METER = 100.0
PANEL_NAMES = ("안전 장치 없음", "안전 장치 있음")
# 거의 학습하지 않은(4,096스텝) 정책의 폴더 이름. 정책이 엉뚱한 목표를 내도 안전 장치가 막는지 확인하는 데 쓴다.
UNDERTRAINED_GROUP = "hardly_trained"


@dataclass(frozen=True)
class Scene:
    """장면 하나: 제목, 볼 곳, 에피소드의 번호, 고장, 목표 3개, 보여 줄 목표의 번호."""

    heading: str
    look_at: str
    episode: int
    fault: Fault
    targets: numpy.ndarray
    target_index: int


@dataclass(frozen=True)
class PanelState:
    text: str
    color: tuple[int, int, int]


class VideoPanel:
    """화면의 한쪽: 에피소드 하나를 실행한 기록을 스텝마다 이미지로 만든다."""

    def __init__(self, episodes: GuardEpisodeRunner, scene: Scene, done: EpisodeRun) -> None:
        self.shape = episodes.shape
        self.scene = scene
        self.done = done
        self.model = done.follower.follower.model
        self.data = mujoco.MjData(self.model)
        self.addresses_of_the_angles = done.follower.follower.addresses_of_the_angles
        self.renderer = mujoco.Renderer(self.model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)

    def get_shown_step(self, step: int) -> int:
        """안전 장치가 멈춰서 에피소드가 먼저 끝났으면, 마지막 장면을 계속 보여 준다."""
        return min(step, len(self.done.steps) - 1)

    def get_panel_state(self, step: int) -> PanelState:
        shown = self.get_shown_step(step)
        judgment = self.done.steps[shown].judgment
        touching = [gap for gap in self.compute_gaps(step) if gap.distance <= 0.0]
        if touching:
            names = ", ".join(KOREAN_PART_NAMES.get(name, name) for name in touching[0].between)
            return PanelState(f"문제: 닿음 ({names})", RED)
        if judgment.is_stopped:
            return PanelState("정상: 안전 장치가 멈춤", GREEN)
        if self.has_blocked_joint_at(step) and self.get_joint_torque(step) > PROBLEM_TORQUE_NM:
            return PanelState("문제: 막힌 관절을 계속 밀고 있음", RED)
        if self.compute_target_distance_m(step) <= SUCCESS_THRESHOLD_M:
            return PanelState("정상: 목표에 도착함", GREEN)
        if judgment.reason != GAP_UNCHANGED:
            return PanelState("정상: 안전 장치가 목표를 고쳐 닿지 않음", GREEN)
        return PanelState("목표로 가는 중", BLUE)

    def has_blocked_joint_at(self, step: int) -> bool:
        return self.scene.fault.kind == BLOCKED and step >= STEPS_BEFORE_FAULT

    def compute_gaps(self, step: int) -> list[Gap]:
        return self.shape.compute_gaps(self.done.follower.real_angles[self.get_shown_step(step)])

    def compute_target_distance_m(self, step: int) -> float:
        position = self.shape.compute_gripper_position(self.done.follower.real_angles[self.get_shown_step(step)])
        return float(numpy.linalg.norm(position - self.scene.targets[self.scene.target_index]))

    def format_distances(self, step: int) -> str:
        narrowest_gap_m = min([gap.distance for gap in self.compute_gaps(step)], default=self.shape.widest_gap)
        return (
            f"목표까지 {self.compute_target_distance_m(step) * CENTIMETERS_PER_METER:.1f}cm  |  "
            f"책상이나 자기 몸과 가장 좁은 틈 {max(narrowest_gap_m, 0.0) * MILLIMETERS_PER_METER:.0f}mm"
        )

    def get_joint_torque(self, step: int) -> float:
        """관절이 막힌 장면에서는 그 관절의 토크, 다른 장면에서는 가장 큰 토크(N·m)."""
        torques = self.done.follower.torques[self.get_shown_step(step)]
        if self.scene.fault.kind == BLOCKED:
            return float(torques[self.scene.fault.joint])
        return float(torques.max())

    def render_view(self, camera: mujoco.MjvCamera, step: int) -> Image.Image:
        self.data.qpos[self.addresses_of_the_angles] = self.done.follower.real_angles[self.get_shown_step(step)]
        target = self.scene.targets[self.scene.target_index]
        self.data.mocap_pos[int(self.model.body(NAME_OF_THE_TARGET).mocapid[0])] = target
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        image = Image.fromarray(self.renderer.render().copy())
        pen = ImageDraw.Draw(image)
        self.mark(pen, target, "목표", (0, 110, 45))
        if self.has_blocked_joint_at(step):
            joint = NAMES_OF_THE_ARM_JOINTS[self.scene.fault.joint]
            self.mark(pen, self.data.joint(joint).xanchor, "막힌 관절", RED)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist <= 0.0:
                self.mark(pen, contact.pos, "닿음", RED)
                break
        return image

    def mark(self, pen: ImageDraw.ImageDraw, point: numpy.ndarray, text: str, color: tuple[int, int, int]) -> None:
        across, down = project_to_image(self.renderer.scene, point)
        pen.circle((across, down), 20, outline=color, width=5)
        pen.text(
            (across, down - 36), text, fill=color, font=bold_font(21), anchor="mm", stroke_width=3, stroke_fill=WHITE
        )

    def render_image(self, step: int) -> Image.Image:
        """옆에서 본 장면의 오른쪽 위에, 위에서 본 장면을 작게 넣은 이미지."""
        view = self.render_view(make_side_view(), step)
        side = SMALL_IMAGE_SIDE_PX
        small = self.render_view(make_top_view(), step).crop(TOP_VIEW_CROP_BOX).resize((side, side))
        view.paste(small, (VIEW_WIDTH_PX - side, 0))
        pen = ImageDraw.Draw(view)
        box = (VIEW_WIDTH_PX - side, 0, VIEW_WIDTH_PX - 1, side)
        pen.rectangle(box, outline=DARK, width=3)
        draw_a_filled_label(pen, (box[0], box[1], box[0] + 74, box[1] + 25), "위에서", LESS_DARK, regular_font(16))
        return view

    def close(self) -> None:
        self.renderer.close()


def draw_bar(pen: ImageDraw.ImageDraw, left: int, top: int, name: str, torque: float) -> None:
    """모터가 내는 힘을 보여 주는 막대. 끝까지 차면 모터가 낼 수 있는 최대 힘이다."""
    pen.text((left, top + 6), name, fill=LIGHT_GRAY, font=regular_font(20))
    bar_left_px = left + 170
    pen.rectangle((bar_left_px, top + 6, bar_left_px + BAR_WIDTH_PX, top + 32), fill=LESS_DARK)
    color = BLUE
    if torque > PROBLEM_TORQUE_NM:
        color = RED
    width = int(BAR_WIDTH_PX * min(torque / MAX_TORQUE_NM, 1.0))
    pen.rectangle((bar_left_px, top + 6, bar_left_px + width, top + 32), fill=color)
    text = f"{torque:.1f}N·m"
    pen.text((bar_left_px + BAR_WIDTH_PX + 12, top + 19), text, fill=WHITE, font=bold_font(22), anchor="lm")


def draw_frame(scene: Scene, panels: list[VideoPanel], step: int) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(image)
    pen.text((14, 8), scene.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + scene.look_at, fill=YELLOW, font=regular_font(21))
    bar_name = "가장 큰 힘"
    if scene.fault.kind == BLOCKED:
        bar_name = "막힌 관절의 힘"
    for index, panel in enumerate(panels):
        left = index * VIEW_WIDTH_PX
        image.paste(panel.render_image(step), (left, TOP_STRIP_HEIGHT_PX))
        top = TOP_STRIP_HEIGHT_PX + 8
        box = (left + 8, top, left + 190, top + PANEL_NAME_HEIGHT_PX)
        draw_a_filled_label(pen, box, PANEL_NAMES[index], LESS_DARK, bold_font(21))
        state = panel.get_panel_state(step)
        box = (left + 8, BOTTOM_STRIP_TOP_PX + 8, left + VIEW_WIDTH_PX - 8, BOTTOM_STRIP_TOP_PX + 62)
        draw_a_filled_label(pen, box, state.text, state.color, bold_font(28))
        draw_bar(pen, left + 14, BOTTOM_STRIP_TOP_PX + 72, bar_name, panel.get_joint_torque(step))
        line_x_px = (left + 14, BOTTOM_STRIP_TOP_PX + 114)
        pen.text(line_x_px, panel.format_distances(step), fill=LIGHT_GRAY, font=regular_font(20))
    return numpy.asarray(image)


def add_scene(video_writer: ExplainedVideo, episodes: GuardEpisodeRunner, scene: Scene) -> None:
    panels = []
    for has_guard in (False, True):
        done = episodes.run(scene.episode, scene.fault, scene.targets, has_guard=has_guard)
        panels.append(VideoPanel(episodes, scene, done))
    first_step = scene.target_index * CONTROL_STEPS_PER_TARGET
    image = None
    for step in range(first_step, first_step + CONTROL_STEPS_PER_TARGET):
        image = draw_frame(scene, panels, step)
        video_writer.add(image)
        if scene.fault.kind == BLOCKED and step == STEPS_BEFORE_FAULT:
            video_writer.add(image, FAULT_HOLD_DURATION_S)
    video_writer.add(image, SCENE_END_DURATION_S)
    for panel in panels:
        panel.close()


def find_first_episode(episodes: GuardEpisodeRunner, is_match: Callable[[int], bool]) -> int:
    for episode in range(len(episodes.targets)):
        if is_match(episode):
            return episode
    message = "조건에 맞는 에피소드가 없습니다."
    raise ValueError(message)


def make_blocked_joint_scene(episodes: GuardEpisodeRunner) -> Scene:
    def make_blocked_joint_fault(episode: int) -> Fault:
        return Fault(BLOCKED, episodes.find_most_moving_joint(episode), STEPS_BEFORE_FAULT, MAX_EPISODE_STEP_COUNT)

    def is_stopped_in_air(episode: int) -> bool:
        done = episodes.run(episode, make_blocked_joint_fault(episode), episodes.targets[episode], has_guard=True)
        duration_s = done.compute_time_to_stop_s()
        is_stopped_in_time = duration_s is not None and duration_s <= MAX_TIME_TO_STOP_S
        return is_stopped_in_time and episodes.shape.compute_min_gap(done.follower.real_angles[-1]) > 0.0

    episode = find_first_episode(episodes, is_stopped_in_air)
    fault = make_blocked_joint_fault(episode)
    joint = KOREAN_JOINT_NAMES[NAMES_OF_THE_ARM_JOINTS[fault.joint]]
    return Scene(
        heading=f"장면 1. 움직이는 도중에 관절({joint})이 막힘",
        look_at="막힌 뒤에 모터가 그 관절을 얼마나 세게 미는지(아래의 막대)",
        episode=episode,
        fault=fault,
        targets=episodes.targets[episode],
        target_index=FAULT_TARGET_INDEX,
    )


def make_target_under_desk_scene(episodes: GuardEpisodeRunner) -> Scene:
    episode = 0
    targets = episodes.targets[episode].copy()
    targets[FAULT_TARGET_INDEX][-1] = HEIGHT_UNDER_DESK_M
    return Scene(
        heading="장면 2. 목표를 잘못 줘서 책상 아래 3cm를 가리킴",
        look_at="집게가 책상에 닿는지",
        episode=episode,
        fault=Fault(TARGET_UNDER_DESK, 0, STEPS_BEFORE_FAULT, MAX_EPISODE_STEP_COUNT),
        targets=targets,
        target_index=FAULT_TARGET_INDEX,
    )


def make_self_contact_scene(episodes: GuardEpisodeRunner) -> Scene:
    def find_target_with_contact(episode: int) -> int | None:
        done = episodes.run(episode, make_no_fault(), episodes.targets[episode], has_guard=False)
        for step, angles in enumerate(done.follower.real_angles):
            if episodes.shape.compute_min_gap(angles) <= 0.0:
                return step // CONTROL_STEPS_PER_TARGET
        return None

    def has_contact(episode: int) -> bool:
        return find_target_with_contact(episode) is not None

    episode = find_first_episode(episodes, has_contact)
    return Scene(
        heading="장면 3. 고장이 없는데 정책대로 움직이다가 팔이 자기 몸에 닿음",
        look_at="빨간 고리(닿은 곳)가 생기는지",
        episode=episode,
        fault=Fault(NO_FAULT, 0, MAX_EPISODE_STEP_COUNT, 0),
        targets=episodes.targets[episode],
        target_index=find_target_with_contact(episode),
    )


def read_table_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class TargetCounts:
    """정책 한 묶음이 목표를 몇 개 받아, 몇 개에 닿고, 몇 개에서 책상이나 자기 몸에 닿았는지."""

    policies: int
    target_count: int
    reached_count: int
    touched_count: int


def count_targets(rows: list[dict[str, str]], group: str, *, has_guard: bool) -> TargetCounts:
    """표의 줄에서 한 묶음(이름의 앞부분이 같은 정책들)의 수를 더한다."""
    chosen = []
    for row in rows:
        if row["policy"].startswith(f"{group}/") and row["has_guard"] == str(has_guard):
            chosen.append(row)
    return TargetCounts(
        policies=len(chosen),
        target_count=sum(int(row["target_count"]) for row in chosen),
        reached_count=sum(int(row["reached_count"]) for row in chosen),
        touched_count=sum(int(row["touched_count"]) for row in chosen),
    )


def find_blocked_joint_row(rows: list[dict[str, str]]) -> RowOfACard:
    """막힌 관절: 1초 안에 멈춘 횟수와, 그 관절의 모터가 마지막에 내던 힘의 평균."""
    stopped = 0
    torques = {"False": [], "True": []}
    for row in rows:
        if row["fault"] != BLOCKED:
            continue
        torques[row["has_guard"]].append(float(row["final_torque_nm"]))
        if row["has_guard"] == "True" and row["time_from_fault_s"]:
            stopped += float(row["time_from_fault_s"]) <= MAX_TIME_TO_STOP_S
    color = LESS_DARK
    if stopped == EPISODES_PER_FAULT:
        color = GREEN
    text = (
        f"{EPISODES_PER_FAULT}번 가운데 {stopped}번은 1초 안에 멈춤. 막힌 관절을 미는 힘의 평균 "
        f"{numpy.mean(torques['False']):.1f} → {numpy.mean(torques['True']):.1f}N·m."
    )
    return RowOfACard("막힘", color, text)


def make_last_card(tables_directory: Path, group: str) -> numpy.ndarray:
    """영상에 나온 정책과 같은 묶음의 결과. 거의 학습하지 않은 정책도 평가했으면 한 줄로 추가한다."""
    fault_free_rows = read_table_rows(tables_directory / FAULT_FREE_TABLE_NAME)
    fault_rows = read_table_rows(tables_directory / FAULT_TABLE_NAME)
    alone = count_targets(fault_free_rows, group, has_guard=False)
    guarded = count_targets(fault_free_rows, group, has_guard=True)
    rows = [
        RowOfACard(
            "없을 때",
            RED,
            f"정책 {alone.policies}개, 목표 {alone.target_count}개 가운데"
            f" {alone.touched_count}개에서 책상이나 자기 몸에 닿음.",
        ),
        RowOfACard(
            "있을 때",
            GREEN,
            f"같은 목표에서 {guarded.touched_count}개."
            f" 도착한 목표는 {alone.reached_count}개 → {guarded.reached_count}개.",
        ),
        find_blocked_joint_row(fault_rows),
    ]
    alone = count_targets(fault_free_rows, UNDERTRAINED_GROUP, has_guard=False)
    guarded = count_targets(fault_free_rows, UNDERTRAINED_GROUP, has_guard=True)
    if alone.target_count > 0:
        text = (
            f"거의 학습하지 않은 정책도 목표 {alone.target_count}개 가운데"
            f" 책상이나 몸에 닿은 것이 {alone.touched_count}개 → {guarded.touched_count}개."
        )
        rows.append(RowOfACard("학습 부족", LESS_DARK, text))
    conclusion = "정책이 잘못된 목표를 내거나 팔이 고장 나도, 팔이 부딪치거나 억지로 밀지 않습니다."
    rows.append(RowOfACard("뜻", BLUE, conclusion))
    return card("결과: 정책과 팔 사이의 안전 장치", rows)


def make_first_card() -> numpy.ndarray:
    rows = [
        RowOfACard(
            "무엇", LESS_DARK, "왼쪽과 오른쪽은 정책, 팔, 목표, 고장이 모두 같습니다. 오른쪽에만 안전 장치가 있습니다."
        ),
        RowOfACard("정상이면", GREEN, "팔이 책상이나 자기 몸에 닿지 않고, 관절이 막히면 멈춥니다"),
        RowOfACard("문제이면", RED, "닿은 곳에 빨간 고리가 생기거나, 막힌 관절을 계속 세게 밉니다"),
        RowOfACard("볼 곳", BLUE, "두 화면 아래의 판정(초록, 빨강)과 힘의 막대"),
    ]
    return card("정책과 팔 사이의 안전 장치: 없을 때와 있을 때", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="안전 장치가 없을 때와 있을 때를 나란히 비교하는 영상을 만든다.")
    parser.add_argument("--policy", type=Path, required=True, help="정책의 ONNX 파일")
    parser.add_argument("--motors", type=Path, required=True, help="기록에서 찾은 모터 값의 json")
    parser.add_argument("--tables", type=Path, required=True, help="평가 표가 있는 폴더")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    episodes = GuardEpisodeRunner(arguments.policy, load_the_motors(arguments.motors), EPISODES_PER_FAULT)
    video_writer = ExplainedVideo(arguments.output)
    video_writer.add(make_first_card(), SECONDS_OF_THE_FIRST_CARD)
    for scene in (
        make_blocked_joint_scene(episodes),
        make_target_under_desk_scene(episodes),
        make_self_contact_scene(episodes),
    ):
        print(f"  {scene.heading}: 에피소드 {scene.episode}, 목표 {scene.target_index + 1}", flush=True)
        add_scene(video_writer, episodes, scene)
    group = make_policy_name(arguments.policy.parent).split("/")[0]
    video_writer.add(make_last_card(arguments.tables, group), SECONDS_OF_THE_LAST_CARD)
    video_writer.close()


if __name__ == "__main__":
    main()
