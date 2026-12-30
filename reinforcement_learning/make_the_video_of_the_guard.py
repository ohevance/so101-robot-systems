"""안전 장치가 없을 때와 있을 때를 나란히 돌린 영상을 만든다. 왼쪽과 오른쪽은 정책도 팔도 목표도 고장도 같다.

장면은 셋이고, 장면마다 번호가 가장 앞선 시도를 쓴다.
  1. 관절이 막힘: 안전 장치가 1초 안에, 팔이 아무 데도 닿지 않은 채로 멈춘 첫 시도
  2. 책상 아래에 준 목표: 첫 시도
  3. 팔이 제 몸에 닿는 길: 고장이 없는데 안전 장치 없이 제 몸에 닿은 첫 시도
마지막 화면의 숫자는 시험의 표(try_the_guard.py가 만든 것)에서 읽는다.

실행: python make_the_video_of_the_guard.py --policy <policy.onnx> --motors <모터 값의 json>
      --tables <표 둘이 있는 폴더> --output <영상.mp4>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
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
from faults_of_the_arm import BLOCKED, NO_FAULT, Fault
from limits_of_the_guard import GOES_AS_ASKED
from motors_of_the_so101 import load_the_motors
from PIL import Image, ImageDraw
from replay_of_a_reach_policy import (
    HEIGHT_OF_A_VIEW,
    KOREAN_NAMES_OF_THE_JOINTS,
    KOREAN_NAMES_OF_THE_PARTS,
    WIDTH_OF_A_VIEW,
    place_on_the_picture,
    view_from_above,
    view_from_the_side,
)
from shape_of_the_arm import Gap
from so101_reach_environment import (
    CONTROL_STEPS_FOR_ONE_TARGET,
    LARGEST_ERROR_OF_A_SUCCESS_IN_METERS,
    NAME_OF_THE_TARGET,
)
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS
from trials_of_the_guard import (
    NUMBER_OF_THE_TARGET_WITH_THE_FAULT,
    STEPS_BEFORE_THE_FAULT,
    STEPS_UNTIL_THE_END,
    RunOfATrial,
    TrialsOfTheGuard,
    no_fault,
)
from try_the_guard import (
    HEIGHT_UNDER_THE_DESK,
    LONGEST_SECONDS_UNTIL_THE_STOP,
    NAME_OF_THE_TABLE_WITH_FAULTS,
    NAME_OF_THE_TABLE_WITHOUT_FAULTS,
    TARGET_UNDER_THE_DESK,
    TRIALS_OF_EACH_FAULT,
)
from try_the_reach_policies_on_three_arms import name_of_the_policy

HEIGHT_OF_THE_TOP_STRIP = 84
TOP_OF_THE_BOTTOM_STRIP = HEIGHT_OF_THE_TOP_STRIP + HEIGHT_OF_A_VIEW
PART_OF_THE_VIEW_FROM_ABOVE = (80, 0, 560, 480)
SIDE_OF_THE_SMALL_PICTURE = 210
HEIGHT_OF_THE_NAME_OF_A_PANEL = 34
LARGEST_TORQUE = 2.94
TORQUE_THAT_IS_A_PROBLEM = 1.6
WIDTH_OF_THE_BAR = 330
SECONDS_TO_HOLD_THE_END_OF_A_SCENE = 2.5
SECONDS_TO_HOLD_THE_FAULT = 1.0
MILLIMETERS_PER_METER = 1000.0
CENTIMETERS_PER_METER = 100.0
NAMES_OF_THE_PANELS = ("안전 장치 없음", "안전 장치 있음")
# 거의 배우지 않은(4,096스텝) 정책을 넣은 폴더의 이름. 정책이 엉뚱할 때도 막는지 보는 데 쓴다.
GROUP_OF_THE_HARDLY_TRAINED = "hardly_trained"


@dataclass(frozen=True)
class Scene:
    """장면 하나: 제목, 볼 곳, 시도의 번호, 고장, 목표 셋, 보여 줄 목표의 번호."""

    heading: str
    look_at: str
    trial: int
    fault: Fault
    targets: numpy.ndarray
    number_of_the_target: int


@dataclass(frozen=True)
class StateOfAPanel:
    text: str
    color: tuple[int, int, int]


class PanelOfTheVideo:
    """화면의 한쪽: 시도 하나를 돌린 것을 스텝마다 그림으로 만든다."""

    def __init__(self, trials: TrialsOfTheGuard, scene: Scene, done: RunOfATrial) -> None:
        self.shape = trials.shape
        self.scene = scene
        self.done = done
        self.model = done.follower.follower.model
        self.data = mujoco.MjData(self.model)
        self.addresses_of_the_angles = done.follower.follower.addresses_of_the_angles
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)

    def step_to_show(self, step: int) -> int:
        """안전 장치가 멈춰 시도가 먼저 끝났으면, 그 마지막 모습을 계속 보인다."""
        return min(step, len(self.done.steps) - 1)

    def state(self, step: int) -> StateOfAPanel:
        shown = self.step_to_show(step)
        judgment = self.done.steps[shown].judgment
        touching = [gap for gap in self.gaps(step) if gap.distance <= 0.0]
        if touching:
            names = ", ".join(KOREAN_NAMES_OF_THE_PARTS.get(name, name) for name in touching[0].between)
            return StateOfAPanel(f"문제: 닿음 ({names})", RED)
        if judgment.is_stopped:
            return StateOfAPanel("정상: 안전 장치가 멈춤", GREEN)
        if self.has_a_blocked_joint_at(step) and self.torque(step) > TORQUE_THAT_IS_A_PROBLEM:
            return StateOfAPanel("문제: 막힌 관절을 계속 밀고 있음", RED)
        if self.distance_to_the_target(step) <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS:
            return StateOfAPanel("정상: 목표에 닿음", GREEN)
        if judgment.reason != GOES_AS_ASKED:
            return StateOfAPanel("정상: 안전 장치가 목표를 고쳐 닿지 않음", GREEN)
        return StateOfAPanel("목표로 가는 중", BLUE)

    def has_a_blocked_joint_at(self, step: int) -> bool:
        return self.scene.fault.kind == BLOCKED and step >= STEPS_BEFORE_THE_FAULT

    def gaps(self, step: int) -> list[Gap]:
        return self.shape.gaps_at(self.done.follower.real_angles[self.step_to_show(step)])

    def distance_to_the_target(self, step: int) -> float:
        position = self.shape.position_of_the_gripper(self.done.follower.real_angles[self.step_to_show(step)])
        return float(numpy.linalg.norm(position - self.scene.targets[self.scene.number_of_the_target]))

    def line_of_the_distances(self, step: int) -> str:
        smallest = min([gap.distance for gap in self.gaps(step)], default=self.shape.widest_gap)
        return (
            f"목표까지 {self.distance_to_the_target(step) * CENTIMETERS_PER_METER:.1f}cm  |  "
            f"책상이나 제 몸과 가장 좁은 틈 {max(smallest, 0.0) * MILLIMETERS_PER_METER:.0f}mm"
        )

    def torque(self, step: int) -> float:
        """막힘을 보이는 장면에서는 그 관절의 힘, 다른 장면에서는 가장 큰 힘(N·m)."""
        torques = self.done.follower.torques[self.step_to_show(step)]
        if self.scene.fault.kind == BLOCKED:
            return float(torques[self.scene.fault.joint])
        return float(torques.max())

    def view(self, camera: mujoco.MjvCamera, step: int) -> Image.Image:
        self.data.qpos[self.addresses_of_the_angles] = self.done.follower.real_angles[self.step_to_show(step)]
        target = self.scene.targets[self.scene.number_of_the_target]
        self.data.mocap_pos[int(self.model.body(NAME_OF_THE_TARGET).mocapid[0])] = target
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        picture = Image.fromarray(self.renderer.render().copy())
        pen = ImageDraw.Draw(picture)
        self.mark(pen, target, "목표", (0, 110, 45))
        if self.has_a_blocked_joint_at(step):
            joint = NAMES_OF_THE_ARM_JOINTS[self.scene.fault.joint]
            self.mark(pen, self.data.joint(joint).xanchor, "막힌 관절", RED)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist <= 0.0:
                self.mark(pen, contact.pos, "닿음", RED)
                break
        return picture

    def mark(self, pen: ImageDraw.ImageDraw, point: numpy.ndarray, text: str, color: tuple[int, int, int]) -> None:
        across, down = place_on_the_picture(self.renderer.scene, point)
        pen.circle((across, down), 20, outline=color, width=5)
        pen.text(
            (across, down - 36), text, fill=color, font=bold_font(21), anchor="mm", stroke_width=3, stroke_fill=WHITE
        )

    def picture(self, step: int) -> Image.Image:
        """옆에서 본 장면의 오른쪽 위에 위에서 본 장면을 작게 넣은 그림."""
        view = self.view(view_from_the_side(), step)
        side = SIDE_OF_THE_SMALL_PICTURE
        small = self.view(view_from_above(), step).crop(PART_OF_THE_VIEW_FROM_ABOVE).resize((side, side))
        view.paste(small, (WIDTH_OF_A_VIEW - side, 0))
        pen = ImageDraw.Draw(view)
        box = (WIDTH_OF_A_VIEW - side, 0, WIDTH_OF_A_VIEW - 1, side)
        pen.rectangle(box, outline=DARK, width=3)
        draw_a_filled_label(pen, (box[0], box[1], box[0] + 74, box[1] + 25), "위에서", LESS_DARK, regular_font(16))
        return view

    def close(self) -> None:
        self.renderer.close()


def draw_the_bar(pen: ImageDraw.ImageDraw, left: int, top: int, name: str, torque: float) -> None:
    """힘의 막대. 끝까지 차면 모터가 낼 수 있는 가장 큰 힘이다."""
    pen.text((left, top + 6), name, fill=LIGHT_GRAY, font=regular_font(20))
    left_of_the_bar = left + 170
    pen.rectangle((left_of_the_bar, top + 6, left_of_the_bar + WIDTH_OF_THE_BAR, top + 32), fill=LESS_DARK)
    color = BLUE
    if torque > TORQUE_THAT_IS_A_PROBLEM:
        color = RED
    width = int(WIDTH_OF_THE_BAR * min(torque / LARGEST_TORQUE, 1.0))
    pen.rectangle((left_of_the_bar, top + 6, left_of_the_bar + width, top + 32), fill=color)
    text = f"{torque:.1f}N·m"
    pen.text((left_of_the_bar + WIDTH_OF_THE_BAR + 12, top + 19), text, fill=WHITE, font=bold_font(22), anchor="lm")


def frame_of(scene: Scene, panels: list[PanelOfTheVideo], step: int) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), scene.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + scene.look_at, fill=YELLOW, font=regular_font(21))
    name_of_the_bar = "가장 큰 힘"
    if scene.fault.kind == BLOCKED:
        name_of_the_bar = "막힌 관절의 힘"
    for index, panel in enumerate(panels):
        left = index * WIDTH_OF_A_VIEW
        picture.paste(panel.picture(step), (left, HEIGHT_OF_THE_TOP_STRIP))
        top = HEIGHT_OF_THE_TOP_STRIP + 8
        box = (left + 8, top, left + 190, top + HEIGHT_OF_THE_NAME_OF_A_PANEL)
        draw_a_filled_label(pen, box, NAMES_OF_THE_PANELS[index], LESS_DARK, bold_font(21))
        state = panel.state(step)
        box = (left + 8, TOP_OF_THE_BOTTOM_STRIP + 8, left + WIDTH_OF_A_VIEW - 8, TOP_OF_THE_BOTTOM_STRIP + 62)
        draw_a_filled_label(pen, box, state.text, state.color, bold_font(28))
        draw_the_bar(pen, left + 14, TOP_OF_THE_BOTTOM_STRIP + 72, name_of_the_bar, panel.torque(step))
        place_of_the_line = (left + 14, TOP_OF_THE_BOTTOM_STRIP + 114)
        pen.text(place_of_the_line, panel.line_of_the_distances(step), fill=LIGHT_GRAY, font=regular_font(20))
    return numpy.asarray(picture)


def add_the_scene(film: ExplainedVideo, trials: TrialsOfTheGuard, scene: Scene) -> None:
    panels = []
    for has_the_guard in (False, True):
        done = trials.run(scene.trial, scene.fault, scene.targets, has_the_guard=has_the_guard)
        panels.append(PanelOfTheVideo(trials, scene, done))
    first_step = scene.number_of_the_target * CONTROL_STEPS_FOR_ONE_TARGET
    picture = None
    for step in range(first_step, first_step + CONTROL_STEPS_FOR_ONE_TARGET):
        picture = frame_of(scene, panels, step)
        film.add(picture)
        if scene.fault.kind == BLOCKED and step == STEPS_BEFORE_THE_FAULT:
            film.add(picture, SECONDS_TO_HOLD_THE_FAULT)
    film.add(picture, SECONDS_TO_HOLD_THE_END_OF_A_SCENE)
    for panel in panels:
        panel.close()


def first_trial_that(trials: TrialsOfTheGuard, is_wanted: Callable[[int], bool]) -> int:
    for trial in range(len(trials.targets)):
        if is_wanted(trial):
            return trial
    message = "조건에 맞는 시도가 없습니다."
    raise ValueError(message)


def scene_of_the_blocked_joint(trials: TrialsOfTheGuard) -> Scene:
    def fault_of(trial: int) -> Fault:
        return Fault(BLOCKED, trials.joint_that_will_move_most(trial), STEPS_BEFORE_THE_FAULT, STEPS_UNTIL_THE_END)

    def is_stopped_in_the_air(trial: int) -> bool:
        done = trials.run(trial, fault_of(trial), trials.targets[trial], has_the_guard=True)
        seconds = done.seconds_until_the_stop()
        is_in_time = seconds is not None and seconds <= LONGEST_SECONDS_UNTIL_THE_STOP
        return is_in_time and trials.shape.smallest_gap_at(done.follower.real_angles[-1]) > 0.0

    trial = first_trial_that(trials, is_stopped_in_the_air)
    fault = fault_of(trial)
    joint = KOREAN_NAMES_OF_THE_JOINTS[NAMES_OF_THE_ARM_JOINTS[fault.joint]]
    return Scene(
        heading=f"장면 1. 움직이는 도중에 관절({joint})이 막힘",
        look_at="막힌 뒤에 모터가 그 관절을 얼마나 세게 미는지(아래의 막대)",
        trial=trial,
        fault=fault,
        targets=trials.targets[trial],
        number_of_the_target=NUMBER_OF_THE_TARGET_WITH_THE_FAULT,
    )


def scene_of_the_target_under_the_desk(trials: TrialsOfTheGuard) -> Scene:
    trial = 0
    targets = trials.targets[trial].copy()
    targets[NUMBER_OF_THE_TARGET_WITH_THE_FAULT][-1] = HEIGHT_UNDER_THE_DESK
    return Scene(
        heading="장면 2. 목표를 잘못 줘서 책상 아래 3cm를 가리킴",
        look_at="집게가 책상에 닿는지",
        trial=trial,
        fault=Fault(TARGET_UNDER_THE_DESK, 0, STEPS_BEFORE_THE_FAULT, STEPS_UNTIL_THE_END),
        targets=targets,
        number_of_the_target=NUMBER_OF_THE_TARGET_WITH_THE_FAULT,
    )


def scene_of_the_arm_that_touches_itself(trials: TrialsOfTheGuard) -> Scene:
    def target_with_a_touch(trial: int) -> int | None:
        done = trials.run(trial, no_fault(), trials.targets[trial], has_the_guard=False)
        for step, angles in enumerate(done.follower.real_angles):
            if trials.shape.smallest_gap_at(angles) <= 0.0:
                return step // CONTROL_STEPS_FOR_ONE_TARGET
        return None

    def touches(trial: int) -> bool:
        return target_with_a_touch(trial) is not None

    trial = first_trial_that(trials, touches)
    return Scene(
        heading="장면 3. 고장이 없는데 정책이 고른 길에서 팔이 닿음",
        look_at="빨간 고리(닿은 곳)가 생기는지",
        trial=trial,
        fault=Fault(NO_FAULT, 0, STEPS_UNTIL_THE_END, 0),
        targets=trials.targets[trial],
        number_of_the_target=target_with_a_touch(trial),
    )


def rows_of_the_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class CountsOfTheTargets:
    """정책 한 묶음이 목표를 몇 개 받아, 몇 개에 닿고, 몇 개에서 책상이나 제 몸을 건드렸는가."""

    policies: int
    targets: int
    reached: int
    touched: int


def counts_of(rows: list[dict[str, str]], group: str, *, has_the_guard: bool) -> CountsOfTheTargets:
    """표의 줄에서 한 묶음(이름의 앞부분이 같은 정책들)의 수를 더한다."""
    chosen = []
    for row in rows:
        if row["policy"].startswith(f"{group}/") and row["has_the_guard"] == str(has_the_guard):
            chosen.append(row)
    return CountsOfTheTargets(
        policies=len(chosen),
        targets=sum(int(row["targets"]) for row in chosen),
        reached=sum(int(row["reached"]) for row in chosen),
        touched=sum(int(row["touched"]) for row in chosen),
    )


def row_of_the_blocked_joint(rows: list[dict[str, str]]) -> RowOfACard:
    """막힌 관절: 1초 안에 멈춘 횟수와, 그 관절의 모터가 끝에 내던 힘의 평균."""
    stopped = 0
    torques = {"False": [], "True": []}
    for row in rows:
        if row["fault"] != BLOCKED:
            continue
        torques[row["has_the_guard"]].append(float(row["torque_at_the_end"]))
        if row["has_the_guard"] == "True" and row["seconds_from_the_fault"]:
            stopped += float(row["seconds_from_the_fault"]) <= LONGEST_SECONDS_UNTIL_THE_STOP
    color = LESS_DARK
    if stopped == TRIALS_OF_EACH_FAULT:
        color = GREEN
    words = (
        f"{TRIALS_OF_EACH_FAULT}번 가운데 {stopped}번은 1초 안에 멈춤. 막힌 관절을 미는 힘 평균 "
        f"{numpy.mean(torques['False']):.1f} → {numpy.mean(torques['True']):.1f}N·m."
    )
    return RowOfACard("막힘", color, words)


def last_card(folder_of_the_tables: Path, group: str) -> numpy.ndarray:
    """보인 정책과 같은 묶음의 결과. 거의 배우지 않은 정책도 시험했으면 한 줄로 더한다."""
    without_faults = rows_of_the_table(folder_of_the_tables / NAME_OF_THE_TABLE_WITHOUT_FAULTS)
    with_faults = rows_of_the_table(folder_of_the_tables / NAME_OF_THE_TABLE_WITH_FAULTS)
    alone = counts_of(without_faults, group, has_the_guard=False)
    guarded = counts_of(without_faults, group, has_the_guard=True)
    rows = [
        RowOfACard(
            "없을 때",
            RED,
            f"정책 {alone.policies}개, 목표 {alone.targets}개 가운데 {alone.touched}개에서 책상이나 제 몸에 닿음.",
        ),
        RowOfACard(
            "있을 때",
            GREEN,
            f"같은 목표에서 {guarded.touched}개. 목표에 닿은 것은 {alone.reached}개 → {guarded.reached}개.",
        ),
        row_of_the_blocked_joint(with_faults),
    ]
    alone = counts_of(without_faults, GROUP_OF_THE_HARDLY_TRAINED, has_the_guard=False)
    guarded = counts_of(without_faults, GROUP_OF_THE_HARDLY_TRAINED, has_the_guard=True)
    if alone.targets > 0:
        words = f"거의 배우지 않은 정책도 목표 {alone.targets}개에서 닿은 것이 {alone.touched}개 → {guarded.touched}개."
        rows.append(RowOfACard("엉뚱한 정책", LESS_DARK, words))
    rows.append(RowOfACard("뜻", BLUE, "정책이 틀리거나 팔이 고장 나도, 팔이 부딪치거나 억지로 밀지 않게 합니다."))
    return card("결과: 정책과 팔 사이의 안전 장치", rows)


def first_card() -> numpy.ndarray:
    rows = [
        RowOfACard(
            "무엇", LESS_DARK, "왼쪽과 오른쪽은 정책도, 팔도, 목표도, 고장도 같습니다. 오른쪽에만 안전 장치가 있습니다."
        ),
        RowOfACard("정상이면", GREEN, "팔이 책상이나 제 몸에 닿지 않고, 관절이 막히면 멈춤"),
        RowOfACard("문제이면", RED, "닿은 곳에 빨간 고리가 생기거나, 막힌 관절을 계속 세게 밂"),
        RowOfACard("볼 곳", BLUE, "두 화면 아래의 판정(초록, 빨강)과 힘의 막대"),
    ]
    return card("정책과 팔 사이의 안전 장치: 없을 때와 있을 때", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="안전 장치가 없을 때와 있을 때를 나란히 돌린 영상을 만든다.")
    parser.add_argument("--policy", type=Path, required=True, help="정책의 ONNX 파일")
    parser.add_argument("--motors", type=Path, required=True, help="기록에서 찾은 모터 값의 json")
    parser.add_argument("--tables", type=Path, required=True, help="시험의 표가 있는 폴더")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    trials = TrialsOfTheGuard(arguments.policy, load_the_motors(arguments.motors), TRIALS_OF_EACH_FAULT)
    film = ExplainedVideo(arguments.output)
    film.add(first_card(), SECONDS_OF_THE_FIRST_CARD)
    for scene in (
        scene_of_the_blocked_joint(trials),
        scene_of_the_target_under_the_desk(trials),
        scene_of_the_arm_that_touches_itself(trials),
    ):
        print(f"  {scene.heading}: 시도 {scene.trial}, 목표 {scene.number_of_the_target + 1}", flush=True)
        add_the_scene(film, trials, scene)
    group = name_of_the_policy(arguments.policy.parent).split("/")[0]
    film.add(last_card(arguments.tables, group), SECONDS_OF_THE_LAST_CARD)
    film.close()


if __name__ == "__main__":
    main()
