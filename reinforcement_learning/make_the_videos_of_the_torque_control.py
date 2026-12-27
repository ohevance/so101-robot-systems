"""토크 제어의 영상 둘을 만든다. 설명과 색의 규칙은 explained_video.py와 같다.

  torque_control_of_the_allex_arm.mp4        ALLEX 오른팔: 중력 보상, 강성, 벽에 닿기를 둘씩 나란히
  reach_policy_through_a_torque_controller.mp4  같은 정책, 강성 100분의 1: 중력 보상을 끈 것과 켠 것

실행: python make_the_videos_of_the_torque_control.py --allex-scene <allex_model/mjcf/scene.xml>
        --policy-folder <정책의 폴더> --output-folder <폴더>
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy
from allex_arm_by_torque import NAME_OF_THE_HAND, NAME_OF_THE_WALL, RightArmOfAllex, SettingsOfTheImpedance
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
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
from make_the_explained_videos_of_the_reach_policies import (
    OnePolicy,
    VideoToMake,
    first_card,
    play_one_episode,
    rows_of_the_last_card,
)
from measure_the_torque_control_of_the_allex_arm import DEPTH_IN_THE_WALL, DISTANCE_OF_THE_WALL, PUSH_IN_NEWTONS
from PIL import Image, ImageDraw
from replay_of_a_reach_policy import ReplayOfAPolicy, place_on_the_picture
from run_the_reach_policy_through_a_torque_controller import SettingsOfTheTorqueController, TorqueControllerOfTheArm

NAME_OF_THE_VIDEO_OF_THE_ARM = "torque_control_of_the_allex_arm.mp4"
NAME_OF_THE_VIDEO_OF_THE_POLICY = "reach_policy_through_a_torque_controller.mp4"
STEPS_PER_SECOND = 500
CENTIMETERS_PER_METER = 100.0
NEWTONS_OF_ONE_KILOGRAM = 9.81
WIDTH_OF_A_VIEW = 632
HEIGHT_OF_A_VIEW = 474
TOP_OF_THE_VIEWS = 126
SECONDS_TO_HOLD_THE_END = 3.0
SPEED_OF_THE_FALL = 0.5
SECONDS_OF_THE_FALL = 1.5
SECONDS_BEFORE_THE_PUSH = 0.5
SECONDS_OF_THE_PUSH = 3.0
SECONDS_AFTER_THE_PUSH = 2.0
SECONDS_TO_REACH_INTO_THE_WALL = 4.0
SECONDS_AT_THE_WALL = 2.0
LEAST_MOVEMENT_TO_CALL_IT_FALLING = 1.0
LENGTH_OF_AN_ARROW = 95


@dataclass(frozen=True)
class MomentOfTheArm:
    """한 순간의 관절 각도와, 화면에 적을 글과 색, 손을 미는 화살표를 그릴지."""

    angles: numpy.ndarray
    text: str
    color: tuple[int, int, int]
    is_pushed: bool = False


@dataclass(frozen=True)
class PartOfTheVideo:
    """둘을 나란히 놓는 한 부분: 설명과, 왼쪽과 오른쪽의 이름과 순간들."""

    heading: str
    rows: list[RowOfACard]
    look_at: str
    names: tuple[str, str]
    moments: tuple[list[MomentOfTheArm], list[MomentOfTheArm]]
    shows_the_wall: bool = False
    results: list[RowOfACard] = field(default_factory=list)


def distance_from_the_start(arm: RightArmOfAllex) -> float:
    moved = arm.place_of_the_hand() - arm.place_of_the_hand_at_the_start
    return float(numpy.linalg.norm(moved)) * CENTIMETERS_PER_METER


def moments_of_the_fall(scene: Path, gravity_share: float) -> list[MomentOfTheArm]:
    arm = RightArmOfAllex(scene)
    moments = []
    steps_of_a_frame = STEPS_PER_SECOND * SPEED_OF_THE_FALL / FRAMES_PER_SECOND
    for step in range(round(SECONDS_OF_THE_FALL * STEPS_PER_SECOND)):
        if step >= len(moments) * steps_of_a_frame:
            moved = distance_from_the_start(arm)
            text, color = f"정상: 버팀 ({moved:.1f}cm 움직임)", GREEN
            if moved > LEAST_MOVEMENT_TO_CALL_IT_FALLING:
                text, color = f"문제: 팔이 떨어짐 ({moved:.0f}cm)", RED
            moments.append(MomentOfTheArm(arm.data.qpos.copy(), text, color))
        arm.step(gravity_share * arm.torques_that_hold_the_gravity())
    return moments


def moments_of_the_push(scene: Path, stiffness: float) -> list[MomentOfTheArm]:
    arm = RightArmOfAllex(scene)
    settings = SettingsOfTheImpedance(stiffness)
    moments = []
    end_of_the_push = SECONDS_BEFORE_THE_PUSH + SECONDS_OF_THE_PUSH
    for step in range(round((end_of_the_push + SECONDS_AFTER_THE_PUSH) * STEPS_PER_SECOND)):
        seconds = step / STEPS_PER_SECOND
        is_pushed = SECONDS_BEFORE_THE_PUSH <= seconds < end_of_the_push
        if seconds >= len(moments) / FRAMES_PER_SECOND:
            moved = distance_from_the_start(arm)
            text = f"놓음: {moved:.1f}cm 떨어진 곳"
            if is_pushed:
                text = f"{PUSH_IN_NEWTONS:.0f}N으로 미는 중: {moved:.1f}cm 물러남"
            elif seconds < SECONDS_BEFORE_THE_PUSH:
                text = "밀기 전"
            moments.append(MomentOfTheArm(arm.data.qpos.copy(), text, BLUE, is_pushed))
        push = numpy.zeros(3)
        if is_pushed:
            push[0] = -PUSH_IN_NEWTONS
        arm.step(arm.torques_of_the_impedance(arm.place_of_the_hand_at_the_start, settings), push)
    return moments


def moments_at_the_wall(
    scene: Path, stiffness: float, word_when_it_pushes: str, color_when_it_pushes: tuple[int, int, int]
) -> list[MomentOfTheArm]:
    arm = RightArmOfAllex(scene, distance_of_a_wall_in_front_of_the_hand=DISTANCE_OF_THE_WALL)
    settings = SettingsOfTheImpedance(stiffness)
    target = arm.place_of_the_hand_at_the_start.copy()
    moments = []
    place_of_the_touch = None
    for step in range(round((SECONDS_TO_REACH_INTO_THE_WALL + SECONDS_AT_THE_WALL) * STEPS_PER_SECOND)):
        force = arm.force_on_the_wall()
        if force > 0.0 and place_of_the_touch is None:
            place_of_the_touch = float(arm.place_of_the_hand()[0])
        if place_of_the_touch is None or target[0] < place_of_the_touch + DEPTH_IN_THE_WALL:
            target[0] += DISTANCE_OF_THE_WALL / SECONDS_TO_REACH_INTO_THE_WALL / STEPS_PER_SECOND
        if step / STEPS_PER_SECOND >= len(moments) / FRAMES_PER_SECOND:
            text, color = "벽으로 가는 중", BLUE
            if force > 0.0:
                kilograms = force / NEWTONS_OF_ONE_KILOGRAM
                text = f"{word_when_it_pushes}: {force:.0f}N ({kilograms:.1f}kg의 무게)"
                color = color_when_it_pushes
            moments.append(MomentOfTheArm(arm.data.qpos.copy(), text, color))
        arm.step(arm.torques_of_the_impedance(target, settings))
    return moments


class PainterOfTheArm:
    """보이는 모양까지 모두 든 모델 하나로, 적어 둔 관절 각도의 장면을 그린다."""

    def __init__(self, scene: Path) -> None:
        arm = RightArmOfAllex(scene, distance_of_a_wall_in_front_of_the_hand=DISTANCE_OF_THE_WALL, with_the_looks=True)
        self.model = arm.model
        self.data = arm.data
        self.start = arm.place_of_the_hand_at_the_start
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.38, -0.2, 0.47)
        self.camera.distance = 1.35
        self.camera.azimuth = 100.0
        self.camera.elevation = -8.0

    def picture(self, moment: MomentOfTheArm, *, shows_the_wall: bool) -> Image.Image:
        opacity = 0.0
        if shows_the_wall:
            opacity = 0.6
        self.model.geom(NAME_OF_THE_WALL).rgba[3] = opacity
        self.data.qpos[:] = moment.angles
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        picture = Image.fromarray(self.renderer.render().copy())
        pen = ImageDraw.Draw(picture)
        start = place_on_the_picture(self.renderer.scene, self.start)
        hand = place_on_the_picture(self.renderer.scene, self.data.body(NAME_OF_THE_HAND).xpos)
        pen.circle(start, 15, outline=(120, 235, 150), width=4)
        pen.text((start[0], start[1] - 32), "처음 자리", fill=(120, 235, 150), font=bold_font(20), anchor="mm")
        pen.circle(hand, 7, fill=(240, 0, 170), outline=WHITE)
        if moment.is_pushed:
            across, down = hand
            pen.line([(across + LENGTH_OF_AN_ARROW + 20, down), (across + 30, down)], fill=YELLOW, width=9)
            pen.polygon([(across + 14, down), (across + 38, down - 14), (across + 38, down + 14)], fill=YELLOW)
            pen.text((across + 80, down + 28), "미는 힘", fill=YELLOW, font=bold_font(20), anchor="mm")
        return picture.resize((WIDTH_OF_A_VIEW, HEIGHT_OF_A_VIEW))


def frame_of_two(painter: PainterOfTheArm, part: PartOfTheVideo, number: int) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), part.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + part.look_at, fill=YELLOW, font=regular_font(21))
    for index, name in enumerate(part.names):
        left = 4 + index * (WIDTH_OF_THE_VIDEO // 2)
        moment = part.moments[index][number]
        pen.text((left + 8, 88), name, fill=WHITE, font=bold_font(24))
        picture.paste(painter.picture(moment, shows_the_wall=part.shows_the_wall), (left, TOP_OF_THE_VIEWS))
        top = TOP_OF_THE_VIEWS + HEIGHT_OF_A_VIEW + 14
        draw_a_filled_label(
            pen, (left, top, left + WIDTH_OF_A_VIEW, top + 60), moment.text, moment.color, bold_font(29)
        )
    note = "초록 고리는 손의 처음 자리, 분홍 점은 지금 자리입니다. 오른팔만 움직이고 나머지는 고정했습니다."
    pen.text((14, HEIGHT_OF_THE_VIDEO - 32), note, fill=LIGHT_GRAY, font=regular_font(18))
    return numpy.asarray(picture)


def parts_of_the_arm(scene: Path) -> list[PartOfTheVideo]:
    fall = (moments_of_the_fall(scene, 0.0), moments_of_the_fall(scene, 1.0))
    push = (moments_of_the_push(scene, 200.0), moments_of_the_push(scene, 2000.0))
    wall = (
        moments_at_the_wall(scene, 5000.0, "세게 누름", RED),
        moments_at_the_wall(scene, 200.0, "부드럽게 닿음", GREEN),
    )
    return [
        PartOfTheVideo(
            "1. 중력 보상: 팔의 무게를 토크로 받치기",
            [
                RowOfACard("무엇", LESS_DARK, "모터에 토크만 겁니다. 오른쪽은 팔의 무게만큼의 토크를 계산해 겁니다."),
                RowOfACard("정상이면", GREEN, "아무것도 붙잡지 않아도 팔이 그 자리에 떠 있음"),
                RowOfACard("문제이면", RED, "팔이 제 무게로 떨어짐"),
            ],
            "왼쪽은 떨어지고 오른쪽은 떠 있음 (절반 빠르기)",
            ("중력 보상 끔", "중력 보상 켬"),
            fall,
        ),
        PartOfTheVideo(
            "2. 임피던스 제어: 손에 가상의 용수철 달기",
            [
                RowOfACard("무엇", LESS_DARK, "손을 뒤로 20N(약 2kg의 무게)으로 밀었다가 놓습니다."),
                RowOfACard("정상이면", GREEN, "약한 용수철은 많이, 강한 용수철은 조금 물러났다가 돌아옴. 둘 다 정상"),
                RowOfACard("볼 곳", BLUE, "덜 돌아온 거리는 모델에 든 관절 마찰(1Nm) 때문입니다."),
            ],
            "같은 힘에 물러나는 거리의 차이",
            ("약한 용수철 (200N/m)", "강한 용수철 (2,000N/m)"),
            push,
        ),
        PartOfTheVideo(
            "3. 벽에 닿기: 왜 부드러운 제어가 필요한가",
            [
                RowOfACard("무엇", LESS_DARK, "둘 다 벽 속 3cm를 목표로 받습니다. 목표가 틀렸을 때의 일입니다."),
                RowOfACard("정상이면", GREEN, "벽에 닿아도 약하게만 누름"),
                RowOfACard("문제이면", RED, "목표로 가려고 벽을 세게 누름. 사람이나 물건이면 다침"),
            ],
            "아래에 적힌 벽을 누르는 힘",
            ("딱딱한 제어 (5,000N/m)", "부드러운 제어 (200N/m)"),
            wall,
            shows_the_wall=True,
        ),
    ]


def make_the_video_of_the_arm(scene: Path, folder: Path) -> None:
    parts = parts_of_the_arm(scene)
    painter = PainterOfTheArm(scene)
    film = ExplainedVideo(folder / NAME_OF_THE_VIDEO_OF_THE_ARM)
    rows = []
    for part in parts:
        film.add(card(part.heading, part.rows), SECONDS_OF_THE_FIRST_CARD)
        for number in range(len(part.moments[0])):
            picture = frame_of_two(painter, part, number)
            film.add(picture)
        film.add(picture, SECONDS_TO_HOLD_THE_END)
        for name, moments in zip(part.names, part.moments, strict=True):
            text = moments[-1].text
            if moments[-1].is_pushed or "놓음" in text:
                text = moments[round((SECONDS_BEFORE_THE_PUSH + SECONDS_OF_THE_PUSH) * FRAMES_PER_SECOND) - 1].text
            rows.append(RowOfACard("결과", moments[-1].color, f"{name}: {text}"))
            print(f"  {part.heading} | {name} | {text} | 끝: {moments[-1].text}")
    film.add(card("결과: ALLEX 오른팔의 토크 제어(MuJoCo)", rows), SECONDS_OF_THE_LAST_CARD)
    film.close()


class ReplayThroughATorqueController(ReplayOfAPolicy):
    """정책과 모터 사이에 토크 제어기를 끼운 다시 돌리기. 스텝을 돌리는 동안만 MuJoCo에 제어기를 걸어 둔다."""

    def __init__(self, folder_of_the_policy: Path, settings: SettingsOfTheTorqueController) -> None:
        super().__init__(folder_of_the_policy)
        angles_at_the_start = self.environment.data.qpos.copy()
        self.controller = TorqueControllerOfTheArm(self.environment, settings)
        self.controller.targets[:] = angles_at_the_start[self.controller.addresses_of_the_angles]

    def step(self) -> None:
        mujoco.set_mjcb_control(self.controller)
        super().step()
        mujoco.set_mjcb_control(None)


def make_the_video_of_the_policy(folder_of_the_policy: Path, folder: Path) -> None:
    video = VideoToMake(
        file=NAME_OF_THE_VIDEO_OF_THE_POLICY,
        heading="같은 정책, 힘을 뺀 팔: 중력 보상의 효과",
        what="정책은 같고, 모터의 강성만 100분의 1로 낮췄습니다. 오른쪽은 여기에 중력 보상을 켰습니다.",
        normal="힘을 뺐는데도 손끝이 초록 고리(목표) 안에 들어감",
        problem="팔이 제 무게로 처져 고리에 못 들어감",
        look_at="왼쪽은 손끝이 목표 아래로 처짐",
        conclusion="힘을 뺀 팔로도 정책이 일하려면 하위 제어기가 중력을 받쳐야 합니다. 정책은 그대로입니다.",
        episodes=[0],
        policies=[OnePolicy("중력 보상 끔", ""), OnePolicy("중력 보상 켬", "")],
    )
    soft = SettingsOfTheTorqueController("soft", share_of_the_stiffness=0.01)
    soft_with_gravity = SettingsOfTheTorqueController("soft", share_of_the_stiffness=0.01, holds_the_gravity=True)
    replays = [
        ReplayThroughATorqueController(folder_of_the_policy, soft),
        ReplayThroughATorqueController(folder_of_the_policy, soft_with_gravity),
    ]
    film = ExplainedVideo(folder / video.file)
    film.add(first_card(video), SECONDS_OF_THE_FIRST_CARD)
    play_one_episode(film, video, 0, replays)
    results = [replay.results for replay in replays]
    film.add(card("결과: " + video.heading, rows_of_the_last_card(video, results)), SECONDS_OF_THE_LAST_CARD)
    film.close()
    for replay in replays:
        print("  끝의 거리(cm)", [round(result.distance_in_centimeters, 2) for result in replay.results])


def main() -> None:
    parser = argparse.ArgumentParser(description="토크 제어의 영상 둘을 만든다.")
    parser.add_argument("--allex-scene", type=Path, required=True)
    parser.add_argument("--policy-folder", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    make_the_video_of_the_policy(arguments.policy_folder, arguments.output_folder)
    make_the_video_of_the_arm(arguments.allex_scene, arguments.output_folder)


if __name__ == "__main__":
    main()
