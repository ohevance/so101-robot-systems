"""토크 제어의 영상 2개를 만든다. 설명과 색의 규칙은 explained_video.py와 같다.

  torque_control_of_the_allex_arm.mp4           ALLEX 오른팔: 중력 보상, 강성, 벽에 닿기를 2개씩 나란히 보여 준다
  reach_policy_through_a_torque_controller.mp4  같은 정책, 강성 100분의 1: 중력 보상을 끈 것과 켠 것을 나란히 보여
  준다

실행: python render_torque_control_videos.py --allex-scene <allex_model/mjcf/scene.xml>
        --policy-directory <정책의 폴더> --output-directory <폴더>
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy
from allex_torque_control import HAND_BODY_NAME, WALL_NAME, AllexRightArm, ImpedanceSettings
from evaluate_reach_policy_with_torque_controller import ArmTorqueController, TorqueControllerSettings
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
from measure_allex_torque_control import PUSH_FORCE_N, TARGET_DEPTH_IN_WALL_M, WALL_DISTANCE_M
from PIL import Image, ImageDraw
from replay_of_a_reach_policy import ReplayOfAPolicy, place_on_the_picture

ARM_VIDEO_NAME = "torque_control_of_the_allex_arm.mp4"
POLICY_VIDEO_NAME = "reach_policy_through_a_torque_controller.mp4"
STEPS_PER_SECOND = 500
CENTIMETERS_PER_METER = 100.0
NEWTONS_PER_KILOGRAM = 9.81
VIEW_WIDTH_PX = 632
VIEW_HEIGHT_PX = 474
VIEW_TOP_PX = 126
LAST_FRAME_DURATION_S = 3.0
FALL_PLAYBACK_SPEED = 0.5
FALL_DURATION_S = 1.5
DURATION_BEFORE_PUSH_S = 0.5
PUSH_DURATION_S = 3.0
DURATION_AFTER_PUSH_S = 2.0
WALL_APPROACH_DURATION_S = 4.0
WALL_CONTACT_DURATION_S = 2.0
FALLING_THRESHOLD_CM = 1.0
ARROW_LENGTH_PX = 95


@dataclass(frozen=True)
class ArmFrame:
    """한 프레임의 관절 각도와, 화면에 쓸 글과 색, 손을 미는 화살표를 그릴지 여부."""

    joint_positions: numpy.ndarray
    text: str
    color: tuple[int, int, int]
    is_pushed: bool = False


@dataclass(frozen=True)
class VideoSection:
    """2개를 나란히 보여 주는 한 부분: 설명, 왼쪽과 오른쪽의 이름, 프레임들."""

    heading: str
    first_card_rows: list[RowOfACard]
    focus: str
    view_names: tuple[str, str]
    arm_frames: tuple[list[ArmFrame], list[ArmFrame]]
    is_wall_visible: bool = False
    last_card_rows: list[RowOfACard] = field(default_factory=list)


def compute_distance_from_start_cm(arm: AllexRightArm) -> float:
    movement_cm = arm.get_hand_position() - arm.initial_hand_position
    return float(numpy.linalg.norm(movement_cm)) * CENTIMETERS_PER_METER


def record_fall(scene: Path, gravity_compensation_ratio: float) -> list[ArmFrame]:
    arm = AllexRightArm(scene)
    arm_frames = []
    steps_per_frame = STEPS_PER_SECOND * FALL_PLAYBACK_SPEED / FRAMES_PER_SECOND
    for step_index in range(round(FALL_DURATION_S * STEPS_PER_SECOND)):
        if step_index >= len(arm_frames) * steps_per_frame:
            movement_cm = compute_distance_from_start_cm(arm)
            text, color = f"정상: 버팀 ({movement_cm:.1f}cm 움직임)", GREEN
            if movement_cm > FALLING_THRESHOLD_CM:
                text, color = f"문제: 팔이 떨어짐 ({movement_cm:.0f}cm)", RED
            arm_frames.append(ArmFrame(arm.data.qpos.copy(), text, color))
        arm.step(gravity_compensation_ratio * arm.compute_gravity_torques())
    return arm_frames


def record_push(scene: Path, stiffness: float) -> list[ArmFrame]:
    arm = AllexRightArm(scene)
    settings = ImpedanceSettings(stiffness)
    arm_frames = []
    push_end_s = DURATION_BEFORE_PUSH_S + PUSH_DURATION_S
    for step_index in range(round((push_end_s + DURATION_AFTER_PUSH_S) * STEPS_PER_SECOND)):
        time_s = step_index / STEPS_PER_SECOND
        is_pushed = DURATION_BEFORE_PUSH_S <= time_s < push_end_s
        if time_s >= len(arm_frames) / FRAMES_PER_SECOND:
            movement_cm = compute_distance_from_start_cm(arm)
            text = f"놓은 뒤: 처음 위치에서 {movement_cm:.1f}cm"
            if is_pushed:
                text = f"{PUSH_FORCE_N:.0f}N으로 미는 중: {movement_cm:.1f}cm 밀려남"
            elif time_s < DURATION_BEFORE_PUSH_S:
                text = "밀기 전"
            arm_frames.append(ArmFrame(arm.data.qpos.copy(), text, BLUE, is_pushed))
        push_force = numpy.zeros(3)
        if is_pushed:
            push_force[0] = -PUSH_FORCE_N
        arm.step(arm.compute_impedance_torques(arm.initial_hand_position, settings), push_force)
    return arm_frames


def record_wall_contact(
    scene: Path, stiffness: float, contact_description: str, contact_color: tuple[int, int, int]
) -> list[ArmFrame]:
    arm = AllexRightArm(scene, wall_distance_m=WALL_DISTANCE_M)
    settings = ImpedanceSettings(stiffness)
    target = arm.initial_hand_position.copy()
    arm_frames = []
    contact_position_m = None
    for step_index in range(round((WALL_APPROACH_DURATION_S + WALL_CONTACT_DURATION_S) * STEPS_PER_SECOND)):
        force_n = arm.compute_wall_force_n()
        if force_n > 0.0 and contact_position_m is None:
            contact_position_m = float(arm.get_hand_position()[0])
        if contact_position_m is None or target[0] < contact_position_m + TARGET_DEPTH_IN_WALL_M:
            target[0] += WALL_DISTANCE_M / WALL_APPROACH_DURATION_S / STEPS_PER_SECOND
        if step_index / STEPS_PER_SECOND >= len(arm_frames) / FRAMES_PER_SECOND:
            text, color = "벽 쪽으로 움직이는 중", BLUE
            if force_n > 0.0:
                weight_kg = force_n / NEWTONS_PER_KILOGRAM
                text = f"{contact_description}: {force_n:.0f}N ({weight_kg:.1f}kg의 무게)"
                color = contact_color
            arm_frames.append(ArmFrame(arm.data.qpos.copy(), text, color))
        arm.step(arm.compute_impedance_torques(target, settings))
    return arm_frames


class ArmRenderer:
    """화면에 보이는 모양까지 모두 들어 있는 모델로, 기록한 관절 각도의 장면을 그린다."""

    def __init__(self, scene: Path) -> None:
        arm = AllexRightArm(scene, wall_distance_m=WALL_DISTANCE_M, has_visual_geometry=True)
        self.model = arm.model
        self.data = arm.data
        self.start_position = arm.initial_hand_position
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.38, -0.2, 0.47)
        self.camera.distance = 1.35
        self.camera.azimuth = 100.0
        self.camera.elevation = -8.0

    def render_frame(self, arm_frame: ArmFrame, *, is_wall_visible: bool) -> Image.Image:
        opacity = 0.0
        if is_wall_visible:
            opacity = 0.6
        self.model.geom(WALL_NAME).rgba[3] = opacity
        self.data.qpos[:] = arm_frame.joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        image = Image.fromarray(self.renderer.render().copy())
        draw = ImageDraw.Draw(image)
        start_px = place_on_the_picture(self.renderer.scene, self.start_position)
        hand_px = place_on_the_picture(self.renderer.scene, self.data.body(HAND_BODY_NAME).xpos)
        draw.circle(start_px, 15, outline=(120, 235, 150), width=4)
        draw.text((start_px[0], start_px[1] - 32), "처음 위치", fill=(120, 235, 150), font=bold_font(20), anchor="mm")
        draw.circle(hand_px, 7, fill=(240, 0, 170), outline=WHITE)
        if arm_frame.is_pushed:
            hand_x_px, hand_y_px = hand_px
            draw.line(
                [(hand_x_px + ARROW_LENGTH_PX + 20, hand_y_px), (hand_x_px + 30, hand_y_px)], fill=YELLOW, width=9
            )
            draw.polygon(
                [(hand_x_px + 14, hand_y_px), (hand_x_px + 38, hand_y_px - 14), (hand_x_px + 38, hand_y_px + 14)],
                fill=YELLOW,
            )
            draw.text((hand_x_px + 80, hand_y_px + 28), "미는 힘", fill=YELLOW, font=bold_font(20), anchor="mm")
        return image.resize((VIEW_WIDTH_PX, VIEW_HEIGHT_PX))


def draw_side_by_side_frame(arm_renderer: ArmRenderer, section: VideoSection, frame_index: int) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((14, 8), section.heading, fill=WHITE, font=bold_font(27))
    draw.text((14, 47), "볼 곳: " + section.focus, fill=YELLOW, font=regular_font(21))
    for section_side, name in enumerate(section.view_names):
        left_px = 4 + section_side * (WIDTH_OF_THE_VIDEO // 2)
        arm_frame = section.arm_frames[section_side][frame_index]
        draw.text((left_px + 8, 88), name, fill=WHITE, font=bold_font(24))
        image.paste(
            arm_renderer.render_frame(arm_frame, is_wall_visible=section.is_wall_visible), (left_px, VIEW_TOP_PX)
        )
        label_top_px = VIEW_TOP_PX + VIEW_HEIGHT_PX + 14
        draw_a_filled_label(
            draw,
            (left_px, label_top_px, left_px + VIEW_WIDTH_PX, label_top_px + 60),
            arm_frame.text,
            arm_frame.color,
            bold_font(29),
        )
    note = "초록 고리는 손의 처음 위치, 분홍 점은 지금 위치입니다. 오른팔만 움직이고 나머지는 고정했습니다."
    draw.text((14, HEIGHT_OF_THE_VIDEO - 32), note, fill=LIGHT_GRAY, font=regular_font(18))
    return numpy.asarray(image)


def make_arm_sections(scene: Path) -> list[VideoSection]:
    fall = (record_fall(scene, 0.0), record_fall(scene, 1.0))
    push_force = (record_push(scene, 200.0), record_push(scene, 2000.0))
    wall_contact = (
        record_wall_contact(scene, 5000.0, "세게 누름", RED),
        record_wall_contact(scene, 200.0, "부드럽게 닿음", GREEN),
    )
    return [
        VideoSection(
            "1. 중력 보상: 팔의 무게를 토크로 버티기",
            [
                RowOfACard("무엇", LESS_DARK, "모터에 토크만 보냅니다. 오른쪽은 팔의 무게를 버티는 토크입니다."),
                RowOfACard("정상이면", GREEN, "붙잡지 않아도 팔이 그 위치에 그대로 떠 있음"),
                RowOfACard("문제이면", RED, "팔이 자기 무게 때문에 떨어짐"),
            ],
            "왼쪽은 떨어지고 오른쪽은 떠 있음 (실제 속도의 절반으로 재생)",
            ("중력 보상 끔", "중력 보상 켬"),
            fall,
        ),
        VideoSection(
            "2. 임피던스 제어: 손에 가상의 스프링 연결하기",
            [
                RowOfACard("무엇", LESS_DARK, "손을 뒤로 20N(약 2kg의 무게)으로 밀었다가 놓습니다."),
                RowOfACard("정상이면", GREEN, "약한 스프링은 많이, 강한 스프링은 조금 밀려났다가 돌아옴. 둘 다 정상"),
                RowOfACard("볼 곳", BLUE, "처음 위치까지 다 돌아오지 않는 것은 모델에 있는 관절 마찰(1Nm) 때문입니다."),
            ],
            "같은 힘으로 밀었을 때 밀려나는 거리의 차이",
            ("약한 스프링 (200N/m)", "강한 스프링 (2,000N/m)"),
            push_force,
        ),
        VideoSection(
            "3. 벽에 닿기: 왜 부드러운 제어가 필요한가",
            [
                RowOfACard("무엇", LESS_DARK, "둘 다 벽 안쪽 3cm를 목표로 받습니다. 목표가 틀린 상황입니다."),
                RowOfACard("정상이면", GREEN, "벽에 닿아도 약하게만 누름"),
                RowOfACard("문제이면", RED, "목표까지 가려고 벽을 세게 누름. 사람이나 물건이면 다치거나 부서짐"),
            ],
            "화면 아래에 나오는, 벽을 누르는 힘",
            ("버티는 힘이 센 제어 (5,000N/m)", "버티는 힘이 약한 제어 (200N/m)"),
            wall_contact,
            is_wall_visible=True,
        ),
    ]


def render_arm_video(scene: Path, output_directory: Path) -> None:
    sections = make_arm_sections(scene)
    arm_renderer = ArmRenderer(scene)
    video_writer = ExplainedVideo(output_directory / ARM_VIDEO_NAME)
    rows = []
    for section in sections:
        video_writer.add(card(section.heading, section.first_card_rows), SECONDS_OF_THE_FIRST_CARD)
        for frame_index in range(len(section.arm_frames[0])):
            image = draw_side_by_side_frame(arm_renderer, section, frame_index)
            video_writer.add(image)
        video_writer.add(image, LAST_FRAME_DURATION_S)
        for name, arm_frames in zip(section.view_names, section.arm_frames, strict=True):
            text = arm_frames[-1].text
            if arm_frames[-1].is_pushed or "놓은 뒤" in text:
                text = arm_frames[round((DURATION_BEFORE_PUSH_S + PUSH_DURATION_S) * FRAMES_PER_SECOND) - 1].text
            rows.append(RowOfACard("결과", arm_frames[-1].color, f"{name}: {text}"))
            print(f"  {section.heading} | {name} | {text} | 마지막: {arm_frames[-1].text}")
    video_writer.add(card("결과: ALLEX 오른팔의 토크 제어(MuJoCo)", rows), SECONDS_OF_THE_LAST_CARD)
    video_writer.close()


class TorqueControlledReplay(ReplayOfAPolicy):
    """정책과 모터 사이에 토크 제어기를 넣은 재생. 스텝을 계산하는 동안만 MuJoCo가 이 제어기를 호출하게 한다."""

    def __init__(self, policy_directory: Path, settings: TorqueControllerSettings) -> None:
        super().__init__(policy_directory)
        initial_joint_positions = self.environment.data.qpos.copy()
        self.controller = ArmTorqueController(self.environment, settings)
        self.controller.target_positions[:] = initial_joint_positions[self.controller.joint_position_addresses]

    def step(self) -> None:
        mujoco.set_mjcb_control(self.controller)
        super().step()
        mujoco.set_mjcb_control(None)


def render_policy_video(policy_directory: Path, output_directory: Path) -> None:
    video = VideoToMake(
        file=POLICY_VIDEO_NAME,
        heading="같은 정책, 강성을 낮춘 팔: 중력 보상의 효과",
        what="정책은 같고, 모터의 강성만 100분의 1로 낮췄습니다. 오른쪽은 여기에 중력 보상을 켰습니다.",
        normal="강성을 낮췄는데도 손끝이 초록 고리(목표) 안에 들어감",
        problem="팔이 자기 무게 때문에 처져서 고리에 들어가지 못함",
        look_at="왼쪽은 손끝이 목표 아래로 처짐",
        conclusion="강성을 낮춘 팔에서 정책이 동작하려면 하위 제어기가 중력을 보상해야 합니다. 정책은 같습니다.",
        episodes=[0],
        policies=[OnePolicy("중력 보상 끔", ""), OnePolicy("중력 보상 켬", "")],
    )
    soft_settings = TorqueControllerSettings("soft", stiffness_scale=0.01)
    gravity_compensated_settings = TorqueControllerSettings("soft", stiffness_scale=0.01, has_gravity_compensation=True)
    replays = [
        TorqueControlledReplay(policy_directory, soft_settings),
        TorqueControlledReplay(policy_directory, gravity_compensated_settings),
    ]
    video_writer = ExplainedVideo(output_directory / video.file)
    video_writer.add(first_card(video), SECONDS_OF_THE_FIRST_CARD)
    play_one_episode(video_writer, video, 0, replays)
    results = [replay.results for replay in replays]
    video_writer.add(card("결과: " + video.heading, rows_of_the_last_card(video, results)), SECONDS_OF_THE_LAST_CARD)
    video_writer.close()
    for replay in replays:
        print("  마지막 거리(cm)", [round(result.distance_in_centimeters, 2) for result in replay.results])


def main() -> None:
    parser = argparse.ArgumentParser(description="토크 제어의 영상 2개를 만든다.")
    parser.add_argument("--allex-scene", type=Path, required=True)
    parser.add_argument("--policy-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    render_policy_video(arguments.policy_directory, arguments.output_directory)
    render_arm_video(arguments.allex_scene, arguments.output_directory)


if __name__ == "__main__":
    main()
