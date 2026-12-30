"""아무렇게나 움직이는 손과 학습한 손을 나란히 돌린, 설명이 들어간 영상을 만든다.

움직임은 평가에서 적어 둔 것이다(movements_for_the_video.npz). 두 손은 같은 자세의 같은 정육면체에서 시작한다.
정육면체가 돈 바퀴 수를 세어 보이고, 기준(25초에 2바퀴)의 빠르기로 돌고 있으면 초록, 그보다 느리거나 떨어뜨렸으면
빨강으로 적는다.

실행: MUJOCO_GL=egl python make_the_video_of_the_hand.py --hand <leap 또는 allex>
      --movements <movements_for_the_video.npz> --table <hand_policies.csv> --policy <정책의 이름> --output <영상 파일>
"""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy
from cube_on_the_hand import SECONDS_OF_ONE_STEP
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
from hand_of_the_task import NAME_OF_THE_CUBE, HandOfTheTask
from hands_to_choose import add_the_options_of_the_hand, hand_that_was_asked_for
from PIL import Image, ImageDraw
from try_the_hand_policies import (
    CONDITION_AS_IT_IS,
    LARGEST_SHARE_OF_DROPS,
    LEAST_TURNS,
    NAME_OF_THE_RANDOM_HAND,
    SECONDS_OF_AN_EPISODE,
)

WIDTH_OF_A_VIEW = 640
HEIGHT_OF_A_VIEW = 480
TOP_OF_THE_VIEWS = 126
# 움직임의 한 줄은 [손의 관절들, 정육면체의 자리 3, 정육면체의 방향 4]의 순서다.
INDEX_OF_THE_HEIGHT_OF_THE_CUBE = -5
FIRST_INDEX_OF_THE_TURN_OF_THE_CUBE = -4
CENTIMETERS_PER_METER = 100.0
SECONDS_TO_LOOK_BACK = 3.0
STEPS_TO_LOOK_BACK = round(SECONDS_TO_LOOK_BACK / SECONDS_OF_ONE_STEP)
# 돌리고 있다고 보는 조건 둘: 처음부터 지금까지가 기준(25초에 2바퀴)의 빠르기 이상이고, 지난 3초가 그 절반 이상이다.
LEAST_TURNS_PER_STEP = LEAST_TURNS / SECONDS_OF_AN_EPISODE * SECONDS_OF_ONE_STEP
LEAST_TURNS_WHEN_LOOKING_BACK = LEAST_TURNS_PER_STEP * STEPS_TO_LOOK_BACK / 2
SECONDS_TO_HOLD_THE_END = 1.5
PERCENT = 100.0
COLORS_OF_THE_FACES = {
    "윗면": ((0, 0, 1), (0.95, 0.75, 0.10)),
    "옆면 1": ((1, 0, 0), (0.88, 0.25, 0.20)),
    "옆면 2": ((0, 1, 0), (0.13, 0.62, 0.38)),
    "옆면 3": ((-1, 0, 0), (0.95, 0.95, 0.95)),
    "옆면 4": ((0, -1, 0), (0.45, 0.28, 0.70)),
}
THICKNESS_OF_A_STICKER = 0.0004
SHARE_OF_THE_FACE_UNDER_A_STICKER = 0.86


def turns_of_the_cube(movement: numpy.ndarray) -> numpy.ndarray:
    """스텝마다, 처음부터 그때까지 위에서 볼 때 돈 바퀴 수. 이웃한 두 자세의 차이에서 세운 축의 몫을 더한다."""
    quaternions = movement[:, FIRST_INDEX_OF_THE_TURN_OF_THE_CUBE:]
    turns = [0.0]
    for before, after in zip(quaternions[:-1], quaternions[1:], strict=True):
        back = numpy.zeros(4)
        difference = numpy.zeros(4)
        rotation = numpy.zeros(3)
        mujoco.mju_negQuat(back, before)
        # 세계의 축에서 본 차이라야 세운 축의 몫을 바로 읽을 수 있다.
        mujoco.mju_mulQuat(difference, after, back)
        mujoco.mju_quat2Vel(rotation, difference, 1.0)
        turns.append(turns[-1] + rotation[2] / (2 * numpy.pi))
    return numpy.asarray(turns)


def step_of_the_drop(movement: numpy.ndarray, height_of_a_dropped_cube: float) -> int:
    """정육면체가 떨어진 스텝. 떨어뜨리지 않았으면 마지막 스텝이다."""
    heights = movement[:, INDEX_OF_THE_HEIGHT_OF_THE_CUBE]
    dropped = numpy.flatnonzero(heights < height_of_a_dropped_cube)
    if len(dropped) == 0:
        return len(movement) - 1
    return int(dropped[0])


def put_stickers_on_the_cube(scene: mujoco.MjvScene, data: mujoco.MjData, side: float) -> None:
    """면마다 다른 색을 붙인다. 한 색이면 도는지 멈췄는지 보이지 않는다."""
    body = data.body(NAME_OF_THE_CUBE)
    rotation = body.xmat.reshape(3, 3)
    half = side / 2
    for direction, color in COLORS_OF_THE_FACES.values():
        normal = numpy.array(direction, dtype=numpy.float64)
        size = numpy.where(normal != 0, THICKNESS_OF_A_STICKER, half * SHARE_OF_THE_FACE_UNDER_A_STICKER)
        sticker = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            sticker,
            mujoco.mjtGeom.mjGEOM_BOX,
            size,
            body.xpos + rotation @ (normal * half),
            body.xmat,
            numpy.array([*color, 1.0], dtype=numpy.float32),
        )
        scene.ngeom += 1


class PanelOfAHand:
    """영상의 반쪽: 한 손의 움직임과 그때까지 돈 바퀴 수."""

    def __init__(self, hand: HandOfTheTask, title: str, movement: numpy.ndarray) -> None:
        self.hand = hand
        self.title = title
        self.movement = movement
        self.turns = turns_of_the_cube(movement)
        self.last_step = step_of_the_drop(movement, hand.height_of_a_dropped_cube)
        self.was_dropped = self.last_step < len(movement) - 1
        self.data = mujoco.MjData(hand.model)
        self.renderer = mujoco.Renderer(hand.model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = hand.view.point_it_looks_at
        self.camera.distance = hand.view.distance
        self.camera.azimuth = hand.view.azimuth
        self.camera.elevation = hand.view.elevation

    def picture_at(self, step: int) -> numpy.ndarray:
        self.data.qpos[:] = self.movement[min(step, self.last_step)]
        mujoco.mj_forward(self.hand.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        put_stickers_on_the_cube(self.renderer.scene, self.data, self.hand.cube.side)
        return self.renderer.render()

    def turns_at(self, step: int) -> float:
        return float(self.turns[min(step, self.last_step)])

    def words_and_color_at(self, step: int) -> tuple[str, tuple[int, int, int]]:
        if self.was_dropped and step >= self.last_step:
            return "문제: 떨어뜨림", RED
        if step < STEPS_TO_LOOK_BACK:
            return "시작", BLUE
        turns_until_now = self.turns_at(step)
        turns_lately = turns_until_now - self.turns_at(step - STEPS_TO_LOOK_BACK)
        if turns_until_now >= LEAST_TURNS_PER_STEP * step and turns_lately >= LEAST_TURNS_WHEN_LOOKING_BACK:
            return "정상: 돌리는 중", GREEN
        return "문제: 거의 돌리지 못함", RED


def heading_of(hand: HandOfTheTask) -> str:
    return f"{hand.name}으로 정육면체 돌리기: 강화학습(시뮬레이션)"


def frame_of(panels: list[PanelOfAHand], step: int) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), heading_of(panels[0].hand), fill=WHITE, font=bold_font(27))
    words = f"볼 곳: 정육면체의 색이 계속 바뀌는지 | 지난 시간 {step * SECONDS_OF_ONE_STEP:.0f}초 | 실제 빠르기"
    pen.text((14, 46), words, fill=YELLOW, font=regular_font(21))
    for index, panel in enumerate(panels):
        left = index * WIDTH_OF_A_VIEW
        pen.text((left + 14, 86), panel.title, fill=LIGHT_GRAY, font=bold_font(24))
        picture.paste(Image.fromarray(panel.picture_at(step)), (left, TOP_OF_THE_VIEWS))
        words_of_the_state, color = panel.words_and_color_at(step)
        top = TOP_OF_THE_VIEWS + HEIGHT_OF_A_VIEW + 8
        box = (left + 6, top, left + WIDTH_OF_A_VIEW - 6, top + 56)
        draw_a_filled_label(pen, box, words_of_the_state, color, bold_font(27))
        # 0을 더해 '-0.0'으로 적히지 않게 한다.
        words = f"지금까지 돈 바퀴: {round(panel.turns_at(step), 1) + 0.0:.1f}"
        pen.text((left + 14, top + 66), words, fill=WHITE, font=regular_font(23))
    return numpy.asarray(picture)


def row_of_the_policy(table: Path, policy: str) -> dict[str, str]:
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["policy"] == policy and row["condition"] == CONDITION_AS_IT_IS:
                return row
    raise ValueError(f"표에 그 정책이 없습니다: {policy}")


def words_of_the_result(row: dict[str, str]) -> str:
    # 0을 더해 '-0.0'으로 적히지 않게 한다.
    turns = round(float(row["median_turns"]), 1) + 0.0
    drops = float(row["share_of_drops"]) * PERCENT
    return f"25초에 {turns:.1f}바퀴(가운데값), 떨어뜨림 {drops:.0f}% ({row['trials']}번)."


def color_of_the_result(row: dict[str, str]) -> tuple[int, int, int]:
    if row["passes"] == "True":
        return GREEN
    return RED


def main() -> None:
    parser = argparse.ArgumentParser(description="아무렇게나 움직이는 손과 학습한 손을 나란히 돌린 영상을 만든다.")
    add_the_options_of_the_hand(parser)
    parser.add_argument("--movements", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--policy", required=True, help="보일 정책의 이름")
    parser.add_argument("--trial", type=int, default=0, help="적어 둔 시도 가운데 몇 번째를 보일지")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    hand = hand_that_was_asked_for(arguments, with_the_looks=True)
    with numpy.load(arguments.movements) as movements:
        panels = [
            PanelOfAHand(hand, "아무렇게나 움직이는 손", movements[NAME_OF_THE_RANDOM_HAND][:, arguments.trial]),
            PanelOfAHand(hand, "강화학습으로 배운 손", movements[arguments.policy][:, arguments.trial]),
        ]
    video = ExplainedVideo(arguments.output)
    side = hand.cube.side * CENTIMETERS_PER_METER
    first_rows = [
        RowOfACard(
            "무엇", LESS_DARK, f"손 위의 정육면체(한 변 {side:.0f}cm)를 떨어뜨리지 않고 한 방향으로 계속 돌립니다."
        ),
        RowOfACard("어려운 점", BLUE, "한 바퀴를 넘기려면 손가락을 떼었다가 다시 짚는 일을 되풀이해야 합니다."),
        RowOfACard("정상이면", GREEN, "정육면체의 색이 계속 바뀌고, 돈 바퀴 수가 늘어납니다."),
        RowOfACard("문제이면", RED, "제자리에서 멈추거나 손에서 떨어집니다."),
    ]
    video.add(card(heading_of(hand), first_rows), seconds=SECONDS_OF_THE_FIRST_CARD)
    number_of_steps = len(panels[0].movement)
    for step in range(number_of_steps):
        video.add(frame_of(panels, step), seconds=SECONDS_OF_ONE_STEP)
    video.add(frame_of(panels, number_of_steps - 1), seconds=SECONDS_TO_HOLD_THE_END)
    random_hand = row_of_the_policy(arguments.table, NAME_OF_THE_RANDOM_HAND)
    trained_hand = row_of_the_policy(arguments.table, arguments.policy)
    drops_allowed = LARGEST_SHARE_OF_DROPS * PERCENT
    words_of_the_rule = (
        f"{SECONDS_OF_AN_EPISODE:.0f}초에 {LEAST_TURNS:.0f}바퀴 이상, 떨어뜨림 {drops_allowed:.0f}% 이하."
    )
    last_rows = [
        RowOfACard("아무렇게나", color_of_the_result(random_hand), words_of_the_result(random_hand)),
        RowOfACard("배운 손", color_of_the_result(trained_hand), words_of_the_result(trained_hand)),
        RowOfACard("기준", LESS_DARK, words_of_the_rule),
        RowOfACard("알아 둘 것", BLUE, "공개된 로봇 모델의 손입니다. 시뮬레이션에서만 확인했습니다."),
    ]
    video.add(card(f"결과: {hand.name}으로 정육면체 돌리기", last_rows), seconds=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
