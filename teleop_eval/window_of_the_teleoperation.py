"""조종하는 사람이 보는 창. 창을 띄우고, 장면을 세 방향에서 그리고, 눌린 키를 이름으로 바꿔 모아 둔다.

왼쪽의 큰 칸은 팔의 뒤쪽 위에서 내려다본 모습이다. 조종하는 사람이 팔 뒤에 앉은 것과 같아서,
위쪽 화살표를 누르면 손이 화면의 안쪽(팔의 앞)으로, 왼쪽 화살표를 누르면 화면의 왼쪽으로 간다.
오른쪽 위는 위쪽 카메라, 오른쪽 아래는 손목 카메라다. 실제 팔에서 정책이 보는 두 카메라와 같은 자리다.

글자는 MuJoCo가 창에 찍는다. MuJoCo의 글꼴에는 한글이 없어 창의 글자는 영어다.
창과 키는 GLFW로 다룬다(MuJoCo의 Python 패키지가 함께 설치하는 라이브러리다).

그림자와 바닥의 비침은 그리는 시간을 가장 많이 쓴다. GPU 없이 그리는 PC에서는 끄고 그린다
(재 보고 정하는 일은 measure_the_drawing_and_choose_the_shadows가 한다).
"""

import time

import glfw
import mujoco
import numpy
from camera_of_the_operator import camera_of_the_operator
from hand_command_from_keys import (
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_BACKSPACE,
    KEY_D,
    KEY_ENTER,
    KEY_ESCAPE,
    KEY_O,
    KEY_P,
    KEY_PERIOD,
    KEY_S,
    KEY_SEMICOLON,
    KEY_SPACE,
    KEY_W,
)
from OpenGL import GL
from OpenGL.error import Error as ErrorOfOpenGL
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAME_OF_THE_TOP_CAMERA, NAME_OF_THE_WRIST_CAMERA
from what_the_window_shows import MarkOfTheGuide, TextsOnTheWindow

TITLE_OF_THE_WINDOW = "SO-101 keyboard teleoperation"
MOST_GEOMS_IN_THE_SCENE = 2000
# 창을 가로로 셋으로 나눠 왼쪽 둘은 큰 칸, 오른쪽 하나는 카메라 두 칸이다.
PARTS_OF_THE_WIDTH = 3
ROWS_OF_THE_CAMERA_COLUMN = 2

# 그리퍼 끝에서 책상까지 내려 긋는 선. 손이 책상의 어느 자리 위에 있는지를 보여 준다(그림자를 끈 때에도 보인다).
WIDTH_OF_THE_LINE_TO_THE_DESK_IN_PIXELS = 3.0
COLOR_OF_THE_LINE_TO_THE_DESK = (0.0, 0.9, 1.0, 1.0)
# 길잡이를 켰을 때: 손이 갈 자리에 그리는 공과, 손이 그 자리의 위에 왔을 때의 색.
RADIUS_OF_THE_MARK_OF_THE_GUIDE = 0.008
COLOR_OF_THE_PLACE_TO_GO = (1.0, 0.85, 0.0, 0.9)
COLOR_WHEN_THE_HAND_IS_ABOVE_THE_PLACE = (0.1, 1.0, 0.2, 1.0)
HEIGHT_OF_THE_DESK = 0.0
NUMBER_OF_VALUES_OF_A_POINT = 3
NUMBER_OF_VALUES_OF_AN_ORIENTATION = 9

# 그림자를 켠 채로 한 번 그리는 데 이보다 오래 걸리면 그림자를 끈다. 한 스텝(1/30초 = 33ms)의 절반이다.
LONGEST_SECONDS_OF_A_DRAWING_WITH_SHADOWS = 0.016
DRAWINGS_TO_MEASURE = 5
TEXTS_WHILE_MEASURING = ("measuring the drawing", "", "")

NAMES_OF_THE_KEYS = {
    glfw.KEY_UP: KEY_ARROW_UP,
    glfw.KEY_DOWN: KEY_ARROW_DOWN,
    glfw.KEY_LEFT: KEY_ARROW_LEFT,
    glfw.KEY_RIGHT: KEY_ARROW_RIGHT,
    glfw.KEY_W: KEY_W,
    glfw.KEY_S: KEY_S,
    glfw.KEY_A: KEY_A,
    glfw.KEY_D: KEY_D,
    glfw.KEY_SEMICOLON: KEY_SEMICOLON,
    glfw.KEY_PERIOD: KEY_PERIOD,
    glfw.KEY_P: KEY_P,
    glfw.KEY_O: KEY_O,
    glfw.KEY_SPACE: KEY_SPACE,
    glfw.KEY_ENTER: KEY_ENTER,
    glfw.KEY_KP_ENTER: KEY_ENTER,
    glfw.KEY_BACKSPACE: KEY_BACKSPACE,
    glfw.KEY_ESCAPE: KEY_ESCAPE,
}


def camera_fixed_on_the_model(model: mujoco.MjModel, name_of_the_camera: str) -> mujoco.MjvCamera:
    """모델에 달려 있는 카메라(위쪽 카메라, 손목 카메라) 하나를 가리키는 카메라."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = int(model.camera(name_of_the_camera).id)
    return camera


class WindowOfTheTeleoperation:
    """창 하나. 누르고 있는 키들(keys_held)과 방금 눌린 키들(take_the_presses)을 알려 주고 장면을 그린다."""

    def __init__(self, model: mujoco.MjModel, *, width: int, height: int) -> None:
        if not glfw.init():
            message = "GLFW를 시작하지 못했습니다. 화면이 없는 환경에서는 창을 띄울 수 없습니다."
            raise RuntimeError(message)
        self.window = glfw.create_window(width, height, TITLE_OF_THE_WINDOW, None, None)
        if not self.window:
            glfw.terminate()
            message = "창을 띄우지 못했습니다. 화면(DISPLAY 또는 WAYLAND_DISPLAY)이 있는지 확인하십시오."
            raise RuntimeError(message)
        glfw.make_context_current(self.window)
        # 화면의 주사율에 맞춰 기다리지 않는다. 1초에 30번의 박자는 이 도구가 직접 맞춘다.
        glfw.swap_interval(0)

        self.model = model
        self.scene = mujoco.MjvScene(model, maxgeom=MOST_GEOMS_IN_THE_SCENE)
        self.option = mujoco.MjvOption()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        self.camera_of_the_operator = camera_of_the_operator(model)
        self.camera_on_the_top = camera_fixed_on_the_model(model, NAME_OF_THE_TOP_CAMERA)
        self.camera_on_the_wrist = camera_fixed_on_the_model(model, NAME_OF_THE_WRIST_CAMERA)
        self.id_of_the_gripper_site = int(model.site(NAME_OF_THE_GRIPPER_SITE).id)

        self.keys_held: set[str] = set()
        self.presses: list[str] = []
        glfw.set_key_callback(self.window, self.when_a_key_changes)
        glfw.set_window_focus_callback(self.window, self.when_the_focus_changes)

    def when_a_key_changes(self, window: object, key: int, scancode: int, action: int, modifiers: int) -> None:
        """GLFW가 키를 누르거나 뗄 때 부른다. 누르고 있어서 되풀이되는 신호(REPEAT)는 쓰지 않는다."""
        name = NAMES_OF_THE_KEYS.get(key)
        if name is None:
            return
        if action == glfw.PRESS:
            self.keys_held.add(name)
            self.presses.append(name)
        elif action == glfw.RELEASE:
            self.keys_held.discard(name)

    def when_the_focus_changes(self, window: object, is_focused: int) -> None:
        """창이 뒤로 가면 키를 뗀 신호가 오지 않는다. 눌린 채로 남지 않게 모두 뗀 것으로 한다."""
        if not is_focused:
            self.keys_held.clear()

    def read_the_keys(self) -> None:
        """쌓인 키 신호를 처리한다. 한 스텝에 한 번 부른다."""
        glfw.poll_events()

    def take_the_presses(self) -> list[str]:
        """지난번에 가져간 뒤로 눌린 키들을 돌려주고 비운다."""
        presses = self.presses
        self.presses = []
        return presses

    def wants_to_close(self) -> bool:
        return bool(glfw.window_should_close(self.window))

    def add_the_place_to_go(self, mark: MarkOfTheGuide) -> None:
        """길잡이가 알려 주는 자리에 작은 공을 그릴 것에 더한다. 그림에만 있고 물리 계산에는 없다."""
        if self.scene.ngeom >= self.scene.maxgeom:
            return
        color = COLOR_OF_THE_PLACE_TO_GO
        if mark.is_above_the_place:
            color = COLOR_WHEN_THE_HAND_IS_ABOVE_THE_PLACE
        ball = self.scene.geoms[self.scene.ngeom]
        mujoco.mjv_initGeom(
            ball,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            numpy.full(NUMBER_OF_VALUES_OF_A_POINT, RADIUS_OF_THE_MARK_OF_THE_GUIDE),
            numpy.array(mark.place_to_go, dtype=numpy.float64),
            numpy.eye(NUMBER_OF_VALUES_OF_A_POINT).flatten(),
            numpy.array(color, dtype=numpy.float32),
        )
        self.scene.ngeom += 1
        self.add_a_line_down_to_the_desk(numpy.array(mark.place_to_go, dtype=numpy.float64), color)

    def add_the_line_from_the_hand_to_the_desk(self, data: mujoco.MjData, color: tuple[float, ...]) -> None:
        """그리퍼 끝에서 책상까지 곧게 내린 선을 그릴 것에 더한다. 그림에만 있고 물리 계산에는 없다."""
        self.add_a_line_down_to_the_desk(numpy.array(data.site_xpos[self.id_of_the_gripper_site]), color)

    def add_a_line_down_to_the_desk(self, place: numpy.ndarray, color: tuple[float, ...]) -> None:
        """주어진 자리에서 책상까지 곧게 내린 선을 그릴 것에 더한다."""
        if self.scene.ngeom >= self.scene.maxgeom:
            return
        point_on_the_desk = numpy.array([place[0], place[1], HEIGHT_OF_THE_DESK])
        line = self.scene.geoms[self.scene.ngeom]
        mujoco.mjv_initGeom(
            line,
            mujoco.mjtGeom.mjGEOM_LINE,
            numpy.zeros(NUMBER_OF_VALUES_OF_A_POINT),
            numpy.zeros(NUMBER_OF_VALUES_OF_A_POINT),
            numpy.zeros(NUMBER_OF_VALUES_OF_AN_ORIENTATION),
            numpy.array(color, dtype=numpy.float32),
        )
        mujoco.mjv_connector(
            line,
            mujoco.mjtGeom.mjGEOM_LINE,
            WIDTH_OF_THE_LINE_TO_THE_DESK_IN_PIXELS,
            numpy.array(place, dtype=numpy.float64),
            point_on_the_desk,
        )
        self.scene.ngeom += 1

    def draw_one_view(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera,
        viewport: mujoco.MjrRect,
        *,
        with_the_line_to_the_desk: bool,
        mark: MarkOfTheGuide | None,
    ) -> None:
        mujoco.mjv_updateScene(
            self.model, data, self.option, None, camera, mujoco.mjtCatBit.mjCAT_ALL.value, self.scene
        )
        color_of_the_line = COLOR_OF_THE_LINE_TO_THE_DESK
        if mark is not None:
            self.add_the_place_to_go(mark)
            if mark.is_above_the_place:
                color_of_the_line = COLOR_WHEN_THE_HAND_IS_ABOVE_THE_PLACE
        if with_the_line_to_the_desk:
            self.add_the_line_from_the_hand_to_the_desk(data, color_of_the_line)
        mujoco.mjr_render(viewport, self.scene, self.context)

    def draw(self, data: mujoco.MjData, texts: TextsOnTheWindow, mark: MarkOfTheGuide | None = None) -> None:
        """장면을 세 칸에 그리고 글을 찍은 뒤 화면에 내보낸다.

        길잡이의 표시(mark)가 있으면 큰 칸과 위쪽 카메라의 칸에 손이 갈 자리를 공으로 그린다.
        """
        width, height = glfw.get_framebuffer_size(self.window)
        width_of_the_camera_column = width // PARTS_OF_THE_WIDTH
        width_of_the_large_view = width - width_of_the_camera_column
        height_of_the_lower_view = height // ROWS_OF_THE_CAMERA_COLUMN
        large_view = mujoco.MjrRect(0, 0, width_of_the_large_view, height)
        upper_view = mujoco.MjrRect(
            width_of_the_large_view,
            height_of_the_lower_view,
            width_of_the_camera_column,
            height - height_of_the_lower_view,
        )
        lower_view = mujoco.MjrRect(width_of_the_large_view, 0, width_of_the_camera_column, height_of_the_lower_view)

        self.draw_one_view(data, self.camera_of_the_operator, large_view, with_the_line_to_the_desk=True, mark=mark)
        self.draw_one_view(data, self.camera_on_the_top, upper_view, with_the_line_to_the_desk=False, mark=mark)
        self.draw_one_view(data, self.camera_on_the_wrist, lower_view, with_the_line_to_the_desk=False, mark=None)

        font = mujoco.mjtFont.mjFONT_NORMAL
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, large_view, texts.progress, "", self.context)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPRIGHT, large_view, texts.judgment, "", self.context)
        if texts.guide == "":
            mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, large_view, texts.keys, "", self.context)
        else:
            large_font = mujoco.mjtFont.mjFONT_BIG
            lower_left = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT
            mujoco.mjr_overlay(large_font, lower_left, large_view, texts.guide, "", self.context)
            mujoco.mjr_overlay(font, lower_left, upper_view, texts.keys, "", self.context)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, upper_view, "top camera", "", self.context)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, lower_view, "wrist camera", "", self.context)
        glfw.swap_buffers(self.window)

    def name_of_the_renderer(self) -> str:
        """그림을 그리는 장치의 이름(OpenGL의 GL_RENDERER). GPU로 그리는지 CPU로 그리는지가 여기에 보인다."""
        try:
            name = GL.glGetString(GL.GL_RENDERER)
        except (ErrorOfOpenGL, AttributeError, TypeError):
            # 이름은 적어 두려는 것일 뿐이다. 읽지 못해도 조종에는 지장이 없다.
            return "unknown"
        if name is None:
            return "unknown"
        return name.decode("utf-8", errors="replace")

    def turn_the_shadows(self, *, shadows_are_on: bool) -> None:
        """그림자와 바닥의 비침을 켜거나 끈다."""
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows_are_on)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(shadows_are_on)

    def seconds_of_one_drawing(self, data: mujoco.MjData) -> float:
        """창을 몇 번 그려 보고 한 번에 걸린 시간의 평균을 돌려준다. 첫 번은 준비가 섞여 있어 세지 않는다."""
        progress, judgment, keys = TEXTS_WHILE_MEASURING
        texts = TextsOnTheWindow(progress=progress, judgment=judgment, keys=keys)
        self.draw(data, texts)
        started = time.perf_counter()
        for _ in range(DRAWINGS_TO_MEASURE):
            self.draw(data, texts)
        return (time.perf_counter() - started) / DRAWINGS_TO_MEASURE

    def measure_the_drawing_and_choose_the_shadows(self, data: mujoco.MjData) -> None:
        """그리는 시간을 재서, 그림자를 켠 채로는 한 스텝의 절반을 넘으면 그림자를 끈다. 잰 값을 화면에 찍는다."""
        self.turn_the_shadows(shadows_are_on=True)
        seconds_with_shadows = self.seconds_of_one_drawing(data)
        print(f"[창] 그리는 장치: {self.name_of_the_renderer()}", flush=True)
        print(f"[창] 한 번 그리는 시간(그림자 켬): {1000.0 * seconds_with_shadows:.1f}ms", flush=True)
        if seconds_with_shadows <= LONGEST_SECONDS_OF_A_DRAWING_WITH_SHADOWS:
            return
        self.turn_the_shadows(shadows_are_on=False)
        seconds_without_shadows = self.seconds_of_one_drawing(data)
        print(
            f"[창] 한 번 그리는 시간(그림자 끔): {1000.0 * seconds_without_shadows:.1f}ms. 그림자를 끄고 그립니다.",
            flush=True,
        )

    def show_in_the_title(self, text: str) -> None:
        """창의 제목 줄에 글을 보인다. 창의 이름 뒤에 붙인다."""
        glfw.set_window_title(self.window, f"{TITLE_OF_THE_WINDOW} | {text}")

    def close(self) -> None:
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()
