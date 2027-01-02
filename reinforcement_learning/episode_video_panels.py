"""시뮬레이션에서 실행한 여러 에피소드를 영상에 넣는 데 필요한 것들.

에피소드마다의 상태를 기록하고, 화면으로 렌더링하고, 표시할 색과 글을 정한다.

에피소드는 블록을 상자에 넣은 순간이나 정해 둔 시간이 끝날 때까지 보여 준다.
초록은 상자에 넣음, 빨강은 넣지 못함, 파랑은 하는 중이다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from explained_video import (
    BLUE,
    DARK,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    RED,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    YELLOW,
    bold_font,
    regular_font,
)
from PIL import Image, ImageDraw
from real_table_environment import (
    PROGRESS_GRASPED,
    PROGRESS_IN_BOX,
    PROGRESS_LIFTED,
    PROGRESS_NEVER_GRASPED,
    EpisodeProgressTracker,
    EvaluatedPolicy,
    TableEvaluation,
)
from so101_pick_environments import So101PickEnvironments
from so101_table_environment import CONTROL_STEPS_PER_SECOND

# 가장 멀리 놓인 블록과 블록을 높이 든 팔이 모두 화면 안에 들어오는, 가장 가까운 카메라 위치다.
CAMERA_LOOKAT_M = (0.27, 0.01, 0.055)
CAMERA_DISTANCE_M = 0.68
CAMERA_AZIMUTH_DEG = 150.0
CAMERA_ELEVATION_DEG = -34.0
IMAGE_TOP_PX = 116

# 사람의 시범은 블록을 놓을 때까지 6.6초에서 16.9초가 걸렸다.
# 20초 안에 상자에 넣지 못하면 거기서 끝내고 빨간색으로 표시한다.
MAX_SHOWN_EPISODE_DURATION_S = 20
PLAYBACK_SPEED = 2
# 여러 에피소드를 동시에 보여 줄 때는 렌더링할 화면이 많으므로 4스텝마다 한 번 렌더링한다. 재생 속도는 똑같이 2배다.
GRID_STEPS_PER_FRAME = 4
FINAL_HOLD_DURATION_S = 3.0

IN_PROGRESS_LABELS = {
    PROGRESS_NEVER_GRASPED: "하는 중: 블록으로 가기",
    PROGRESS_GRASPED: "하는 중: 쥠",
    PROGRESS_LIFTED: "하는 중: 들어서 옮기기",
}
FAILURE_LABELS = {
    PROGRESS_NEVER_GRASPED: "문제: 쥐지 못함",
    PROGRESS_GRASPED: "문제: 쥐었지만 들지 못함",
    PROGRESS_LIFTED: "문제: 들었지만 넣지 못함",
}
SUCCESS_LABEL = "정상: 상자에 넣음"


@dataclass(frozen=True)
class StepSnapshot:
    """한 스텝에서의 모든 에피소드: 시뮬레이션의 상태와, 과제를 어디까지 진행했는지."""

    states: numpy.ndarray
    progress_labels: list[str]


class RecordedEvaluation:
    """한 방법으로 실행한 에피소드들의 기록. 스텝마다의 상태를 저장해 두고, 화면은 나중에 렌더링한다."""

    def __init__(self, title: str, evaluation: TableEvaluation, policy: EvaluatedPolicy) -> None:
        self.title = title
        self.snapshots: list[StepSnapshot] = []
        self.episode_count = len(evaluation.episodes)

        def record_snapshot(progress: EpisodeProgressTracker) -> None:
            progress_labels = [progress.get_progress_label(index) for index in range(self.episode_count)]
            self.snapshots.append(StepSnapshot(evaluation.environment.states.copy(), progress_labels))

        evaluation.run(policy, record_snapshot)

    def get_last_shown_step(self, episode_index: int) -> int:
        """그 에피소드를 보여 줄 마지막 스텝: 블록을 상자에 넣은 순간, 또는 정해 둔 시간의 끝."""
        max_step = min(MAX_SHOWN_EPISODE_DURATION_S * CONTROL_STEPS_PER_SECOND, len(self.snapshots)) - 1
        for step in range(max_step):
            if self.snapshots[step].progress_labels[episode_index] == PROGRESS_IN_BOX:
                return step
        return max_step

    def get_last_step(self) -> int:
        return max(self.get_last_shown_step(episode_index) for episode_index in range(self.episode_count))

    def get_state_at(self, episode_index: int, step: int) -> numpy.ndarray:
        """그 스텝의 상태. 에피소드가 끝난 뒤의 스텝에서는 끝난 순간의 상태를 돌려준다."""
        return self.snapshots[min(step, self.get_last_shown_step(episode_index))].states[episode_index]

    def has_succeeded(self, episode_index: int, step: int) -> bool:
        return (
            self.snapshots[min(step, self.get_last_shown_step(episode_index))].progress_labels[episode_index]
            == PROGRESS_IN_BOX
        )

    def count_successes_at(self, step: int) -> int:
        return sum(self.has_succeeded(episode_index, step) for episode_index in range(self.episode_count))

    def get_label_and_color(self, episode_index: int, step: int) -> tuple[str, tuple[int, int, int]]:
        if self.has_succeeded(episode_index, step):
            return SUCCESS_LABEL, GREEN
        progress_label = self.snapshots[min(step, self.get_last_shown_step(episode_index))].progress_labels[
            episode_index
        ]
        if step >= self.get_last_shown_step(episode_index):
            return FAILURE_LABELS[progress_label], RED
        return IN_PROGRESS_LABELS[progress_label], BLUE


class TableRenderer:
    """시뮬레이션의 상태 하나를 정해 둔 크기의 화면으로 렌더링한다."""

    def __init__(self, environment: So101PickEnvironments, width: int, height: int, *, uses_shadows: bool) -> None:
        self.model = environment.model
        self.state_spec = environment.kind_of_the_state
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = uses_shadows
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = CAMERA_LOOKAT_M
        self.camera.distance = CAMERA_DISTANCE_M
        self.camera.azimuth = CAMERA_AZIMUTH_DEG
        self.camera.elevation = CAMERA_ELEVATION_DEG

    def render(self, state: numpy.ndarray) -> Image.Image:
        mujoco.mj_setState(self.model, self.data, state, self.state_spec)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        return Image.fromarray(self.renderer.render())


def compute_frame_duration_s(step_count: int) -> float:
    """step_count 스텝을 2배속으로 보여 주려면 화면 한 장을 몇 초 동안 보여 줘야 하는지."""
    return step_count / CONTROL_STEPS_PER_SECOND / PLAYBACK_SPEED


def make_blank_frame(heading: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    frame = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(frame)
    draw.text((14, 8), heading, fill=WHITE, font=bold_font(27))
    draw.text((14, 46), subtitle, fill=YELLOW, font=regular_font(21))
    return frame, draw
