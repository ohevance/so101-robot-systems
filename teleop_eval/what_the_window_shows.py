"""조종하는 창에 무엇을 보일지를 담는 것들과, 시도를 이어 돌리는 쪽이 창에 바라는 것.

창을 실제로 띄우는 코드(window_of_the_teleoperation.py)는 GLFW와 OpenGL을 쓴다. 시도를 이어 돌리는 코드
(collection_in_the_window.py)는 창에 아래의 여섯 가지만 바란다. 그 여섯 가지를 여기에 적어 두어, 화면이 없는 곳에서는
창을 대신하는 것을 넣어 테스트할 수 있게 한다.
"""

from dataclasses import dataclass
from typing import Protocol

import mujoco


@dataclass(frozen=True)
class TextsOnTheWindow:
    """창에 찍을 글. 큰 칸의 왼쪽 위(진행), 오른쪽 위(판정), 왼쪽 아래(키)에 찍는다.

    길잡이의 글(guide)이 있으면 그것을 왼쪽 아래에 큰 글씨로 찍고, 키의 설명은 위쪽 카메라 칸의 왼쪽 아래로 옮긴다.
    """

    progress: str
    judgment: str
    keys: str
    guide: str = ""


@dataclass(frozen=True)
class MarkOfTheGuide:
    """길잡이가 장면에 그리는 표시: 손이 갈 자리와, 손의 목표가 그 자리의 위에 와 있는지."""

    place_to_go: tuple[float, float, float]
    is_above_the_place: bool


class WindowOfTheCollection(Protocol):
    """시도를 이어 돌리는 쪽이 창에 바라는 것."""

    keys_held: set[str]

    def read_the_keys(self) -> None:
        """그사이에 온 키 신호를 읽어 keys_held와 방금 눌린 키들을 고친다."""

    def take_the_presses(self) -> list[str]:
        """지난번에 가져간 뒤로 눌린 키들을 돌려주고 비운다."""

    def wants_to_close(self) -> bool:
        """사람이 창을 닫으려 했는지."""

    def show_in_the_title(self, text: str) -> None:
        """창의 제목 줄에 글을 보인다."""

    def draw(self, data: mujoco.MjData, texts: TextsOnTheWindow, mark: MarkOfTheGuide | None = None) -> None:
        """장면과 글, 길잡이의 표시를 그린다."""
