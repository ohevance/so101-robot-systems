"""영상의 오른쪽에 넣는, 시스템의 속을 보이는 그림들. 기록을 읽어 그 순간에 켜진 것에 불을 켠다.

PanelOfTheStates  상태 다섯과 바뀌는 길. 지금 상태에 불이 켜지고, 방금 지난 길이 노랗다
PanelOfTheNodes   노드들과 그 사이를 오가는 메시지. 화살표에 지난 1초 동안 온 수를 적는다
PanelOfTheEyes    정책이 받는 카메라 그림 두 장
PanelOfTheTree    행동 트리. 지금 일하는 잎과 끝난 잎의 결과
"""

import math
from dataclasses import dataclass
from typing import Protocol

from explained_video import (
    BLUE,
    DARK,
    GREEN,
    LESS_DARK,
    LIGHT_GRAY,
    LIGHT_RED,
    RED,
    WHITE,
    YELLOW,
    bold_font,
    regular_font,
)
from part_of_a_recording import (
    READY,
    RECOVERING,
    RUNNING,
    STARTING,
    STOPPED,
    PartOfARecording,
    messages_in_the_last_second,
    place_at,
)
from PIL import Image, ImageDraw

Color = tuple[int, int, int]
Point = tuple[float, float]
WIDTH_OF_A_PANEL = 640
HEIGHT_OF_A_PANEL = 430
# 줄과 글을 매끄럽게 하려고 두 배로 그려 줄인다.
TIMES_LARGER = 2
LENGTH_OF_AN_ARROWHEAD = 12.0
HALF_WIDTH_OF_AN_ARROWHEAD = 6.0
GRAY = (92, 98, 108)
ORANGE = (205, 120, 30)
SLATE = (84, 104, 140)


@dataclass(frozen=True)
class Rectangle:
    left: float
    top: float
    right: float
    bottom: float

    def middle(self) -> Point:
        return (self.left + self.right) / 2, (self.top + self.bottom) / 2


class PenOfAPanel:
    """패널의 자리(픽셀)로 그리라고 하면 두 배로 그린다. 다 그린 뒤 picture로 줄여서 받는다."""

    def __init__(self) -> None:
        size = (WIDTH_OF_A_PANEL * TIMES_LARGER, HEIGHT_OF_A_PANEL * TIMES_LARGER)
        self._large = Image.new("RGB", size, DARK)
        self._pen = ImageDraw.Draw(self._large)

    def box(self, place: Rectangle, fill: Color, outline: Color) -> None:
        corners = (place.left, place.top, place.right, place.bottom)
        self._pen.rounded_rectangle(
            self._larger(*corners), radius=8 * TIMES_LARGER, fill=fill, outline=outline, width=3
        )

    def words(self, middle: Point, words: str, size: int, color: Color, *, is_bold: bool = False) -> None:
        font = regular_font(size * TIMES_LARGER)
        if is_bold:
            font = bold_font(size * TIMES_LARGER)
        self._pen.multiline_text(self._larger(*middle), words, fill=color, font=font, anchor="mm", align="center")

    def arrow(self, points: tuple[Point, ...], color: Color, width: float) -> None:
        """점들을 이은 줄. 마지막 점에 화살촉이 있다."""
        before, tip = points[-2], points[-1]
        angle = math.atan2(tip[1] - before[1], tip[0] - before[0])
        foot = (tip[0] - LENGTH_OF_AN_ARROWHEAD * math.cos(angle), tip[1] - LENGTH_OF_AN_ARROWHEAD * math.sin(angle))
        aside = (-HALF_WIDTH_OF_AN_ARROWHEAD * math.sin(angle), HALF_WIDTH_OF_AN_ARROWHEAD * math.cos(angle))
        line = []
        for point in (*points[:-1], foot):
            line += self._larger(*point)
        self._pen.line(line, fill=color, width=round(width * TIMES_LARGER), joint="curve")
        head = (tip, (foot[0] + aside[0], foot[1] + aside[1]), (foot[0] - aside[0], foot[1] - aside[1]))
        self._pen.polygon([tuple(self._larger(*corner)) for corner in head], fill=color)

    def paste(self, picture: Image.Image, left: int, top: int, size: int) -> None:
        """화소가 보이게 키워 붙인다."""
        larger = picture.resize((size * TIMES_LARGER, size * TIMES_LARGER), Image.Resampling.NEAREST)
        self._large.paste(larger, (left * TIMES_LARGER, top * TIMES_LARGER))

    def picture(self) -> Image.Image:
        return self._large.resize((WIDTH_OF_A_PANEL, HEIGHT_OF_A_PANEL), Image.Resampling.LANCZOS)

    @staticmethod
    def _larger(*numbers: float) -> list[float]:
        return [number * TIMES_LARGER for number in numbers]


class Panel(Protocol):
    def picture_at(self, second: float) -> Image.Image: ...


@dataclass(frozen=True)
class WayBetweenTheStates:
    before: int
    after: int
    points: tuple[Point, ...]
    words: str
    place_of_the_words: Point


PLACES_OF_THE_STATES = {
    STARTING: Rectangle(8, 24, 178, 100),
    READY: Rectangle(236, 24, 406, 100),
    RUNNING: Rectangle(464, 24, 634, 100),
    STOPPED: Rectangle(8, 270, 178, 346),
    RECOVERING: Rectangle(236, 270, 406, 346),
}
NAMES_OF_THE_STATES = {
    STARTING: "STARTING\n켜는 중",
    READY: "READY\n준비됨",
    RUNNING: "RUNNING\n정책이 움직임",
    STOPPED: "STOPPED\n사람을 기다림",
    RECOVERING: "RECOVERING\n되살리는 중",
}
COLORS_OF_THE_STATES = {STARTING: SLATE, READY: GREEN, RUNNING: BLUE, STOPPED: ORANGE, RECOVERING: RED}
WAYS = (
    WayBetweenTheStates(STARTING, READY, ((178, 62), (236, 62)), "모두\n멀쩡", (207, 40)),
    WayBetweenTheStates(READY, RUNNING, ((406, 48), (464, 48)), "맡김", (435, 34)),
    WayBetweenTheStates(RUNNING, READY, ((464, 78), (406, 78)), "쉼", (435, 92)),
    WayBetweenTheStates(READY, RECOVERING, ((300, 100), (300, 270)), "고장", (276, 172)),
    WayBetweenTheStates(RECOVERING, READY, ((350, 270), (350, 100)), "모두\n멀쩡", (378, 172)),
    WayBetweenTheStates(RUNNING, RECOVERING, ((520, 100), (520, 308), (406, 308)), "고장", (496, 172)),
    WayBetweenTheStates(STARTING, STOPPED, ((60, 100), (60, 270)), "멈춤", (34, 172)),
    WayBetweenTheStates(STOPPED, STARTING, ((116, 270), (116, 100)), "풀기\n(reset)", (150, 172)),
    WayBetweenTheStates(READY, STOPPED, ((246, 100), (168, 270)), "멈춤", (226, 200)),
    WayBetweenTheStates(RECOVERING, STOPPED, ((236, 308), (178, 308)), "멈춤", (207, 292)),
    WayBetweenTheStates(RUNNING, STOPPED, ((590, 100), (590, 384), (93, 384), (93, 346)), "멈춤", (340, 370)),
)
SECONDS_A_WAY_STAYS_LIT = 1.2


class PanelOfTheStates:
    def __init__(self, part: PartOfARecording) -> None:
        self._part = part

    def picture_at(self, second: float) -> Image.Image:
        pen = PenOfAPanel()
        place = self._part.state_at(second)
        now = int(self._part.states[place])
        way_just_taken = self._way_just_taken(place, second)
        for way in WAYS:
            color, width = GRAY, 2.0
            if way is way_just_taken:
                color, width = YELLOW, 5.0
            pen.arrow(way.points, color, width)
        for way in WAYS:
            color = LIGHT_GRAY
            if way is way_just_taken:
                color = YELLOW
            pen.words(way.place_of_the_words, way.words, 14, color, is_bold=way is way_just_taken)
        for state, box in PLACES_OF_THE_STATES.items():
            fill, outline = LESS_DARK, GRAY
            if state == now:
                fill, outline = COLORS_OF_THE_STATES[state], WHITE
            pen.box(box, fill, outline)
            pen.words(box.middle(), NAMES_OF_THE_STATES[state], 18, WHITE, is_bold=state == now)
        pen.words((320, 412), f"까닭: {self._part.reasons[place]}", 18, WHITE)
        return pen.picture()

    def _way_just_taken(self, place: int, second: float) -> WayBetweenTheStates | None:
        """감독은 상태가 바뀌지 않아도 알린다. 지금 상태가 시작된 곳까지 거슬러 가서 앞의 상태를 찾는다."""
        now = self._part.states[place]
        start = place
        while start > 0 and self._part.states[start - 1] == now:
            start -= 1
        if start == 0 or second - self._part.seconds_of_the_states[start] > SECONDS_A_WAY_STAYS_LIT:
            return None
        for way in WAYS:
            if way.before == self._part.states[start - 1] and way.after == now:
                return way
        return None


@dataclass(frozen=True)
class FlowBetweenTheNodes:
    """화살표 하나: 어느 토픽의 메시지가 어디서 어디로 가는가. 정책이 쉬는 동안에는 오지 않는 것도 있다."""

    name: str
    points: tuple[Point, ...]
    place_of_the_words: Point
    is_quiet_when_resting: bool


BOX_OF_THE_SIMULATION = Rectangle(8, 296, 192, 372)
BOX_OF_THE_CONTROL = Rectangle(236, 296, 420, 372)
BOX_OF_THE_POLICY = Rectangle(464, 296, 632, 372)
BOX_OF_THE_SUPERVISOR = Rectangle(200, 128, 384, 196)
BOX_OF_THE_MOVER = Rectangle(448, 128, 632, 196)
FLOWS = {
    "pictures": FlowBetweenTheNodes(
        "그림", ((100, 372), (100, 412), (548, 412), (548, 372)), (324, 396), is_quiet_when_resting=False
    ),
    "reports": FlowBetweenTheNodes("보고", ((420, 316), (464, 316)), (442, 280), is_quiet_when_resting=False),
    "targets": FlowBetweenTheNodes("목표", ((464, 350), (420, 350)), (442, 384), is_quiet_when_resting=True),
    "targets of the mover": FlowBetweenTheNodes(
        "목표", ((490, 196), (400, 296)), (494, 246), is_quiet_when_resting=True
    ),
    "health": FlowBetweenTheNodes("보고", ((290, 296), (290, 196)), (238, 246), is_quiet_when_resting=False),
}
# 이 상태에서는 정책이 쉬는 것이 정상이다. 옮기는 노드는 언제든 쉴 수 있다.
STATES_IN_WHICH_THE_POLICY_RESTS = (STARTING, READY, STOPPED)


class PanelOfTheNodes:
    def __init__(self, part: PartOfARecording) -> None:
        self._part = part
        self._seconds_of = {
            "pictures": part.seconds_of_the_top_pictures,
            "reports": part.seconds_of_the_reports,
            "targets": part.seconds_of_the_targets_of_the_policy,
            "targets of the mover": part.seconds_of_the_targets_of_the_mover,
            "health": part.seconds_of_the_reports,
        }

    def picture_at(self, second: float) -> Image.Image:
        pen = PenOfAPanel()
        state = int(self._part.states[self._part.state_at(second)])
        self._draw_the_nodes(pen, state)
        pen.arrow(((192, 334), (236, 334)), GREEN, 4.0)
        pen.arrow(((236, 334), (192, 334)), GREEN, 4.0)
        pen.words((214, 280), "모터의\n바이트", 14, LIGHT_GRAY)
        for key, flow in FLOWS.items():
            count = messages_in_the_last_second(self._seconds_of[key], second)
            color, words = GREEN, f"{flow.name} {count}/초"
            if count == 0:
                color, words = RED, f"{flow.name} 끊김"
                if self._may_be_quiet(key, state):
                    color, words = GRAY, f"{flow.name} 쉼"
            pen.arrow(flow.points, color, 4.0)
            color_of_the_words = WHITE
            if color == RED:
                color_of_the_words = LIGHT_RED
            pen.words(flow.place_of_the_words, words, 16, color_of_the_words, is_bold=True)
        return pen.picture()

    @staticmethod
    def _may_be_quiet(key: str, state: int) -> bool:
        if key == "targets":
            return state in STATES_IN_WHICH_THE_POLICY_RESTS
        return FLOWS[key].is_quiet_when_resting

    def _draw_the_nodes(self, pen: PenOfAPanel, state: int) -> None:
        pen.box(BOX_OF_THE_SIMULATION, LESS_DARK, GRAY)
        pen.words(BOX_OF_THE_SIMULATION.middle(), "시뮬레이션\n모터 6대, 카메라 2대", 15, WHITE)
        pen.box(BOX_OF_THE_CONTROL, LESS_DARK, GRAY)
        pen.words(BOX_OF_THE_CONTROL.middle(), "드라이버와 제어기\nC++, 1초에 100번", 15, WHITE)
        pen.box(BOX_OF_THE_POLICY, LESS_DARK, GRAY)
        pen.words(BOX_OF_THE_POLICY.middle(), "정책(추론)\nPython, 30번", 15, WHITE)
        pen.box(BOX_OF_THE_SUPERVISOR, COLORS_OF_THE_STATES[state], WHITE)
        pen.words(
            BOX_OF_THE_SUPERVISOR.middle(), "감독(C++, 50번)\n" + NAMES_OF_THE_STATES[state].split("\n")[1], 16, WHITE
        )
        pen.box(BOX_OF_THE_MOVER, LESS_DARK, GRAY)
        pen.words(BOX_OF_THE_MOVER.middle(), "옮기는 노드(Python)\n시작 자세로 갈 때만", 15, WHITE)
        pen.words((328, 40), "초록 화살표: 메시지가 오는 중    빨강: 와야 하는데 오지 않음    회색: 쉼", 16, LIGHT_GRAY)
        pen.words((328, 70), "숫자: 지난 1초 동안 온 수", 16, LIGHT_GRAY)


SIZE_OF_A_PICTURE = 300


class PanelOfTheEyes:
    def __init__(self, part: PartOfARecording) -> None:
        self._part = part

    def picture_at(self, second: float) -> Image.Image:
        pen = PenOfAPanel()
        pictures = (
            (12, "위쪽 카메라(96x96)", self._part.seconds_of_the_top_pictures, self._part.top_pictures),
            (328, "손목 카메라(64x64)", self._part.seconds_of_the_wrist_pictures, self._part.wrist_pictures),
        )
        for left, words, seconds, frames in pictures:
            pen.words((left + SIZE_OF_A_PICTURE / 2, 18), words, 18, WHITE, is_bold=True)
            pen.paste(Image.fromarray(frames[place_at(seconds, second)]), left, 36, SIZE_OF_A_PICTURE)
        words = "정책이 받는 것은 이 그림 두 장과 관절 여섯 개의 각도뿐이다.\n블록이 어디 있는지는 알려 주지 않는다."
        pen.words((320, 376), words, 18, LIGHT_GRAY)
        return pen.picture()


@dataclass(frozen=True)
class LeafOfTheTree:
    place: Rectangle
    words: str


# 준비하기의 잎 둘은 나무의 두 곳에 있다. 블록을 놓기 전의 것과, '세 번까지 다시' 아래의 것이다.
LEAVES_AT_FIRST = {
    "SystemIsReady": LeafOfTheTree(Rectangle(10, 160, 98, 212), "멀쩡할 때까지\n기다림"),
    "MoveToTheStartPose": LeafOfTheTree(Rectangle(106, 160, 194, 212), "시작 자세로\n감"),
    "PutANewBlock": LeafOfTheTree(Rectangle(214, 92, 314, 144), "블록을\n놓음"),
}
LEAVES_THAT_REPEAT = {
    "SystemIsReady": LeafOfTheTree(Rectangle(262, 296, 350, 348), "멀쩡할 때까지\n기다림"),
    "MoveToTheStartPose": LeafOfTheTree(Rectangle(358, 296, 446, 348), "시작 자세로\n감"),
    "BlockIsInTheBox": LeafOfTheTree(Rectangle(462, 296, 540, 348), "이미 상자\n안인가"),
    "PolicyPutsTheBlockIntoTheBox": LeafOfTheTree(Rectangle(548, 296, 634, 348), "정책이\n집어 넣음"),
}
BRANCHES = (
    (Rectangle(240, 10, 400, 46), "차례로 모두"),
    (Rectangle(10, 92, 194, 128), "준비하기(차례로)"),
    (Rectangle(400, 92, 600, 128), "세 번까지 다시"),
    (Rectangle(400, 160, 600, 196), "차례로 모두"),
    (Rectangle(262, 228, 446, 264), "준비하기(차례로)"),
    (Rectangle(462, 228, 634, 264), "하나라도 되면"),
)
LINES_OF_THE_TREE = (
    ((320, 46), (102, 92)),
    ((320, 46), (264, 92)),
    ((320, 46), (500, 92)),
    ((102, 128), (54, 160)),
    ((102, 128), (150, 160)),
    ((500, 128), (500, 160)),
    ((500, 196), (354, 228)),
    ((500, 196), (548, 228)),
    ((354, 264), (306, 296)),
    ((354, 264), (402, 296)),
    ((548, 264), (501, 296)),
    ((548, 264), (591, 296)),
)
LEAF_THAT_ENDS_THE_WORK = "PolicyPutsTheBlockIntoTheBox"
LEAF_THAT_STARTS_AGAIN = "SystemIsReady"
LEAF_BEFORE_THE_REPEATED_ONES = "PutANewBlock"


@dataclass(frozen=True)
class SpanOfALeaf:
    """잎 하나가 일한 동안과 그 결과."""

    leaf: LeafOfTheTree
    attempt: int
    first_second: float
    last_second: float
    is_success: bool


def spans_of_the_leaves(part: PartOfARecording) -> list[SpanOfALeaf]:
    """잎이 일을 시작한 소식들에서 끝난 때와 결과를 알아낸다.

    트리는 되면 다음 잎으로 가고, 안 되면 준비하기의 첫 잎(멀쩡할 때까지 기다림)으로 돌아간다. 그러므로 뒤에 온 잎이
    그것이면 앞의 잎은 안 된 것이다. 블록을 놓은 바로 뒤에 오는 것만은 차례대로 간 것이다.
    """
    spans = []
    leaves = LEAVES_AT_FIRST
    names = [str(name) for name in part.leaves]
    for place, name in enumerate(names):
        if place > 0 and names[place - 1] == LEAF_BEFORE_THE_REPEATED_ONES:
            leaves = LEAVES_THAT_REPEAT
        last_second = part.last_second()
        is_success = part.second_when_the_block_stayed_in_the_box() is not None
        if place + 1 < len(names):
            last_second = float(part.seconds_of_the_leaves[place + 1])
            goes_back = names[place + 1] == LEAF_THAT_STARTS_AGAIN
            is_success = not goes_back or name == LEAF_BEFORE_THE_REPEATED_ONES
        elif name == LEAF_THAT_ENDS_THE_WORK and is_success:
            last_second = part.second_when_the_block_stayed_in_the_box()
        spans.append(
            SpanOfALeaf(
                leaves[name],
                int(part.attempts[place]),
                float(part.seconds_of_the_leaves[place]),
                last_second,
                is_success,
            )
        )
    return spans


class PanelOfTheTree:
    def __init__(self, part: PartOfARecording) -> None:
        self._spans = spans_of_the_leaves(part)

    def picture_at(self, second: float) -> Image.Image:
        pen = PenOfAPanel()
        for start, end in LINES_OF_THE_TREE:
            pen.arrow((start, end), GRAY, 2.0)
        for place, words in BRANCHES:
            pen.box(place, DARK, GRAY)
            pen.words(place.middle(), words, 16, LIGHT_GRAY)
        attempt = 0
        for leaf in (*LEAVES_AT_FIRST.values(), *LEAVES_THAT_REPEAT.values()):
            fill, outline = LESS_DARK, GRAY
            span = self._last_span_of(leaf, second)
            if span is not None:
                fill, outline = color_of_the_span(span, second), WHITE
                attempt = max(attempt, span.attempt)
            pen.box(leaf.place, fill, outline)
            pen.words(leaf.place.middle(), leaf.words, 14, WHITE, is_bold=span is not None)
        if attempt > 0:
            pen.words((500, 74), f"지금 {attempt}번째", 17, YELLOW, is_bold=True)
        pen.words((320, 386), "잎의 색: 파랑은 하는 중, 초록은 됨, 빨강은 안 됨, 회색은 아직", 16, LIGHT_GRAY)
        pen.words((320, 412), "안 되면 '세 번까지 다시'가 준비하기부터 다시 한다", 16, LIGHT_GRAY)
        return pen.picture()

    def _last_span_of(self, leaf: LeafOfTheTree, second: float) -> SpanOfALeaf | None:
        found = None
        for span in self._spans:
            if span.leaf is leaf and span.first_second <= second:
                found = span
        return found


def color_of_the_span(span: SpanOfALeaf, second: float) -> Color:
    if second < span.last_second:
        return BLUE
    if span.is_success:
        return GREEN
    return RED
