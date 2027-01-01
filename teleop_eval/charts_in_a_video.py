"""영상의 한 장마다 그리는 그래프의 부품: 시간에 따른 값의 줄, 지금을 가리키는 줄, 고장 난 때 같은 순간의 표시.

값의 줄은 한 번만 그려 두고, 장마다 그 위에 지금의 자리만 더 그린다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from explained_video import DARK, LESS_DARK, LIGHT_GRAY, WHITE, bold_font, regular_font
from numpy.typing import NDArray
from PIL import Image, ImageDraw

Color = tuple[int, int, int]
# 줄을 매끄럽게 하려고 크게 그려 줄인다.
TIMES_LARGER = 3
SHARE_LEFT_FREE_ABOVE_AND_BELOW = 0.12
SMALLEST_RANGE = 1e-6
SECONDS_WITHOUT_A_VALUE = 0.15
SIZE_OF_THE_WORDS = 18
HEIGHT_OF_THE_NAMES = 26


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    def width(self) -> int:
        return self.right - self.left

    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class LineOfAChart:
    seconds: NDArray[numpy.float64]
    values: NDArray[numpy.float64]
    color: Color
    name: str
    width: int = 3


@dataclass(frozen=True)
class MomentOnAChart:
    second: float
    color: Color
    words: str


class ChartOverTime:
    """첫 초부터 끝 초까지의 그래프 하나. 줄의 이름은 box의 바로 위에 적는다.

    세로의 눈금은 보이는 값에 맞춘다. 0부터 보여야 하는 것(센 수)은 range_to_show로 준다.
    """

    def __init__(
        self,
        box: Box,
        first_second: float,
        last_second: float,
        lines: Sequence[LineOfAChart],
        moments: Sequence[MomentOnAChart],
        unit: str,
        range_to_show: tuple[float, float] | None = None,
    ) -> None:
        self._box = box
        self._unit = unit
        self._names = [(line.name, line.color) for line in lines]
        self._first_second = first_second
        self._last_second = last_second
        if range_to_show is None:
            range_to_show = self._range_of(lines)
        self._lowest, self._highest = range_to_show
        self._background = self._drawn(lines, moments)

    def draw_on(self, picture: Image.Image, second: float) -> None:
        picture.paste(self._background, (self._box.left, self._box.top))
        pen = ImageDraw.Draw(picture)
        place = self._box.left + self._across(second)
        pen.line((place, self._box.top, place, self._box.bottom), fill=WHITE, width=3)
        self._write_the_names_above(pen)

    def _write_the_names_above(self, pen: ImageDraw.ImageDraw) -> None:
        font = regular_font(SIZE_OF_THE_WORDS)
        left, top = self._box.left, self._box.top - HEIGHT_OF_THE_NAMES
        for name, color in self._names:
            pen.line((left, top + 12, left + 26, top + 12), fill=color, width=4)
            pen.text((left + 32, top), name, fill=LIGHT_GRAY, font=font)
            left += 62 + round(font.getlength(name))

    def _range_of(self, lines: Sequence[LineOfAChart]) -> tuple[float, float]:
        shown = []
        for line in lines:
            is_shown = (line.seconds >= self._first_second) & (line.seconds <= self._last_second)
            shown.append(line.values[is_shown])
        values = numpy.concatenate(shown)
        free = SHARE_LEFT_FREE_ABOVE_AND_BELOW * max(float(numpy.ptp(values)), SMALLEST_RANGE)
        return float(values.min()) - free, float(values.max()) + free

    def _across(self, second: float) -> int:
        share = (second - self._first_second) / (self._last_second - self._first_second)
        return round(min(max(share, 0.0), 1.0) * (self._box.width() - 1))

    def _down(self, value: float) -> float:
        share = (value - self._lowest) / (self._highest - self._lowest)
        return (1.0 - share) * (self._box.height() - 1)

    def _drawn(self, lines: Sequence[LineOfAChart], moments: Sequence[MomentOnAChart]) -> Image.Image:
        width, height = self._box.width(), self._box.height()
        large = Image.new("RGB", (width * TIMES_LARGER, height * TIMES_LARGER), LESS_DARK)
        pen = ImageDraw.Draw(large)
        for line in lines:
            for points in self._pieces_of(line):
                pen.line(points, fill=line.color, width=line.width * TIMES_LARGER, joint="curve")
        picture = large.resize((width, height), Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(picture)
        for moment in moments:
            place = self._across(moment.second)
            pen.line((place, 0, place, height), fill=moment.color, width=2)
            self._write_beside(pen, place, moment)
        self._write_the_range(pen)
        return picture

    def _pieces_of(self, line: LineOfAChart) -> list[list[tuple[float, float]]]:
        """값이 오지 않은 동안은 잇지 않는다. 케이블이 빠진 사이를 곧은 줄로 이으면 온 것처럼 보인다."""
        is_shown = (line.seconds >= self._first_second) & (line.seconds <= self._last_second)
        pieces: list[list[tuple[float, float]]] = [[]]
        before = None
        for second, value in zip(line.seconds[is_shown], line.values[is_shown], strict=True):
            if before is not None and second - before > SECONDS_WITHOUT_A_VALUE:
                pieces.append([])
            pieces[-1].append((self._across(second) * TIMES_LARGER, self._down(value) * TIMES_LARGER))
            before = second
        return pieces

    def _write_beside(self, pen: ImageDraw.ImageDraw, place: int, moment: MomentOnAChart) -> None:
        font = bold_font(SIZE_OF_THE_WORDS)
        left = place + 6
        if left + font.getlength(moment.words) > self._box.width():
            left = place - 6 - round(font.getlength(moment.words))
        top = self._box.height() - 26
        pen.rectangle((left - 3, top - 1, left + font.getlength(moment.words) + 3, top + 23), fill=DARK)
        pen.text((left, top), moment.words, fill=moment.color, font=font)

    def _write_the_range(self, pen: ImageDraw.ImageDraw) -> None:
        """세로의 끝 값. 보이는 폭이 좁으면 작은 움직임도 크게 보이므로 함께 적는다."""
        font = regular_font(SIZE_OF_THE_WORDS)
        for value, top in ((self._highest, 2), (self._lowest, self._box.height() - 26)):
            words = f"{value:.1f}{self._unit}"
            if value == round(value):
                words = f"{value:.0f}{self._unit}"
            pen.rectangle((0, top, font.getlength(words) + 10, top + 24), fill=DARK)
            pen.text((5, top), words, fill=LIGHT_GRAY, font=font)
