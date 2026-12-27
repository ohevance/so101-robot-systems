"""설명이 들어간 영상을 만드는 데 쓰는 부품: 앞뒤의 설명 화면, 판정의 색, 글, ffmpeg로 쓰기.

영상만 보고도 무엇을 하는지, 무엇이 정상이고 무엇이 문제인지 알 수 있게 하는 것이 목적이다. 그래서 이렇게 한다.
  1. 첫 화면에 무엇을 하는 영상인지, 정상이면 어떻게 보이는지, 어디를 볼지를 적는다.
  2. 판정은 색으로 보인다: 초록은 정상, 빨강은 문제, 파랑은 하는 중이다. 색과 함께 글도 적는다.
  3. 마지막 화면에 결과를 적는다.

글이 한글이라 한글 글꼴이 있어야 한다. Noto Sans CJK(Ubuntu: sudo apt install fonts-noto-cjk)를 먼저 찾고,
없으면 WSL에서 보이는 Windows의 맑은 고딕을 쓴다.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy
from PIL import Image, ImageDraw, ImageFont

WIDTH_OF_THE_VIDEO = 1280
HEIGHT_OF_THE_VIDEO = 720
FRAMES_PER_SECOND = 30
SECONDS_OF_THE_FIRST_CARD = 6.0
SECONDS_OF_THE_LAST_CARD = 5.0
SECONDS_TO_WAIT_FOR_FFMPEG = 300

# 글꼴 파일 하나에 여러 나라의 글꼴이 들어 있으면 그 가운데 한국어의 번호를 함께 적는다.
BOLD_FONTS = (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1), ("/mnt/c/Windows/Fonts/malgunbd.ttf", 0))
REGULAR_FONTS = (("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1), ("/mnt/c/Windows/Fonts/malgun.ttf", 0))

WHITE = (255, 255, 255)
LIGHT_GRAY = (200, 204, 210)
DARK = (22, 24, 28)
LESS_DARK = (44, 48, 55)
GREEN = (24, 135, 70)
LIGHT_GREEN = (120, 225, 150)
RED = (200, 40, 40)
LIGHT_RED = (255, 130, 120)
BLUE = (45, 95, 170)
YELLOW = (255, 214, 90)

LEFT_EDGE_OF_A_CARD = 70
WIDTH_OF_A_LABEL_ON_A_CARD = 190
TOP_OF_THE_HEADING_ON_A_CARD = 56
TOP_OF_THE_ROWS_ON_A_CARD = 170
SPACE_BETWEEN_THE_LINES = 12
SPACE_BETWEEN_THE_ROWS = 24
SIZE_OF_THE_HEADING = 42
SIZE_OF_THE_ROWS = 29


@dataclass(frozen=True)
class RowOfACard:
    """설명 화면의 한 줄: 왼쪽의 이름표(색 상자)와 오른쪽의 글."""

    label: str
    color: tuple[int, int, int]
    text: str


def first_font_on_this_pc(candidates: tuple[tuple[str, int], ...], size: int) -> ImageFont.FreeTypeFont:
    for file_of_the_font, index in candidates:
        if Path(file_of_the_font).is_file():
            return ImageFont.truetype(file_of_the_font, size=size, index=index)
    message = "한글 글꼴을 찾지 못했습니다. Ubuntu에서는 sudo apt install fonts-noto-cjk 로 설치합니다."
    raise FileNotFoundError(message)


def bold_font(size: int) -> ImageFont.FreeTypeFont:
    return first_font_on_this_pc(BOLD_FONTS, size)


def regular_font(size: int) -> ImageFont.FreeTypeFont:
    return first_font_on_this_pc(REGULAR_FONTS, size)


def lines_that_fit(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """글을 띄어쓰기에서 나눠, 주어진 폭에 들어가는 줄들로 만든다."""
    lines = []
    line = ""
    for word in text.split():
        longer_line = (line + " " + word).strip()
        if line and font.getlength(longer_line) > width:
            lines.append(line)
            line = word
        else:
            line = longer_line
    lines.append(line)
    return lines


def draw_a_filled_label(
    pen: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
) -> None:
    """색을 채운 상자 가운데에 흰 글을 쓴다."""
    pen.rounded_rectangle(box, radius=8, fill=color)
    left, top, right, bottom = box
    pen.text(((left + right) / 2, (top + bottom) / 2), text, fill=WHITE, font=font, anchor="mm")


def card(heading: str, rows: list[RowOfACard]) -> numpy.ndarray:
    """설명 화면 한 장. 위에 제목, 그 아래에 이름표와 글의 줄들."""
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    width_of_the_heading = WIDTH_OF_THE_VIDEO - 2 * LEFT_EDGE_OF_A_CARD
    top = TOP_OF_THE_HEADING_ON_A_CARD
    for line in lines_that_fit(heading, bold_font(SIZE_OF_THE_HEADING), width_of_the_heading):
        pen.text((LEFT_EDGE_OF_A_CARD, top), line, fill=WHITE, font=bold_font(SIZE_OF_THE_HEADING))
        top += SIZE_OF_THE_HEADING + SPACE_BETWEEN_THE_LINES
    top = max(top + SPACE_BETWEEN_THE_ROWS, TOP_OF_THE_ROWS_ON_A_CARD)
    left_edge_of_the_text = LEFT_EDGE_OF_A_CARD + WIDTH_OF_A_LABEL_ON_A_CARD + SPACE_BETWEEN_THE_ROWS
    width_of_the_text = WIDTH_OF_THE_VIDEO - LEFT_EDGE_OF_A_CARD - left_edge_of_the_text
    height_of_a_line = SIZE_OF_THE_ROWS + SPACE_BETWEEN_THE_LINES
    for row in rows:
        box = (LEFT_EDGE_OF_A_CARD, top, LEFT_EDGE_OF_A_CARD + WIDTH_OF_A_LABEL_ON_A_CARD, top + height_of_a_line)
        draw_a_filled_label(pen, box, row.label, row.color, bold_font(SIZE_OF_THE_ROWS - 5))
        for line in lines_that_fit(row.text, regular_font(SIZE_OF_THE_ROWS), width_of_the_text):
            pen.text((left_edge_of_the_text, top - 2), line, fill=WHITE, font=regular_font(SIZE_OF_THE_ROWS))
            top += height_of_a_line
        top += SPACE_BETWEEN_THE_ROWS
    return numpy.asarray(picture)


class ExplainedVideo:
    """그림을 한 장씩 받아 H.264 MP4로 쓴다. 같은 그림을 여러 장 써서 화면을 멈춰 둘 수 있다."""

    def __init__(self, file_of_the_video: Path) -> None:
        self.file_of_the_video = file_of_the_video
        self.number_of_frames = 0
        size = f"{WIDTH_OF_THE_VIDEO}x{HEIGHT_OF_THE_VIDEO}"
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size]
        command += ["-r", str(FRAMES_PER_SECOND), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart", str(file_of_the_video)]
        self.ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, picture: numpy.ndarray, seconds: float = 1.0 / FRAMES_PER_SECOND) -> None:
        """그림을 주어진 시간만큼 보인다. 시간을 주지 않으면 한 장이다."""
        content = picture.tobytes()
        for _ in range(max(1, round(seconds * FRAMES_PER_SECOND))):
            self.ffmpeg.stdin.write(content)
            self.number_of_frames += 1

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        exit_code = self.ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
        if exit_code != 0:
            message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code})."
            raise RuntimeError(message)
        seconds = self.number_of_frames / FRAMES_PER_SECOND
        print(f"[영상] 저장: {self.file_of_the_video} ({seconds:.1f}초)")
