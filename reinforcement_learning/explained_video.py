"""설명이 들어간 영상을 만드는 데 쓰는 기능: 첫 화면과 마지막 화면, 판정의 색, 글, ffmpeg로 저장하기.

영상만 보고도 무엇을 하는지, 무엇이 정상이고 무엇이 문제인지 알 수 있게 하는 것이 목적이다.
  1. 첫 화면에 무엇을 하는 영상인지, 정상이면 어떻게 보이는지, 어디를 봐야 하는지를 적는다.
  2. 판정은 색으로 보여 준다: 초록은 정상, 빨강은 문제, 파랑은 하는 중이다. 색과 함께 글도 적는다.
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
FFMPEG_TIMEOUT_S = 300

# 글꼴 파일 하나에 여러 나라의 글꼴이 들어 있으면 그 가운데 한국어 글꼴의 번호를 함께 적는다.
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

CARD_LEFT = 70
CARD_LABEL_WIDTH = 190
CARD_HEADING_TOP = 56
CARD_ROWS_TOP = 170
SPACE_BETWEEN_LINES = 12
SPACE_BETWEEN_ROWS = 24
HEADING_SIZE = 42
ROW_SIZE = 29


@dataclass(frozen=True)
class RowOfACard:
    """설명 화면의 한 줄: 왼쪽의 이름표(색이 있는 상자)와 오른쪽의 글."""

    label: str
    color: tuple[int, int, int]
    text: str


def first_font_on_this_pc(candidates: tuple[tuple[str, int], ...], size: int) -> ImageFont.FreeTypeFont:
    for font_file, index in candidates:
        if Path(font_file).is_file():
            return ImageFont.truetype(font_file, size=size, index=index)
    message = "한글 글꼴을 찾지 못했습니다. Ubuntu에서는 sudo apt install fonts-noto-cjk 로 설치합니다."
    raise FileNotFoundError(message)


def bold_font(size: int) -> ImageFont.FreeTypeFont:
    return first_font_on_this_pc(BOLD_FONTS, size)


def regular_font(size: int) -> ImageFont.FreeTypeFont:
    return first_font_on_this_pc(REGULAR_FONTS, size)


def lines_that_fit(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """글을 띄어쓰기에서 나눠, 주어진 폭에 들어가는 여러 줄로 만든다."""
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
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(image)
    heading_width = WIDTH_OF_THE_VIDEO - 2 * CARD_LEFT
    top = CARD_HEADING_TOP
    for line in lines_that_fit(heading, bold_font(HEADING_SIZE), heading_width):
        pen.text((CARD_LEFT, top), line, fill=WHITE, font=bold_font(HEADING_SIZE))
        top += HEADING_SIZE + SPACE_BETWEEN_LINES
    top = max(top + SPACE_BETWEEN_ROWS, CARD_ROWS_TOP)
    left_text_edge = CARD_LEFT + CARD_LABEL_WIDTH + SPACE_BETWEEN_ROWS
    text_width = WIDTH_OF_THE_VIDEO - CARD_LEFT - left_text_edge
    line_height = ROW_SIZE + SPACE_BETWEEN_LINES
    for row in rows:
        box = (CARD_LEFT, top, CARD_LEFT + CARD_LABEL_WIDTH, top + line_height)
        draw_a_filled_label(pen, box, row.label, row.color, bold_font(ROW_SIZE - 5))
        for line in lines_that_fit(row.text, regular_font(ROW_SIZE), text_width):
            pen.text((left_text_edge, top - 2), line, fill=WHITE, font=regular_font(ROW_SIZE))
            top += line_height
        top += SPACE_BETWEEN_ROWS
    return numpy.asarray(image)


class ExplainedVideo:
    """이미지를 한 장씩 받아 H.264 MP4로 쓴다. 같은 이미지를 여러 장 써서 화면을 멈춰 둘 수 있다."""

    def __init__(self, video_file: Path) -> None:
        self.video_file = video_file
        self.frame_count = 0
        size = f"{WIDTH_OF_THE_VIDEO}x{HEIGHT_OF_THE_VIDEO}"
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size]
        command += ["-r", str(FRAMES_PER_SECOND), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart", str(video_file)]
        self.ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, image: numpy.ndarray, duration_s: float = 1.0 / FRAMES_PER_SECOND) -> None:
        """이미지를 주어진 시간 동안 보여 준다. 시간을 주지 않으면 한 장만 넣는다."""
        content = image.tobytes()
        for _ in range(max(1, round(duration_s * FRAMES_PER_SECOND))):
            self.ffmpeg.stdin.write(content)
            self.frame_count += 1

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        exit_code = self.ffmpeg.wait(timeout=FFMPEG_TIMEOUT_S)
        if exit_code != 0:
            message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code})."
            raise RuntimeError(message)
        duration_s = self.frame_count / FRAMES_PER_SECOND
        print(f"[영상] 저장: {self.video_file} ({duration_s:.1f}초)")
