"""이미 만들어진 영상에 설명을 붙인다: 앞뒤의 설명 화면, 때마다의 글과 색, 화면에 있는 것의 풀이.

다시 돌려 그릴 수 없는 영상(빌린 서버에서 만든 것 따위)에 쓴다. 정책을 다시 돌릴 수 있으면
make_the_explained_videos_of_the_reach_policies.py가 낫다. 그쪽은 판정을 스텝마다 계산한다.
여기의 글은 사람이 기록을 보고 목록 파일에 적은 것이고, 영상에서 잰 것이 아니다.

실행: python put_an_explanation_on_a_video.py --list explanations_of_other_videos.json --folder ../results
        [--only <파일 이름의 일부>] [--output-folder <폴더>]
"""

import argparse
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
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
    lines_that_fit,
    regular_font,
)
from PIL import Image, ImageDraw

COLORS = {"green": GREEN, "red": RED, "blue": BLUE, "gray": LESS_DARK}
HEIGHT_OF_THE_TOP_STRIP = 84
WIDTH_BESIDE_THE_LEGEND = 960
HEIGHT_OF_THE_STATE = 56
ASPECT_OF_A_WIDE_PICTURE = 2.5


@dataclass(frozen=True)
class TextOfATime:
    """영상의 몇 초부터(원래 영상의 시간) 화면에 적을 글과 색."""

    start: float
    text: str
    color: str


@dataclass(frozen=True)
class VideoToExplain:
    """목록 파일의 한 항목. rows와 results는 [이름표, 색, 글]의 줄들이고, legend는 화면에 있는 것의 풀이다."""

    source: str
    file: str
    heading: str
    look_at: str
    rows: list[list[str]]
    legend: list[str]
    times: list[TextOfATime]
    results: list[list[str]]
    speed: float = 1.0
    rows_to_cut_at_the_bottom: int = 0


def videos_in_the_list(file_of_the_list: Path) -> list[VideoToExplain]:
    videos = []
    for item in json.loads(file_of_the_list.read_text(encoding="utf-8")):
        values = dict(item)
        values["times"] = [TextOfATime(**text) for text in item["times"]]
        videos.append(VideoToExplain(**values))
    return videos


def size_of_the_video(file_of_the_video: Path) -> tuple[int, int]:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height"]
    command += ["-of", "csv=p=0", str(file_of_the_video)]
    answer = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    width, height = answer.split(",")[:2]
    return int(width), int(height)


def pictures_of(video: VideoToExplain, file_of_the_source: Path, size: tuple[int, int]) -> Iterator[Image.Image]:
    """원래 영상을 1초에 30장으로 읽는다. speed가 0.5이면 절반 빠르기로 읽는다."""
    width, height = size
    steps = [f"setpts=PTS/{video.speed}", f"fps={FRAMES_PER_SECOND}"]
    if video.rows_to_cut_at_the_bottom > 0:
        steps.insert(0, f"crop=iw:ih-{video.rows_to_cut_at_the_bottom}:0:0")
    steps.append(f"scale={width}:{height}:flags=lanczos")
    command = ["ffmpeg", "-v", "error", "-i", str(file_of_the_source), "-vf", ",".join(steps)]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    reader = subprocess.Popen(command, stdout=subprocess.PIPE)
    bytes_of_a_picture = width * height * 3
    content = reader.stdout.read(bytes_of_a_picture)
    while len(content) == bytes_of_a_picture:
        yield Image.frombytes("RGB", size, content)
        content = reader.stdout.read(bytes_of_a_picture)
    reader.stdout.close()
    reader.wait()


def card_with(heading: str, rows: list[list[str]]) -> numpy.ndarray:
    return card(heading, [RowOfACard(label, COLORS[color], text) for label, color, text in rows])


def background(video: VideoToExplain, box_of_the_legend: tuple[int, int, int]) -> Image.Image:
    """영상의 둘레: 제목, 볼 곳, 화면에 있는 것의 풀이."""
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 8), video.heading, fill=WHITE, font=bold_font(27))
    pen.text((14, 47), "볼 곳: " + video.look_at, fill=YELLOW, font=regular_font(21))
    left, top, width = box_of_the_legend
    pen.text((left, top), "화면에 있는 것", fill=YELLOW, font=bold_font(20))
    top += 34
    for text in video.legend:
        for line in lines_that_fit(text, regular_font(19), width):
            pen.text((left, top), line, fill=WHITE, font=regular_font(19))
            top += 27
        top += 9
    return picture


def text_of_now(video: VideoToExplain, seconds: float) -> TextOfATime:
    now = video.times[0]
    for text in video.times:
        if seconds >= text.start:
            now = text
    return now


def explain(video: VideoToExplain, folder: Path, folder_of_the_output: Path) -> None:
    file_of_the_source = folder / video.source
    width, height = size_of_the_video(file_of_the_source)
    height -= video.rows_to_cut_at_the_bottom
    width_on_the_screen = WIDTH_BESIDE_THE_LEGEND
    if width / height > ASPECT_OF_A_WIDE_PICTURE:
        width_on_the_screen = WIDTH_OF_THE_VIDEO
    height_on_the_screen = round(width_on_the_screen * height / width / 2) * 2
    top_of_the_state = HEIGHT_OF_THE_TOP_STRIP + height_on_the_screen + 12
    box_of_the_legend = (WIDTH_BESIDE_THE_LEGEND + 16, HEIGHT_OF_THE_TOP_STRIP + 4, 290)
    if width_on_the_screen == WIDTH_OF_THE_VIDEO:
        box_of_the_legend = (14, top_of_the_state + HEIGHT_OF_THE_STATE + 16, WIDTH_OF_THE_VIDEO - 28)
    around = background(video, box_of_the_legend)

    file_of_the_video = folder_of_the_output / video.file
    file_of_the_video.parent.mkdir(parents=True, exist_ok=True)
    film = ExplainedVideo(file_of_the_video)
    film.add(card_with(video.heading, video.rows), SECONDS_OF_THE_FIRST_CARD)
    size = (width_on_the_screen, height_on_the_screen)
    for number, picture in enumerate(pictures_of(video, file_of_the_source, size)):
        frame = around.copy()
        frame.paste(picture, (0, HEIGHT_OF_THE_TOP_STRIP))
        now = text_of_now(video, number / FRAMES_PER_SECOND * video.speed)
        box = (4, top_of_the_state, width_on_the_screen - 4, top_of_the_state + HEIGHT_OF_THE_STATE)
        draw_a_filled_label(ImageDraw.Draw(frame), box, now.text, COLORS[now.color], bold_font(25))
        film.add(numpy.asarray(frame))
    film.add(card_with("결과: " + video.heading, video.results), SECONDS_OF_THE_LAST_CARD)
    film.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="이미 있는 영상에 설명을 붙인다.")
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True, help="목록의 source가 있는 폴더")
    parser.add_argument("--only", default="")
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args()
    for video in videos_in_the_list(arguments.list):
        if arguments.only in video.file:
            explain(video, arguments.folder, arguments.output_folder)


if __name__ == "__main__":
    main()
