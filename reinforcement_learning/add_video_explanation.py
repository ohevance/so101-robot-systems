"""이미 만들어진 영상에 설명을 넣는다: 앞뒤의 설명 화면, 시간에 따라 바뀌는 글과 색, 화면에 보이는 것의 설명.

다시 만들 수 없는 영상(예: 빌린 서버에서 만든 영상)에 쓴다. 정책을 다시 실행할 수 있으면
make_the_explained_videos_of_the_reach_policies.py를 쓰는 것이 낫다. 그쪽은 스텝마다 계산해서 판정을 표시한다.
여기에서 넣는 글은 사람이 기록을 보고 목록 파일에 적은 것이고, 영상에서 측정한 것이 아니다.

실행: python add_video_explanation.py --list explanations_of_other_videos.json --directory ../results
      --output-directory <폴더> [--only <파일 이름의 일부>]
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
TOP_BAR_HEIGHT = 84
VIDEO_WIDTH_BESIDE_LEGEND = 960
CAPTION_HEIGHT = 56
WIDE_VIDEO_ASPECT_RATIO = 2.5


@dataclass(frozen=True)
class Caption:
    """화면에 표시할 글과 색. start_s는 원래 영상에서 이 글을 표시하기 시작하는 시각이다."""

    start_s: float
    text: str
    color: str


@dataclass(frozen=True)
class VideoExplanation:
    """목록 파일의 항목 하나. first_card_rows와 last_card_rows의 한 행은 [이름, 색, 글]이고, legend는 화면에 보이는
    것의 설명이다."""

    source_file: str
    output_file: str
    heading: str
    focus: str
    first_card_rows: list[list[str]]
    legend: list[str]
    captions: list[Caption]
    last_card_rows: list[list[str]]
    playback_speed: float = 1.0
    bottom_crop_px: int = 0


def load_video_explanations(list_path: Path) -> list[VideoExplanation]:
    videos = []
    for entry in json.loads(list_path.read_text(encoding="utf-8")):
        fields = dict(entry)
        fields["captions"] = [Caption(**text) for text in entry["captions"]]
        videos.append(VideoExplanation(**fields))
    return videos


def read_video_size(video_path: Path) -> tuple[int, int]:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height"]
    command += ["-of", "csv=p=0", str(video_path)]
    output_text = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    width, height = output_text.split(",")[:2]
    return int(width), int(height)


def read_video_frames(explanation: VideoExplanation, source_path: Path, size: tuple[int, int]) -> Iterator[Image.Image]:
    """원래 영상을 1초에 30프레임으로 읽는다. playback_speed가 0.5이면 절반의 속도로 재생한다."""
    width, height = size
    filters = [f"setpts=PTS/{explanation.playback_speed}", f"fps={FRAMES_PER_SECOND}"]
    if explanation.bottom_crop_px > 0:
        filters.insert(0, f"crop=iw:ih-{explanation.bottom_crop_px}:0:0")
    filters.append(f"scale={width}:{height}:flags=lanczos")
    command = ["ffmpeg", "-v", "error", "-i", str(source_path), "-vf", ",".join(filters)]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    ffmpeg_process = subprocess.Popen(command, stdout=subprocess.PIPE)
    frame_byte_count = width * height * 3
    frame_bytes = ffmpeg_process.stdout.read(frame_byte_count)
    while len(frame_bytes) == frame_byte_count:
        yield Image.frombytes("RGB", size, frame_bytes)
        frame_bytes = ffmpeg_process.stdout.read(frame_byte_count)
    ffmpeg_process.stdout.close()
    ffmpeg_process.wait()


def make_card(heading: str, rows: list[list[str]]) -> numpy.ndarray:
    return card(heading, [RowOfACard(label, COLORS[color], text) for label, color, text in rows])


def make_background(explanation: VideoExplanation, legend_box: tuple[int, int, int]) -> Image.Image:
    """영상 둘레의 글을 그린다: 제목, 볼 곳, 화면에 보이는 것의 설명."""
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((14, 8), explanation.heading, fill=WHITE, font=bold_font(27))
    draw.text((14, 47), "볼 곳: " + explanation.focus, fill=YELLOW, font=regular_font(21))
    left, top, width = legend_box
    draw.text((left, top), "화면에 보이는 것", fill=YELLOW, font=bold_font(20))
    top += 34
    for text in explanation.legend:
        for line in lines_that_fit(text, regular_font(19), width):
            draw.text((left, top), line, fill=WHITE, font=regular_font(19))
            top += 27
        top += 9
    return image


def get_current_caption(explanation: VideoExplanation, time_s: float) -> Caption:
    caption = explanation.captions[0]
    for text in explanation.captions:
        if time_s >= text.start_s:
            caption = text
    return caption


def render_explained_video(explanation: VideoExplanation, source_directory: Path, output_directory: Path) -> None:
    source_path = source_directory / explanation.source_file
    width, height = read_video_size(source_path)
    height -= explanation.bottom_crop_px
    shown_width = VIDEO_WIDTH_BESIDE_LEGEND
    if width / height > WIDE_VIDEO_ASPECT_RATIO:
        shown_width = WIDTH_OF_THE_VIDEO
    shown_height = round(shown_width * height / width / 2) * 2
    caption_top = TOP_BAR_HEIGHT + shown_height + 12
    legend_box = (VIDEO_WIDTH_BESIDE_LEGEND + 16, TOP_BAR_HEIGHT + 4, 290)
    if shown_width == WIDTH_OF_THE_VIDEO:
        legend_box = (14, caption_top + CAPTION_HEIGHT + 16, WIDTH_OF_THE_VIDEO - 28)
    background_image = make_background(explanation, legend_box)

    video_path = output_directory / explanation.output_file
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video = ExplainedVideo(video_path)
    video.add(make_card(explanation.heading, explanation.first_card_rows), SECONDS_OF_THE_FIRST_CARD)
    size = (shown_width, shown_height)
    for frame_index, image in enumerate(read_video_frames(explanation, source_path, size)):
        frame = background_image.copy()
        frame.paste(image, (0, TOP_BAR_HEIGHT))
        caption = get_current_caption(explanation, frame_index / FRAMES_PER_SECOND * explanation.playback_speed)
        box = (4, caption_top, shown_width - 4, caption_top + CAPTION_HEIGHT)
        draw_a_filled_label(ImageDraw.Draw(frame), box, caption.text, COLORS[caption.color], bold_font(25))
        video.add(numpy.asarray(frame))
    video.add(make_card("결과: " + explanation.heading, explanation.last_card_rows), SECONDS_OF_THE_LAST_CARD)
    video.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="이미 만들어진 영상에 설명을 넣는다.")
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True, help="목록의 source_file이 있는 폴더")
    parser.add_argument("--only", default="")
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    for explanation in load_video_explanations(arguments.list):
        if arguments.only in explanation.output_file:
            render_explained_video(explanation, arguments.directory, arguments.output_directory)


if __name__ == "__main__":
    main()
