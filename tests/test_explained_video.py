"""설명이 들어간 영상의 부품: 줄 나누기, 때에 맞는 글, 목록 파일이 가리키는 정책이 있는지."""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from explained_video import lines_that_fit  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
from make_the_explained_videos_of_the_reach_policies import videos_in_the_list  # noqa: E402  위와 같은 이유다.
from PIL import ImageFont  # noqa: E402  위와 같은 이유다.
from put_an_explanation_on_a_video import TextOfATime, VideoToExplain, text_of_now  # noqa: E402  위와 같은 이유다.
from put_an_explanation_on_a_video import (  # noqa: E402  위와 같은 이유다.
    videos_in_the_list as other_videos_in_the_list,
)
from so101_reach_policy import NAME_OF_THE_POLICY_FILE  # noqa: E402  위와 같은 이유다.

FOLDER_OF_THE_REPOSITORY = Path(__file__).resolve().parent.parent
FOLDER_OF_THE_LISTS = FOLDER_OF_THE_REPOSITORY / "reinforcement_learning"


def test_no_line_is_wider_than_asked_and_no_word_is_lost() -> None:
    font = ImageFont.load_default(size=20)
    text = "the gripper point stops before the target and the label turns red"
    lines = lines_that_fit(text, font, width=200)
    assert len(lines) > 1
    assert " ".join(lines) == text
    for line in lines:
        assert font.getlength(line) <= 200


def test_the_text_changes_at_its_time() -> None:
    times = [TextOfATime(0.0, "first", "blue"), TextOfATime(2.0, "second", "green")]
    video = VideoToExplain("a.mp4", "b.mp4", "", "", [], [], times, [])
    assert text_of_now(video, 1.9).text == "first"
    assert text_of_now(video, 2.0).text == "second"


def test_every_policy_of_the_list_is_in_the_repository() -> None:
    videos = videos_in_the_list(FOLDER_OF_THE_LISTS / "explained_videos_of_the_reach_policies.json")
    assert videos
    for video in videos:
        for policy in video.policies:
            assert (FOLDER_OF_THE_REPOSITORY / "results" / policy.folder / NAME_OF_THE_POLICY_FILE).is_file()


def test_the_other_list_can_be_read() -> None:
    videos = other_videos_in_the_list(FOLDER_OF_THE_LISTS / "explanations_of_other_videos.json")
    assert videos
    for video in videos:
        assert video.times[0].start == 0
