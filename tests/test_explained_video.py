"""설명이 들어간 영상을 만드는 코드를 확인한다: 줄 나누기, 시각에 맞는 글, 목록 파일에 적힌 정책이 저장소에 있는지."""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from add_video_explanation import (  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
    Caption,
    VideoExplanation,
    get_current_caption,
    load_video_explanations,
)
from explained_video import lines_that_fit  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
from make_the_explained_videos_of_the_reach_policies import videos_in_the_list  # noqa: E402  위와 같은 이유다.
from PIL import ImageFont  # noqa: E402  위와 같은 이유다.
from so101_reach_policy import NAME_OF_THE_POLICY_FILE  # noqa: E402  위와 같은 이유다.

REPOSITORY_DIRECTORY = Path(__file__).resolve().parent.parent
LIST_DIRECTORY = REPOSITORY_DIRECTORY / "reinforcement_learning"


def test_wrapped_lines_fit_width_and_keep_all_words() -> None:
    font = ImageFont.load_default(size=20)
    text = "the gripper point stops before the target and the label turns red"
    lines = lines_that_fit(text, font, width=200)
    assert len(lines) > 1
    assert " ".join(lines) == text
    for line in lines:
        assert font.getlength(line) <= 200


def test_caption_changes_at_its_start_time() -> None:
    captions = [Caption(0.0, "first", "blue"), Caption(2.0, "second", "green")]
    explanation = VideoExplanation("a.mp4", "b.mp4", "", "", [], [], captions, [])
    assert get_current_caption(explanation, 1.9).text == "first"
    assert get_current_caption(explanation, 2.0).text == "second"


def test_every_listed_policy_is_in_repository() -> None:
    videos = videos_in_the_list(LIST_DIRECTORY / "explained_videos_of_the_reach_policies.json")
    assert videos
    for video in videos:
        for policy in video.policies:
            assert (REPOSITORY_DIRECTORY / "results" / policy.folder / NAME_OF_THE_POLICY_FILE).is_file()


def test_explanation_list_can_be_loaded() -> None:
    explanations = load_video_explanations(LIST_DIRECTORY / "explanations_of_other_videos.json")
    assert explanations
    for explanation in explanations:
        assert explanation.captions[0].start_s == 0
