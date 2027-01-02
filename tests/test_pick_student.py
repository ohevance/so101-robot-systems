"""카메라 이미지를 보고 움직이는 student의 테스트: 입력, 신경망, 저장, 모은 데이터, 판정."""

from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from evaluate_pick_students import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    is_close_to_teacher,
)
from pictures_of_the_pick_task import (  # noqa: E402  위와 같은 이유다.
    NUMBER_OF_COLORS,
    SIDE_OF_THE_TOP_PICTURE,
    SIDE_OF_THE_WRIST_PICTURE,
)
from so101_pick_environments import NUMBER_OF_JOINTS  # noqa: E402  위와 같은 이유다.
from so101_student_policy import (  # noqa: E402  위와 같은 이유다.
    BOTH_CAMERAS,
    CAMERA_CHOICES,
    NUMBER_OF_JOINT_VALUES,
    TOP_CAMERA_ONLY,
    WRIST_CAMERA_ONLY,
    StudentNetwork,
    load_the_student,
    save_student,
)
from train_pick_student import (  # noqa: E402  위와 같은 이유다.
    FIRST_ROUND_EPISODE_COUNT,
    LATER_ROUND_EPISODE_COUNT,
    CollectedSamples,
    EpisodeSamples,
    make_round_episodes,
    train_student,
)


def make_samples(sample_count: int, seed: int) -> EpisodeSamples:
    random_generator = numpy.random.default_rng(seed)
    top_shape = (sample_count, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS)
    wrist_shape = (sample_count, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS)
    return EpisodeSamples(
        top_images=random_generator.integers(0, 256, top_shape, dtype=numpy.uint8),
        wrist_images=random_generator.integers(0, 256, wrist_shape, dtype=numpy.uint8),
        joint_values=random_generator.normal(size=(sample_count, NUMBER_OF_JOINT_VALUES)).astype(numpy.float32),
        teacher_actions=random_generator.uniform(-1, 1, (sample_count, NUMBER_OF_JOINTS)).astype(numpy.float32),
        is_success=True,
    )


def make_actions(student: StudentNetwork, samples: EpisodeSamples) -> numpy.ndarray:
    with torch.no_grad():
        actions = student(
            torch.from_numpy(samples.top_images),
            torch.from_numpy(samples.wrist_images),
            torch.from_numpy(samples.joint_values),
        )
    return actions.numpy()


@pytest.mark.parametrize("cameras", CAMERA_CHOICES)
def test_student_gives_six_values_per_sample(cameras: str) -> None:
    assert make_actions(StudentNetwork(cameras), make_samples(3, seed=1)).shape == (3, NUMBER_OF_JOINTS)


@pytest.mark.parametrize(
    ("cameras", "top_changes_action", "wrist_changes_action"),
    [(BOTH_CAMERAS, True, True), (TOP_CAMERA_ONLY, True, False), (WRIST_CAMERA_ONLY, False, True)],
)
def test_student_uses_only_its_own_cameras(
    cameras: str, top_changes_action: object, wrist_changes_action: object
) -> None:
    torch.manual_seed(1)
    student = StudentNetwork(cameras)
    samples = make_samples(2, seed=1)
    actions = make_actions(student, samples)
    actions_with_other_top_image = EpisodeSamples(
        numpy.zeros_like(samples.top_images),
        samples.wrist_images,
        samples.joint_values,
        samples.teacher_actions,
        is_success=True,
    )
    actions_with_other_wrist_image = EpisodeSamples(
        samples.top_images,
        numpy.zeros_like(samples.wrist_images),
        samples.joint_values,
        samples.teacher_actions,
        is_success=True,
    )
    assert (not numpy.allclose(actions, make_actions(student, actions_with_other_top_image))) == top_changes_action
    assert (not numpy.allclose(actions, make_actions(student, actions_with_other_wrist_image))) == wrist_changes_action


def test_unknown_camera_is_rejected() -> None:
    with pytest.raises(ValueError, match="없는 카메라"):
        StudentNetwork("side")


def test_loaded_student_gives_same_action(tmp_path: Path) -> None:
    student = StudentNetwork(WRIST_CAMERA_ONLY)
    path = tmp_path / "student.pt"
    save_student(student, path, {"seed": 7})
    loaded_student, metadata = load_the_student(path)
    samples = make_samples(2, seed=2)
    assert metadata == {"seed": 7}
    assert loaded_student.cameras == WRIST_CAMERA_ONLY
    numpy.testing.assert_array_equal(make_actions(student, samples), make_actions(loaded_student, samples))


def test_collected_samples_are_concatenated_in_order() -> None:
    collected = CollectedSamples(max_sample_count=6)
    first = make_samples(2, seed=3)
    second = make_samples(3, seed=4)
    collected.add(first)
    size_after_first = collected.size
    collected.add(second)
    assert size_after_first == len(first.joint_values)
    assert collected.size == len(first.joint_values) + len(second.joint_values)
    second_images = collected.top_images[size_after_first : collected.size]
    first_actions = collected.teacher_actions[:size_after_first]
    numpy.testing.assert_array_equal(second_images, second.top_images)
    numpy.testing.assert_array_equal(first_actions, first.teacher_actions)


def test_training_reduces_student_loss() -> None:
    torch.manual_seed(1)
    student = StudentNetwork(WRIST_CAMERA_ONLY)
    collected = CollectedSamples(max_sample_count=8)
    collected.add(make_samples(8, seed=5))
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    initial_loss = train_student(student, optimizer, collected, 1, numpy.random.default_rng(1))
    train_student(student, optimizer, collected, 30, numpy.random.default_rng(1))
    final_loss = train_student(student, optimizer, collected, 1, numpy.random.default_rng(1))
    assert final_loss < initial_loss / 2


def test_teacher_drives_first_round_and_then_less_often() -> None:
    student_file = Path("student.pt")
    first_round = make_round_episodes(0, seed=1, student_file=None)
    second_round = make_round_episodes(1, seed=1, student_file=student_file)
    late_round = make_round_episodes(5, seed=1, student_file=student_file)
    assert len(first_round) == FIRST_ROUND_EPISODE_COUNT
    assert len(late_round) == LATER_ROUND_EPISODE_COUNT
    assert first_round[0].teacher_fraction == 1.0
    assert 0.0 < second_round[0].teacher_fraction < 1.0
    assert late_round[0].teacher_fraction == 0.0
    seeds = {episode.seed for episode in first_round + second_round + late_round}
    assert len(seeds) == len(first_round) + len(second_round) + len(late_round)


@pytest.mark.parametrize(("student_success_rate", "expected"), [(0.95, True), (0.90, True), (0.89, False)])
def test_student_may_be_ten_points_below_teacher(student_success_rate: float, expected: object) -> None:
    assert is_close_to_teacher(student_success_rate, teacher_success_rate=1.0) == expected
