"""카메라를 보는 student: 받는 값, 신경망, 저장, 모은 장면, 판정."""

from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from look_at_the_students_of_the_pick_task import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    is_close_to_the_teacher,
)
from pictures_of_the_pick_task import (  # noqa: E402  위와 같은 이유다.
    NUMBER_OF_COLORS,
    SIDE_OF_THE_TOP_PICTURE,
    SIDE_OF_THE_WRIST_PICTURE,
)
from so101_pick_environments import NUMBER_OF_JOINTS  # noqa: E402  위와 같은 이유다.
from so101_student_policy import (  # noqa: E402  위와 같은 이유다.
    BOTH_CAMERAS,
    CHOICES_OF_THE_CAMERAS,
    NUMBER_OF_JOINT_VALUES,
    ONLY_THE_TOP_CAMERA,
    ONLY_THE_WRIST_CAMERA,
    StudentNetwork,
    load_the_student,
    save_the_student,
)
from train_the_student_of_the_pick_task import (  # noqa: E402  위와 같은 이유다.
    EPISODES_OF_A_LATER_ROUND,
    EPISODES_OF_THE_FIRST_ROUND,
    CollectedSamples,
    SamplesOfAnEpisode,
    episodes_of_the_round,
    teach,
)


def samples_of(number: int, seed: int) -> SamplesOfAnEpisode:
    random_numbers = numpy.random.default_rng(seed)
    top_shape = (number, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_TOP_PICTURE, NUMBER_OF_COLORS)
    wrist_shape = (number, SIDE_OF_THE_WRIST_PICTURE, SIDE_OF_THE_WRIST_PICTURE, NUMBER_OF_COLORS)
    return SamplesOfAnEpisode(
        top_pictures=random_numbers.integers(0, 256, top_shape, dtype=numpy.uint8),
        wrist_pictures=random_numbers.integers(0, 256, wrist_shape, dtype=numpy.uint8),
        joint_values=random_numbers.normal(size=(number, NUMBER_OF_JOINT_VALUES)).astype(numpy.float32),
        answers_of_the_teacher=random_numbers.uniform(-1, 1, (number, NUMBER_OF_JOINTS)).astype(numpy.float32),
        is_success=True,
    )


def actions_for(student: StudentNetwork, samples: SamplesOfAnEpisode) -> numpy.ndarray:
    with torch.no_grad():
        actions = student(
            torch.from_numpy(samples.top_pictures),
            torch.from_numpy(samples.wrist_pictures),
            torch.from_numpy(samples.joint_values),
        )
    return actions.numpy()


@pytest.mark.parametrize("cameras", CHOICES_OF_THE_CAMERAS)
def test_the_student_gives_six_values_for_each_sample(cameras: str) -> None:
    assert actions_for(StudentNetwork(cameras), samples_of(3, seed=1)).shape == (3, NUMBER_OF_JOINTS)


@pytest.mark.parametrize(
    ("cameras", "top_changes_the_action", "wrist_changes_the_action"),
    [(BOTH_CAMERAS, True, True), (ONLY_THE_TOP_CAMERA, True, False), (ONLY_THE_WRIST_CAMERA, False, True)],
)
def test_the_student_uses_only_its_own_cameras(
    cameras: str, top_changes_the_action: object, wrist_changes_the_action: object
) -> None:
    torch.manual_seed(1)
    student = StudentNetwork(cameras)
    samples = samples_of(2, seed=1)
    actions = actions_for(student, samples)
    with_another_top = SamplesOfAnEpisode(
        numpy.zeros_like(samples.top_pictures),
        samples.wrist_pictures,
        samples.joint_values,
        samples.answers_of_the_teacher,
        is_success=True,
    )
    with_another_wrist = SamplesOfAnEpisode(
        samples.top_pictures,
        numpy.zeros_like(samples.wrist_pictures),
        samples.joint_values,
        samples.answers_of_the_teacher,
        is_success=True,
    )
    assert (not numpy.allclose(actions, actions_for(student, with_another_top))) == top_changes_the_action
    assert (not numpy.allclose(actions, actions_for(student, with_another_wrist))) == wrist_changes_the_action


def test_an_unknown_camera_is_refused() -> None:
    with pytest.raises(ValueError, match="모르는 카메라"):
        StudentNetwork("side")


def test_a_saved_student_acts_the_same(tmp_path: Path) -> None:
    student = StudentNetwork(ONLY_THE_WRIST_CAMERA)
    path = tmp_path / "student.pt"
    save_the_student(student, path, {"seed": 7})
    student_read_again, facts = load_the_student(path)
    samples = samples_of(2, seed=2)
    assert facts == {"seed": 7}
    assert student_read_again.cameras == ONLY_THE_WRIST_CAMERA
    numpy.testing.assert_array_equal(actions_for(student, samples), actions_for(student_read_again, samples))


def test_collected_samples_stand_one_after_another() -> None:
    collected = CollectedSamples(most_samples=6)
    first = samples_of(2, seed=3)
    second = samples_of(3, seed=4)
    collected.add(first)
    size_after_the_first = collected.size
    collected.add(second)
    assert size_after_the_first == len(first.joint_values)
    assert collected.size == len(first.joint_values) + len(second.joint_values)
    pictures_added_second = collected.top_pictures[size_after_the_first : collected.size]
    answers_added_first = collected.answers_of_the_teacher[:size_after_the_first]
    numpy.testing.assert_array_equal(pictures_added_second, second.top_pictures)
    numpy.testing.assert_array_equal(answers_added_first, first.answers_of_the_teacher)


def test_teaching_brings_the_student_closer_to_the_answers() -> None:
    torch.manual_seed(1)
    student = StudentNetwork(ONLY_THE_WRIST_CAMERA)
    collected = CollectedSamples(most_samples=8)
    collected.add(samples_of(8, seed=5))
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    loss_at_first = teach(student, optimizer, collected, 1, numpy.random.default_rng(1))
    teach(student, optimizer, collected, 30, numpy.random.default_rng(1))
    loss_at_last = teach(student, optimizer, collected, 1, numpy.random.default_rng(1))
    assert loss_at_last < loss_at_first / 2


def test_the_teacher_drives_the_first_round_and_then_steps_back() -> None:
    file_of_the_student = Path("student.pt")
    first_round = episodes_of_the_round(0, seed=1, file_of_the_student=None)
    second_round = episodes_of_the_round(1, seed=1, file_of_the_student=file_of_the_student)
    late_round = episodes_of_the_round(5, seed=1, file_of_the_student=file_of_the_student)
    assert len(first_round) == EPISODES_OF_THE_FIRST_ROUND
    assert len(late_round) == EPISODES_OF_A_LATER_ROUND
    assert first_round[0].share_of_the_teacher == 1.0
    assert 0.0 < second_round[0].share_of_the_teacher < 1.0
    assert late_round[0].share_of_the_teacher == 0.0
    seeds = {episode.seed for episode in first_round + second_round + late_round}
    assert len(seeds) == len(first_round) + len(second_round) + len(late_round)


@pytest.mark.parametrize(("share_of_the_student", "expected"), [(0.95, True), (0.90, True), (0.89, False)])
def test_ten_points_below_the_teacher_is_the_limit(share_of_the_student: float, expected: object) -> None:
    assert is_close_to_the_teacher(share_of_the_student, share_of_the_teacher=1.0) == expected
