"""ONNX로 내보낸 정책: 원래의 정책과 같은 행동, 적어 둔 관측과 답, 기준의 판정."""

import dataclasses
from pathlib import Path

import numpy
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from check_the_onnx_policies import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    LARGEST_DIFFERENCE_OF_THE_ACTIONS,
    NAME_OF_THE_ACTION,
    NAME_OF_THE_ANSWERS,
    NAME_OF_THE_ONNX_FILE,
    ResultOfTheCheck,
    check_the_policy,
    folders_with_a_policy,
)
from export_the_policies_to_onnx import PolicyThatRemembers, SuccessesOfTheTwo  # noqa: E402  위와 같은 이유다.
from policies_in_onnx import (  # noqa: E402  위와 같은 이유다.
    PolicyInOnnx,
    StudentInOnnx,
    export_a_policy_of_ppo,
    export_a_student,
)
from so101_pick_policy import PickPolicy, new_pick_policy  # noqa: E402  위와 같은 이유다.
from so101_student_policy import BOTH_CAMERAS, ONLY_THE_WRIST_CAMERA, StudentNetwork  # noqa: E402  위와 같은 이유다.

NUMBER_OF_OBSERVED_VALUES = 38


def policy_with_random_numbers() -> PickPolicy:
    torch.manual_seed(1)
    policy = new_pick_policy()
    random_numbers = numpy.random.default_rng(1)
    policy.average_of_the_observations.add(random_numbers.normal(0.3, 2.0, size=(500, NUMBER_OF_OBSERVED_VALUES)))
    return policy


def random_observations(number: int) -> numpy.ndarray:
    """몇 개는 평균에서 아주 멀다. 잘라 내는 일(-10~10)까지 같은지 본다."""
    random_numbers = numpy.random.default_rng(2)
    observations = random_numbers.normal(size=(number, NUMBER_OF_OBSERVED_VALUES)).astype(numpy.float32)
    observations[::5] *= 100.0
    return observations


def test_a_policy_of_ppo_gives_the_same_actions_in_onnx(tmp_path: Path) -> None:
    policy = policy_with_random_numbers()
    path = tmp_path / NAME_OF_THE_ONNX_FILE
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, path)
    in_onnx = PolicyInOnnx(path)
    for observation in random_observations(50):
        expected = policy.actions_without_noise(observation[None, :])
        numpy.testing.assert_allclose(in_onnx.actions_without_noise(observation[None, :]), expected, atol=1e-5)
        numpy.testing.assert_allclose(in_onnx.action_without_noise(observation), expected[0], atol=1e-5)


def test_the_file_does_not_say_where_it_was_made(tmp_path: Path) -> None:
    policy = policy_with_random_numbers()
    path = tmp_path / NAME_OF_THE_ONNX_FILE
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, path)
    contents = path.read_bytes()
    for word in (b".py", b"stack_trace", b"site-packages", str(Path.home()).encode()):
        assert word not in contents


@pytest.mark.parametrize("cameras", [BOTH_CAMERAS, ONLY_THE_WRIST_CAMERA])
def test_a_student_gives_the_same_actions_in_onnx(tmp_path: Path, cameras: str) -> None:
    torch.manual_seed(3)
    student = StudentNetwork(cameras).eval()
    path = tmp_path / NAME_OF_THE_ONNX_FILE
    export_a_student(student, path)
    in_onnx = StudentInOnnx(path)
    for _ in range(10):
        top_pictures = torch.randint(0, 256, (1, 96, 96, 3), dtype=torch.uint8)
        wrist_pictures = torch.randint(0, 256, (1, 64, 64, 3), dtype=torch.uint8)
        joint_values = torch.randn(1, 18)
        with torch.no_grad():
            expected = student(top_pictures, wrist_pictures, joint_values)
        given = in_onnx(top_pictures, wrist_pictures, joint_values)
        numpy.testing.assert_allclose(given.numpy(), expected.numpy(), atol=1e-5)


def test_the_answers_are_written_and_checked(tmp_path: Path) -> None:
    folder = tmp_path / "pick_one"
    policy = policy_with_random_numbers()
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, folder / NAME_OF_THE_ONNX_FILE)
    remembering = PolicyThatRemembers(policy, most=80)
    for observation in random_observations(100):
        remembering.actions_without_noise(observation[None, :])
    remembering.save(folder / NAME_OF_THE_ANSWERS)
    assert folders_with_a_policy(tmp_path) == [folder]
    result = check_the_policy(folder)
    assert result.name == "pick_one"
    assert result.observations_compared == 80
    assert result.is_the_same()
    with numpy.load(folder / NAME_OF_THE_ANSWERS) as answers:
        changed = dict(answers)
    changed[NAME_OF_THE_ACTION] = changed[NAME_OF_THE_ACTION] + 2 * LARGEST_DIFFERENCE_OF_THE_ACTIONS
    numpy.savez_compressed(folder / NAME_OF_THE_ANSWERS, **changed)
    assert not check_the_policy(folder).is_the_same()


def test_the_judgments() -> None:
    result = ResultOfTheCheck("one", 100, 1e-6, 0.5, 3.0)
    assert result.is_the_same()
    assert result.is_fast_enough()
    assert not dataclasses.replace(result, milliseconds_of_99_percent=3.4).is_fast_enough()
    assert SuccessesOfTheTwo(300, 298, 294).are_close()
    assert SuccessesOfTheTwo(300, 300, 300).are_close()
    assert not SuccessesOfTheTwo(300, 298, 285).are_close()
