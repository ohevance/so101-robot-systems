"""ONNX로 내보낸 정책의 테스트: 원래 정책과 같은 명령을 내는지, 저장한 관측과 명령, 합격 기준의 판정."""

import dataclasses
from pathlib import Path

import numpy
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from check_onnx_policies import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    ACTION_NAME,
    EXPECTED_ACTIONS_NAME,
    MAX_ACTION_DIFFERENCE,
    ONNX_FILE_NAME,
    CheckResult,
    check_policy,
    find_policy_directories,
)
from export_policies_to_onnx import RecordingPolicy, SuccessCounts  # noqa: E402  위와 같은 이유다.
from policies_in_onnx import (  # noqa: E402  위와 같은 이유다.
    OnnxPolicy,
    OnnxStudent,
    export_ppo_policy,
    export_student,
)
from so101_pick_policy import PickPolicy, make_pick_policy  # noqa: E402  위와 같은 이유다.
from so101_student_policy import BOTH_CAMERAS, WRIST_CAMERA_ONLY, StudentNetwork  # noqa: E402  위와 같은 이유다.

OBSERVATION_SIZE = 38


def make_random_policy() -> PickPolicy:
    torch.manual_seed(1)
    policy = make_pick_policy()
    random_generator = numpy.random.default_rng(1)
    policy.observation_statistics.update(random_generator.normal(0.3, 2.0, size=(500, OBSERVATION_SIZE)))
    return policy


def make_random_observations(observation_count: int) -> numpy.ndarray:
    """몇 개는 평균에서 아주 멀다. 값을 제한하는 계산(-10~10)까지 같은지 확인한다."""
    random_generator = numpy.random.default_rng(2)
    observations = random_generator.normal(size=(observation_count, OBSERVATION_SIZE)).astype(numpy.float32)
    observations[::5] *= 100.0
    return observations


def test_ppo_policy_gives_same_actions_in_onnx(tmp_path: Path) -> None:
    policy = make_random_policy()
    path = tmp_path / ONNX_FILE_NAME
    export_ppo_policy(policy.networks, policy.observation_statistics, path)
    onnx_policy = OnnxPolicy(path)
    for observation in make_random_observations(50):
        expected = policy.predict_actions_without_noise(observation[None, :])
        numpy.testing.assert_allclose(
            onnx_policy.predict_actions_without_noise(observation[None, :]), expected, atol=1e-5
        )
        numpy.testing.assert_allclose(onnx_policy.action_without_noise(observation), expected[0], atol=1e-5)


def test_onnx_file_contains_no_source_paths(tmp_path: Path) -> None:
    policy = make_random_policy()
    path = tmp_path / ONNX_FILE_NAME
    export_ppo_policy(policy.networks, policy.observation_statistics, path)
    contents = path.read_bytes()
    for text in (b".py", b"stack_trace", b"site-packages", str(Path.home()).encode()):
        assert text not in contents


@pytest.mark.parametrize("cameras", [BOTH_CAMERAS, WRIST_CAMERA_ONLY])
def test_student_gives_same_actions_in_onnx(tmp_path: Path, cameras: str) -> None:
    torch.manual_seed(3)
    student = StudentNetwork(cameras).eval()
    path = tmp_path / ONNX_FILE_NAME
    export_student(student, path)
    onnx_policy = OnnxStudent(path)
    for _ in range(10):
        top_images = torch.randint(0, 256, (1, 96, 96, 3), dtype=torch.uint8)
        wrist_images = torch.randint(0, 256, (1, 64, 64, 3), dtype=torch.uint8)
        joint_values = torch.randn(1, 18)
        with torch.no_grad():
            expected = student(top_images, wrist_images, joint_values)
        given = onnx_policy(top_images, wrist_images, joint_values)
        numpy.testing.assert_allclose(given.numpy(), expected.numpy(), atol=1e-5)


def test_expected_actions_are_saved_and_checked(tmp_path: Path) -> None:
    directory = tmp_path / "pick_one"
    policy = make_random_policy()
    export_ppo_policy(policy.networks, policy.observation_statistics, directory / ONNX_FILE_NAME)
    remembering = RecordingPolicy(policy, max_count=80)
    for observation in make_random_observations(100):
        remembering.predict_actions_without_noise(observation[None, :])
    remembering.save(directory / EXPECTED_ACTIONS_NAME)
    assert find_policy_directories(tmp_path) == [directory]
    result = check_policy(directory)
    assert result.name == "pick_one"
    assert result.observations_compared == 80
    assert result.is_same()
    with numpy.load(directory / EXPECTED_ACTIONS_NAME) as answers:
        changed = dict(answers)
    changed[ACTION_NAME] = changed[ACTION_NAME] + 2 * MAX_ACTION_DIFFERENCE
    numpy.savez_compressed(directory / EXPECTED_ACTIONS_NAME, **changed)
    assert not check_policy(directory).is_same()


def test_verdicts_follow_thresholds() -> None:
    result = CheckResult("one", 100, 1e-6, 0.5, 3.0)
    assert result.is_same()
    assert result.is_fast_enough()
    assert not dataclasses.replace(result, slow_call_time_ms=3.4).is_fast_enough()
    assert SuccessCounts(300, 298, 294).are_close()
    assert SuccessCounts(300, 300, 300).are_close()
    assert not SuccessCounts(300, 298, 285).are_close()
