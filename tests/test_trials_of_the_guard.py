"""안전 장치의 시험: 고장을 넣는 때, 멈춘 때까지의 시간, 표에서 판정까지."""

from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("matplotlib")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

import make_the_video_of_the_guard as film  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import try_the_guard as trying  # noqa: E402  위와 같은 이유다.
from faults_of_the_arm import BLOCKED, NO_ANSWER, Fault  # noqa: E402  위와 같은 이유다.
from motors_of_the_so101 import the_same_motor_six_times  # noqa: E402  위와 같은 이유다.
from policies_in_onnx import export_a_policy_of_ppo  # noqa: E402  위와 같은 이유다.
from so101_reach_environment import CONTROL_STEPS_FOR_ONE_TARGET  # noqa: E402  위와 같은 이유다.
from so101_reach_policy import new_reach_policy  # noqa: E402  위와 같은 이유다.
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.
from trials_of_the_guard import STEPS_BEFORE_THE_FAULT, TrialsOfTheGuard, no_fault  # noqa: E402  위와 같은 이유다.

needs_the_model = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")
MOTORS_OF_THE_RECORDS = the_same_motor_six_times(15.9, 0.53, 0.83, 0.2, 0.025, 4)


@pytest.fixture(scope="module")
def trials(tmp_path_factory: pytest.TempPathFactory) -> TrialsOfTheGuard:
    """아직 배우지 않은 정책으로 만든 시도 둘. 거의 움직이지 않는다."""
    policy = new_reach_policy()
    path = tmp_path_factory.mktemp("policy") / "policy.onnx"
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, path)
    return TrialsOfTheGuard(path, MOTORS_OF_THE_RECORDS, number_of_trials=2)


@needs_the_model
def test_the_same_trial_gives_the_same_run(trials: TrialsOfTheGuard) -> None:
    first = trials.run(0, no_fault(), trials.targets[0][:1], has_the_guard=True)
    second = trials.run(0, no_fault(), trials.targets[0][:1], has_the_guard=True)
    assert len(first.steps) == CONTROL_STEPS_FOR_ONE_TARGET
    assert numpy.array_equal(first.follower.real_angles[-1], second.follower.real_angles[-1])
    assert first.seconds_until_the_stop() is None


@needs_the_model
def test_motors_that_do_not_answer_stop_the_run_five_steps_later(trials: TrialsOfTheGuard) -> None:
    fault = Fault(NO_ANSWER, 0, STEPS_BEFORE_THE_FAULT, 1000)
    with_the_guard = trials.run(1, fault, trials.targets[1], has_the_guard=True)
    without = trials.run(1, fault, trials.targets[1], has_the_guard=False)
    assert with_the_guard.is_stopped()
    assert with_the_guard.seconds_until_the_stop() == pytest.approx(5 / 30)
    assert not without.is_stopped()


@needs_the_model
def test_a_target_is_reached_only_when_the_fingertip_is_there_at_the_end(trials: TrialsOfTheGuard) -> None:
    done = trials.run(0, no_fault(), trials.targets[0][:1], has_the_guard=False)
    position = trials.shape.position_of_the_gripper(done.follower.real_angles[-1])
    assert trials.is_reached(done, 0, position)
    assert not trials.is_reached(done, 0, position + 0.05)
    assert not trials.is_reached(done, 1, position)


def row_with(kind: str, seconds: float | None, *, has_the_guard: bool, gap: float = 5.0) -> trying.RowWithAFault:
    return trying.RowWithAFault(
        fault=kind,
        is_short=False,
        has_the_guard=has_the_guard,
        trial=0,
        joint="elbow_flex",
        is_stopped=seconds is not None,
        reason="",
        seconds_from_the_fault=seconds,
        seconds_from_the_need=seconds,
        last_target_is_reached=False,
        torque_at_the_end=1.0,
        smallest_gap=gap,
    )


def test_a_fault_passes_only_when_every_trial_stops_in_time(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for kind in trying.FAULTS_THAT_GO_ON:
        rows.append(row_with(kind, None, has_the_guard=False, gap=-1.0))
        rows.append(row_with(kind, 0.4, has_the_guard=True))
    rows.append(row_with(BLOCKED, 1.4, has_the_guard=True))
    trying.say_the_faults_that_go_on(rows)
    lines = capsys.readouterr().out.splitlines()
    line_of_the_blocked = next(line for line in lines if BLOCKED in line)
    assert "멈춤 1 / 2" in line_of_the_blocked
    assert "닿은 시도 1 → 0" in line_of_the_blocked
    assert line_of_the_blocked.endswith("떨어짐")
    assert sum(line.endswith("통과") for line in lines[1:]) == len(trying.FAULTS_THAT_GO_ON) - 1


def row_without_a_fault(name: str, reached: int, *, has_the_guard: bool) -> trying.RowWithoutAFault:
    return trying.RowWithoutAFault(name, has_the_guard, targets=300, reached=reached, touched=0, stops=0)


def test_losing_more_than_one_percent_of_the_targets_fails(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for name, reached_with_the_guard in (("good", 296), ("bad", 295)):
        rows.append(row_without_a_fault(name, 299, has_the_guard=False))
        rows.append(row_without_a_fault(name, reached_with_the_guard, has_the_guard=True))
    trying.say_the_trials_without_a_fault(rows)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].endswith("통과")
    assert lines[2].endswith("떨어짐")


def test_the_works_cover_every_fault_with_and_without_the_guard() -> None:
    works = trying.works_with_a_fault(Path("policy.onnx"), MOTORS_OF_THE_RECORDS)
    assert len(works) == 2 * (len(trying.FAULTS_THAT_GO_ON) + 1 + len(trying.FAULTS_FOR_A_MOMENT))
    assert sum(work.is_short for work in works) == 2 * len(trying.FAULTS_FOR_A_MOMENT)


def test_the_last_card_counts_only_the_policies_of_the_group() -> None:
    rows = []
    for policy, touched in (
        ("with_the_guard/reach_seed_1", "3"),
        ("with_the_guard/reach_seed_2", "4"),
        ("before/x", "90"),
    ):
        for has_the_guard in ("False", "True"):
            row = {"policy": policy, "has_the_guard": has_the_guard, "targets": "300", "reached": "298"}
            rows.append({**row, "touched": touched, "stops": "0"})
    counts = film.counts_of(rows, "with_the_guard", has_the_guard=False)
    assert counts == film.CountsOfTheTargets(policies=2, targets=600, reached=596, touched=7)


def test_the_card_is_green_only_when_every_blocked_joint_stops_in_time() -> None:
    in_time = {"fault": BLOCKED, "has_the_guard": "True", "seconds_from_the_fault": "0.3", "torque_at_the_end": "0.1"}
    without = {"fault": BLOCKED, "has_the_guard": "False", "seconds_from_the_fault": "", "torque_at_the_end": "2.9"}
    never = {**in_time, "seconds_from_the_fault": ""}
    assert film.row_of_the_blocked_joint([in_time] * 20 + [without] * 20).color == film.GREEN
    almost = film.row_of_the_blocked_joint([in_time] * 19 + [never] + [without] * 20)
    assert almost.color == film.LESS_DARK
    assert "20번 가운데 19번" in almost.text
    assert "2.9 → 0.1N·m" in almost.text
