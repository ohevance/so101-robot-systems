"""안전 장치의 평가의 테스트: 고장을 일으키는 시점, 멈출 때까지의 시간, 표에서 판정까지."""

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

import evaluate_guard as trying  # noqa: E402  위와 같은 이유다.
import render_guard_video as video_writer  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from arm_faults import BLOCKED, NO_ANSWER, Fault  # noqa: E402  위와 같은 이유다.
from guard_episodes import STEPS_BEFORE_FAULT, GuardEpisodeRunner, make_no_fault  # noqa: E402  위와 같은 이유다.
from motors_of_the_so101 import repeat_for_six_motors  # noqa: E402  위와 같은 이유다.
from policies_in_onnx import export_ppo_policy  # noqa: E402  위와 같은 이유다.
from so101_reach_environment import CONTROL_STEPS_PER_TARGET  # noqa: E402  위와 같은 이유다.
from so101_reach_policy import make_reach_policy  # noqa: E402  위와 같은 이유다.
from so101_table_scene import SO101_MODEL_FILE  # noqa: E402  위와 같은 이유다.

requires_model = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")
RECORD_MOTORS = repeat_for_six_motors(15.9, 0.53, 0.83, 0.2, 0.025, 4)


@pytest.fixture(scope="module")
def episodes(tmp_path_factory: pytest.TempPathFactory) -> GuardEpisodeRunner:
    """아직 학습하지 않은 정책으로 만든 에피소드 둘. 거의 움직이지 않는다."""
    policy = make_reach_policy()
    path = tmp_path_factory.mktemp("policy") / "policy.onnx"
    export_ppo_policy(policy.networks, policy.observation_statistics, path)
    return GuardEpisodeRunner(path, RECORD_MOTORS, episode_count=2)


@requires_model
def test_same_episode_gives_same_run(episodes: GuardEpisodeRunner) -> None:
    first = episodes.run(0, make_no_fault(), episodes.targets[0][:1], has_guard=True)
    second = episodes.run(0, make_no_fault(), episodes.targets[0][:1], has_guard=True)
    assert len(first.steps) == CONTROL_STEPS_PER_TARGET
    assert numpy.array_equal(first.follower.real_angles[-1], second.follower.real_angles[-1])
    assert first.compute_time_to_stop_s() is None


@requires_model
def test_silent_motors_stop_the_run_five_steps_later(episodes: GuardEpisodeRunner) -> None:
    fault = Fault(NO_ANSWER, 0, STEPS_BEFORE_FAULT, 1000)
    guarded_run = episodes.run(1, fault, episodes.targets[1], has_guard=True)
    unguarded_run = episodes.run(1, fault, episodes.targets[1], has_guard=False)
    assert guarded_run.is_stopped()
    assert guarded_run.compute_time_to_stop_s() == pytest.approx(5 / 30)
    assert not unguarded_run.is_stopped()


@requires_model
def test_target_is_reached_only_when_fingertip_is_there_at_the_end(episodes: GuardEpisodeRunner) -> None:
    done = episodes.run(0, make_no_fault(), episodes.targets[0][:1], has_guard=False)
    position = episodes.shape.compute_gripper_position(done.follower.real_angles[-1])
    assert episodes.is_reached(done, 0, position)
    assert not episodes.is_reached(done, 0, position + 0.05)
    assert not episodes.is_reached(done, 1, position)


def make_row(kind: str, duration_s: float | None, *, has_guard: bool, gap: float = 5.0) -> trying.FaultRow:
    return trying.FaultRow(
        fault=kind,
        is_short=False,
        has_guard=has_guard,
        episode=0,
        joint="elbow_flex",
        is_stopped=duration_s is not None,
        reason="",
        time_from_fault_s=duration_s,
        time_from_need_s=duration_s,
        is_last_target_reached=False,
        final_torque_nm=1.0,
        min_gap_mm=gap,
    )


def test_fault_passes_only_when_every_episode_stops_in_time(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for kind in trying.PERMANENT_FAULTS:
        rows.append(make_row(kind, None, has_guard=False, gap=-1.0))
        rows.append(make_row(kind, 0.4, has_guard=True))
    rows.append(make_row(BLOCKED, 1.4, has_guard=True))
    trying.print_permanent_faults(rows)
    lines = capsys.readouterr().out.splitlines()
    blocked_line = next(line for line in lines if BLOCKED in line)
    assert "멈춤 1 / 2" in blocked_line
    assert "닿은 에피소드 1 → 0" in blocked_line
    assert blocked_line.endswith("기준에 못 미침")
    assert sum(line.endswith("통과") for line in lines[1:]) == len(trying.PERMANENT_FAULTS) - 1


def make_fault_free_row(name: str, reached: int, *, has_guard: bool) -> trying.FaultFreeRow:
    return trying.FaultFreeRow(name, has_guard, target_count=300, reached_count=reached, touched_count=0, stop_count=0)


def test_losing_more_than_one_percent_of_targets_fails(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for name, reached_with_guard in (("good", 296), ("bad", 295)):
        rows.append(make_fault_free_row(name, 299, has_guard=False))
        rows.append(make_fault_free_row(name, reached_with_guard, has_guard=True))
    trying.print_fault_free_episodes(rows)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].endswith("통과")
    assert lines[2].endswith("기준에 못 미침")


def test_tasks_cover_every_fault_with_and_without_guard() -> None:
    jobs = trying.make_fault_tasks(Path("policy.onnx"), RECORD_MOTORS)
    assert len(jobs) == 2 * (len(trying.PERMANENT_FAULTS) + 1 + len(trying.TEMPORARY_FAULTS))
    assert sum(job.is_short for job in jobs) == 2 * len(trying.TEMPORARY_FAULTS)


def test_last_card_counts_only_policies_of_the_group() -> None:
    rows = []
    for policy, touched in (
        ("with_the_guard/reach_seed_1", "3"),
        ("with_the_guard/reach_seed_2", "4"),
        ("before/x", "90"),
    ):
        for has_guard in ("False", "True"):
            row = {"policy": policy, "has_guard": has_guard, "target_count": "300", "reached_count": "298"}
            rows.append({**row, "touched_count": touched, "stop_count": "0"})
    counts = video_writer.count_targets(rows, "with_the_guard", has_guard=False)
    assert counts == video_writer.TargetCounts(policies=2, target_count=600, reached_count=596, touched_count=7)


def test_card_is_green_only_when_every_blocked_joint_stops_in_time() -> None:
    stopped_in_time = {"fault": BLOCKED, "has_guard": "True", "time_from_fault_s": "0.3", "final_torque_nm": "0.1"}
    unguarded_run = {"fault": BLOCKED, "has_guard": "False", "time_from_fault_s": "", "final_torque_nm": "2.9"}
    never_stopped = {**stopped_in_time, "time_from_fault_s": ""}
    assert (
        video_writer.find_blocked_joint_row([stopped_in_time] * 20 + [unguarded_run] * 20).color == video_writer.GREEN
    )
    almost = video_writer.find_blocked_joint_row([stopped_in_time] * 19 + [never_stopped] + [unguarded_run] * 20)
    assert almost.color == video_writer.LESS_DARK
    assert "20번 가운데 19번" in almost.text
    assert "2.9 → 0.1N·m" in almost.text
