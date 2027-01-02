"""목표에 언제 도착했고 도착한 뒤에 머물렀는지를 측정하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/measure_target_arrival.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import measure_target_arrival as measurement  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.

CRITERION = measurement.SUCCESS_THRESHOLD_M


def test_arrival_step_is_counted_from_one() -> None:
    distances = [0.10, 0.05, CRITERION, 0.004, 0.003]
    trajectory = measurement.summarize_trajectory(distances, desk_contact_steps=0)
    assert trajectory.first_arrival_step == 3
    assert trajectory.min_distance_m == pytest.approx(0.003)
    assert trajectory.final_distance_m == pytest.approx(0.003)


def test_unreached_target_has_no_arrival_step() -> None:
    trajectory = measurement.summarize_trajectory([0.10, 0.08, 0.06], desk_contact_steps=2)
    assert trajectory.first_arrival_step is None
    assert trajectory.desk_contact_steps == 2
    summary = measurement.summarize_policy([trajectory])
    assert summary.median_arrival_time_s is None
    assert "도착한 목표   0/1 | 처음 도착한 시간    -" in measurement.format_policy_summary(summary)


def test_moving_away_requires_more_than_half_a_centimeter() -> None:
    trajectory_that_stayed = measurement.summarize_trajectory([0.10, 0.003, 0.006], desk_contact_steps=0)
    trajectory_that_left = measurement.summarize_trajectory([0.10, 0.003, 0.012], desk_contact_steps=0)
    assert not trajectory_that_stayed.has_moved_away()
    assert trajectory_that_left.has_moved_away()


def test_summary_line_counts_moved_away_and_desk_contacts() -> None:
    trajectories = [
        measurement.summarize_trajectory([0.10, 0.003, 0.012], desk_contact_steps=0),
        measurement.summarize_trajectory([0.10, 0.004, 0.004], desk_contact_steps=31),
        measurement.summarize_trajectory([0.10, 0.090, 0.080], desk_contact_steps=30),
    ]
    line = measurement.format_policy_summary(measurement.summarize_policy(trajectories))
    assert "도착한 목표   2/3" in line
    assert "처음 도착한 시간 0.07초" in line
    assert "다시 멀어진 목표   1개" in line
    assert "책상에 1초 넘게 닿은 목표   1개" in line


def test_seed_line_shows_median_and_range() -> None:
    summaries = [
        measurement.PolicySummary(300, 299, 0.57, 0.20, 0.34, 4, 1),
        measurement.PolicySummary(300, 297, 0.53, 0.18, 0.30, 0, 3),
        measurement.PolicySummary(300, 0, None, 9.70, 10.06, 7, 2),
    ]
    line = measurement.format_seed_summaries(summaries)
    assert "도착한 목표 297(0~299)" in line
    assert "처음 도착한 시간 0.55(0.53~0.57)초" in line
    assert "다시 멀어진 목표 4(0~7)개" in line
    assert "책상에 1초 넘게 닿은 목표 2(1~3)개" in line
