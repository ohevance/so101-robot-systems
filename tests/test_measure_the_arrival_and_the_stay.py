"""목표에 언제 들어왔고 들어온 뒤에 머물렀는지를 재는 도구의 테스트.

보는 파일: reinforcement_learning/measure_the_arrival_and_the_stay_of_the_reach_policies.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import measure_the_arrival_and_the_stay_of_the_reach_policies as measurement  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.

CRITERION = measurement.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS


def test_the_first_step_inside_is_counted_from_one() -> None:
    distances = [0.10, 0.05, CRITERION, 0.004, 0.003]
    course = measurement.course_from(distances, steps_on_the_desk=0)
    assert course.first_step_inside == 3
    assert course.smallest_distance == pytest.approx(0.003)
    assert course.distance_at_the_end == pytest.approx(0.003)


def test_a_target_that_was_never_reached_has_no_first_step() -> None:
    course = measurement.course_from([0.10, 0.08, 0.06], steps_on_the_desk=2)
    assert course.first_step_inside is None
    assert course.steps_on_the_desk == 2
    summary = measurement.summary_of([course])
    assert summary.median_seconds_of_the_arrival is None
    assert "들어온 목표   0/1 | 처음 들어온 때    -" in measurement.line_of_one_policy(summary)


def test_moving_away_needs_more_than_half_a_centimeter() -> None:
    arrived_and_stayed = measurement.course_from([0.10, 0.003, 0.006], steps_on_the_desk=0)
    arrived_and_left = measurement.course_from([0.10, 0.003, 0.012], steps_on_the_desk=0)
    assert not arrived_and_stayed.moved_away_again()
    assert arrived_and_left.moved_away_again()


def test_the_line_counts_the_targets_that_moved_away_and_stayed_on_the_desk() -> None:
    courses = [
        measurement.course_from([0.10, 0.003, 0.012], steps_on_the_desk=0),
        measurement.course_from([0.10, 0.004, 0.004], steps_on_the_desk=31),
        measurement.course_from([0.10, 0.090, 0.080], steps_on_the_desk=30),
    ]
    line = measurement.line_of_one_policy(measurement.summary_of(courses))
    assert "들어온 목표   2/3" in line
    assert "처음 들어온 때 0.07초" in line
    assert "다시 멀어진 목표   1개" in line
    assert "책상에 1초 넘게 닿은 목표   1개" in line


def test_the_line_of_the_seeds_gives_the_middle_seed_and_the_range() -> None:
    summaries = [
        measurement.SummaryOfOnePolicy(300, 299, 0.57, 0.20, 0.34, 4, 1),
        measurement.SummaryOfOnePolicy(300, 297, 0.53, 0.18, 0.30, 0, 3),
        measurement.SummaryOfOnePolicy(300, 0, None, 9.70, 10.06, 7, 2),
    ]
    line = measurement.line_of_the_seeds(summaries)
    assert "들어온 목표 297(0~299)" in line
    assert "처음 들어온 때 0.55(0.53~0.57)초" in line
    assert "다시 멀어진 목표 4(0~7)개" in line
    assert "책상에 1초 넘게 닿은 목표 2(1~3)개" in line
