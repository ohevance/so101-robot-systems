"""학습하면서 화면에 출력한 글에서 숫자를 바르게 읽는지 확인한다."""

import pytest
from extract_tracking_training_log import format_record, parse_iteration_records

SCREEN_TEXT = """
\x1b[1m                             Learning iteration 0/3000                             \x1b[0m

                            Total steps: 98304
                       Steps per second: 30123
                         Iteration time: 3.27s
                           Time elapsed: 0:00:03
\x1b[1m                             Learning iteration 1/3000                             \x1b[0m

                            Total steps: 196608
                       Steps per second: 41000
                            Mean reward: -1.25
                    Mean episode length: 125.00
                  motion/error_body_pos: 0.0835
                         Iteration time: 2.40s
\x1b[1m                             Learning iteration 2/3000                             \x1b[0m

                            Total steps: 294912
"""


def test_iteration_values_are_parsed() -> None:
    records = parse_iteration_records(SCREEN_TEXT, "walk")
    assert [record.iteration for record in records] == [1, 2]
    second = records[1]
    assert second.total_iterations == 3000
    assert second.environment_steps == 196608
    assert second.steps_per_second == 41000
    assert second.mean_reward == pytest.approx(-1.25)
    assert second.episode_duration_s == pytest.approx(2.5)
    assert second.body_position_error_cm == pytest.approx(8.35)


def test_unfinished_iteration_is_excluded() -> None:
    assert parse_iteration_records(SCREEN_TEXT, "walk")[-1].iteration == 2


def test_record_line_shows_training_progress() -> None:
    line = format_record(parse_iteration_records(SCREEN_TEXT, "걷기")[-1])
    assert line.startswith("걷기: 반복 2 / 3,000 | 넘어지지 않고 따라 한 시간 2.5초")
