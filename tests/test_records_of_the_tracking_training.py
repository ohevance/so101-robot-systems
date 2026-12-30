"""학습하며 찍은 글에서 숫자를 꺼내는 부분의 테스트."""

import pytest
from records_of_the_tracking_training import line_of, records_in

SCREEN = """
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


def test_the_numbers_of_each_iteration_are_read() -> None:
    records = records_in(SCREEN, "walk")
    assert [record.iteration for record in records] == [1, 2]
    second = records[1]
    assert second.iterations_to_do == 3000
    assert second.steps == 196608
    assert second.steps_in_a_second == 41000
    assert second.reward == pytest.approx(-1.25)
    assert second.seconds_of_an_episode == pytest.approx(2.5)
    assert second.error_of_the_places_in_centimeters == pytest.approx(8.35)


def test_an_iteration_that_is_not_finished_is_left_out() -> None:
    assert records_in(SCREEN, "walk")[-1].iteration == 2


def test_the_line_says_how_far_the_training_is() -> None:
    line = line_of(records_in(SCREEN, "걷기")[-1])
    assert line.startswith("걷기: 반복 2 / 3,000 | 넘어지지 않은 시간 2.5초")
