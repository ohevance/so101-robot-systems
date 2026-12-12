import eval_summary


def test_wilson_interval_of_14_successes_in_20_trials() -> None:
    lower, upper = eval_summary.wilson_interval(14, 20)
    assert round(lower, 2) == 0.48
    assert round(upper, 2) == 0.85


def test_wilson_interval_stays_inside_0_and_1_at_the_edges() -> None:
    assert eval_summary.wilson_interval(0, 20)[0] == 0.0
    assert eval_summary.wilson_interval(20, 20)[1] == 1.0
    assert eval_summary.wilson_interval(0, 0) == (0.0, 1.0)


def test_summary_counts_successes_for_every_block_place() -> None:
    rows = [
        ["1", "1", "success", "41", "29.71"],
        ["2", "2", "failure", "40", "29.70"],
        ["3", "1", "success", "39", "-"],
    ]
    lines = eval_summary.summary_lines(rows)
    assert lines[0] == "trials 3 successes 2 rate 0.67 wilson_95_percent 0.21..0.94"
    assert "place 1: 2/2 oo" in lines
    assert "place 2: 0/1 x" in lines
    assert lines[-1] == "control_rate_hz lowest 29.70 mean 29.70"


def test_summary_of_no_trials_has_no_rate() -> None:
    assert eval_summary.summary_lines([]) == ["trials 0 successes 0 rate - wilson_95_percent 0.00..1.00"]
