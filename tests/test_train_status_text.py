import train_status_text

STEPS_PER_PROGRESS_LINE = 200


def status_lines_of_a_running_training() -> list[str]:
    return [
        "STARTED 2026-12-12T10:20:00Z",
        "STEPS 60000",
        "NOW 2026-12-12T10:40:00Z",
        "RUNNING yes",
        "LOGLINES 3",
        "FIRST INFO 2026-12-12 10:22:00 ot_train.py:894 step:200 smpl:1K loss:6.399 grdn:150.2 lr:1.0e-05",
        "LAST INFO 2026-12-12 10:25:40 ot_train.py:894 step:600 smpl:5K loss:2.512 grdn:90.1 lr:1.0e-05",
        "BAR Training: 1%| | 697/60000 [03:24<4:37:56, 3.50step/s]",
        "LOSSES 6.399 3.871 2.512",
        "CHECKPOINTS",
        "GPU 99 %, 4649 MiB",
        "GPUMAX 4649",
        "EXCLUDED 0,1,2,3,4,5,16",
        "TAIL",
        "INFO 2026-12-12 10:25:40 ot_train.py:894 step:600 loss:2.512",
    ]


def test_steps_done_come_from_the_number_of_progress_lines() -> None:
    lines = train_status_text.report_lines(status_lines_of_a_running_training(), STEPS_PER_PROGRESS_LINE)
    assert "steps_done 600 of 60000 (1.0%)" in lines


def test_speed_is_measured_between_the_first_and_the_last_progress_line() -> None:
    lines = train_status_text.report_lines(status_lines_of_a_running_training(), STEPS_PER_PROGRESS_LINE)
    speed_line = next(line for line in lines if line.startswith("speed "))
    assert speed_line.startswith("speed 1.82 steps/s (0.550 s/step) | remaining 9h 05m")


def test_one_progress_line_is_not_enough_to_measure_speed() -> None:
    status_lines = [line for line in status_lines_of_a_running_training() if not line.startswith("LOGLINES")]
    status_lines.append("LOGLINES 1")
    lines = train_status_text.report_lines(status_lines, STEPS_PER_PROGRESS_LINE)
    assert "speed not measurable yet (fewer than two progress lines)" in lines


def test_report_names_the_episodes_left_out_and_the_missing_checkpoints() -> None:
    lines = train_status_text.report_lines(status_lines_of_a_running_training(), STEPS_PER_PROGRESS_LINE)
    assert "checkpoints none yet" in lines
    assert "episodes_left_out 0,1,2,3,4,5,16" in lines
    assert "last_progress_line step:600 loss:2.512 grdn:90.1 lr:1.0e-05" in lines


def test_the_progress_bar_gives_the_step_now_and_the_time_left() -> None:
    lines = train_status_text.report_lines(status_lines_of_a_running_training(), STEPS_PER_PROGRESS_LINE)
    assert "progress_bar step 697 of 60000 | gone 03:24 | left 4:37:56 | 3.50 steps/s" in lines


def test_loss_history_shows_the_first_line_and_every_2000_steps() -> None:
    losses = [f"{10 - index * 0.1:.1f}" for index in range(30)]
    lines = train_status_text.loss_history_lines(losses, STEPS_PER_PROGRESS_LINE)
    assert lines[0] == "loss_at_step 200:10.0 2000:9.1 4000:8.1 6000:7.1"
    assert lines[1] == "losses_that_are_not_numbers 0 of 30"


def test_a_loss_that_is_not_a_number_is_counted() -> None:
    lines = train_status_text.loss_history_lines(["6.4", "nan", "inf", "1.0e-01"], STEPS_PER_PROGRESS_LINE)
    assert lines[1] == "losses_that_are_not_numbers 2 of 4"
