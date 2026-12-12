"""Turns the status lines read from the training server into a short report.

Input file: lines that start with STARTED, STEPS, NOW, RUNNING, LOGLINES, FIRST, LAST, BAR, LOSSES, CHECKPOINTS,
GPU, GPUMAX, EXCLUDED, then TAIL and the last lines of the training log that are not progress bars.
LeRobot prints one progress line every N steps, so the number of progress lines times N is the number of steps
done; BAR is the newest state of its progress bar (step now, time gone, time left, steps per second) and LOSSES
holds the loss of every progress line.
"""

from __future__ import annotations

import datetime
import re
import sys

TIME_IN_LOG_LINE = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
PROGRESS_BAR = re.compile(r"(\d+)/(\d+) \[([0-9:]+)<([0-9:?]+), *([0-9.?]+) ?step/s\]")
A_NUMBER = re.compile(r"[0-9]+(\.[0-9]+)?(e[+-]?[0-9]+)?")
STEPS_BETWEEN_LOSSES_SHOWN = 2000
MOST_LOSSES_SHOWN = 12
STEPS_OF_THE_TIME_EXAMPLE = 10000
LOG_LINES_SHOWN = 4
CHARACTERS_SHOWN_PER_LOG_LINE = 300
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60


def value_after(lines: list[str], label: str) -> str:
    for line in lines:
        if line.startswith(label + " ") or line == label:
            return line[len(label) :].strip()
    return ""


def value_or_this_text(lines: list[str], label: str, text_when_there_is_no_value: str) -> str:
    value = value_after(lines, label)
    if value == "":
        return text_when_there_is_no_value
    return value


def whole_number_after(lines: list[str], label: str) -> int:
    """The number after a label, or 0 when the label has no value yet."""
    value = value_after(lines, label)
    if value == "":
        return 0
    return int(value)


def time_in_log_line(line: str) -> datetime.datetime | None:
    found = TIME_IN_LOG_LINE.search(line)
    if found is None:
        return None
    return datetime.datetime.strptime(found.group(1), "%Y-%m-%d %H:%M:%S")


def hours_and_minutes(seconds: float) -> str:
    minutes = int(round(seconds / SECONDS_PER_MINUTE))
    return f"{minutes // MINUTES_PER_HOUR}h {minutes % MINUTES_PER_HOUR:02d}m"


def loss_history_lines(losses: list[str], steps_per_log_line: int) -> list[str]:
    """The loss at the first progress line and at every 2000th step (newest ones), and how many are not numbers."""
    if len(losses) == 0:
        return []
    lines_between = max(1, STEPS_BETWEEN_LOSSES_SHOWN // steps_per_log_line)
    first_loss = (1, losses[0])
    losses_at_the_steps_shown = []
    for line_number in range(lines_between, len(losses) + 1, lines_between):
        losses_at_the_steps_shown.append((line_number, losses[line_number - 1]))
    shown = [first_loss] + losses_at_the_steps_shown[-MOST_LOSSES_SHOWN:]
    history = " ".join(f"{line_number * steps_per_log_line}:{loss}" for line_number, loss in shown)
    not_numbers = 0
    for loss in losses:
        if A_NUMBER.fullmatch(loss) is None:
            not_numbers += 1
    return [f"loss_at_step {history}", f"losses_that_are_not_numbers {not_numbers} of {len(losses)}"]


def report_lines(status_lines: list[str], steps_per_log_line: int) -> list[str]:
    total_steps = whole_number_after(status_lines, "STEPS")
    log_lines = whole_number_after(status_lines, "LOGLINES")
    steps_done = log_lines * steps_per_log_line
    first_line = value_after(status_lines, "FIRST")
    last_line = value_after(status_lines, "LAST")
    steps_line = "steps unknown"
    if total_steps > 0:
        steps_line = f"steps_done {steps_done} of {total_steps} ({100 * steps_done / total_steps:.1f}%)"
    lines = [
        f"started_utc {value_after(status_lines, 'STARTED')} read_utc {value_after(status_lines, 'NOW')}"
        f" running {value_after(status_lines, 'RUNNING')}",
        steps_line,
    ]
    first_time = time_in_log_line(first_line)
    last_time = time_in_log_line(last_line)
    speed_is_measurable = first_time is not None and last_time is not None and log_lines > 1 and last_time > first_time
    if speed_is_measurable:
        seconds_per_step = (last_time - first_time).total_seconds() / ((log_lines - 1) * steps_per_log_line)
        remaining_seconds = max(0, total_steps - steps_done) * seconds_per_step
        lines.append(
            f"speed {1 / seconds_per_step:.2f} steps/s ({seconds_per_step:.3f} s/step)"
            f" | remaining {hours_and_minutes(remaining_seconds)}"
            f" | {STEPS_OF_THE_TIME_EXAMPLE} steps take"
            f" {hours_and_minutes(STEPS_OF_THE_TIME_EXAMPLE * seconds_per_step)}"
        )
    else:
        lines.append("speed not measurable yet (fewer than two progress lines)")
    progress_bar = PROGRESS_BAR.search(value_after(status_lines, "BAR"))
    if progress_bar is not None:
        step_now, step_total, time_gone, time_left, steps_per_second = progress_bar.groups()
        lines.append(
            f"progress_bar step {step_now} of {step_total} | gone {time_gone} | left {time_left}"
            f" | {steps_per_second} steps/s"
        )
    measures = re.findall(r"\b(step|loss|grdn|lr|updt_s|data_s):(\S+)", last_line)
    if len(measures) > 0:
        lines.append("last_progress_line " + " ".join(f"{name}:{value}" for name, value in measures))
    lines.extend(loss_history_lines(value_after(status_lines, "LOSSES").split(), steps_per_log_line))
    lines.append(f"checkpoints {value_or_this_text(status_lines, 'CHECKPOINTS', 'none yet')}")
    lines.append(f"gpu_utilization_and_memory_now {value_after(status_lines, 'GPU')}")
    lines.append(f"gpu_memory_largest_mib {value_or_this_text(status_lines, 'GPUMAX', 'not sampled yet')}")
    excluded = value_after(status_lines, "EXCLUDED")
    if excluded != "":
        lines.append(f"episodes_left_out {excluded}")
    if "TAIL" in status_lines:
        lines.append("last_log_lines:")
        lines_after_the_label = status_lines[status_lines.index("TAIL") + 1 :]
        for line in lines_after_the_label[-LOG_LINES_SHOWN:]:
            lines.append("  " + line[:CHARACTERS_SHOWN_PER_LOG_LINE])
    return lines


def main() -> None:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as status_file:
        status_lines = [line.rstrip("\n") for line in status_file]
    print("\n".join(report_lines(status_lines, int(sys.argv[2]))))


if __name__ == "__main__":
    main()
