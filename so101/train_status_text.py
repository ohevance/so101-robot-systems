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
STEPS_BETWEEN_LOSSES_SHOWN = 2000
MOST_LOSSES_SHOWN = 12


def value_after(lines: list[str], label: str) -> str:
    for line in lines:
        if line.startswith(label + " ") or line == label:
            return line[len(label) :].strip()
    return ""


def time_in_log_line(line: str) -> datetime.datetime | None:
    found = TIME_IN_LOG_LINE.search(line)
    return datetime.datetime.strptime(found.group(1), "%Y-%m-%d %H:%M:%S") if found else None


def hours_and_minutes(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes // 60}h {minutes % 60:02d}m"


def loss_history_lines(losses: list[str], steps_per_log_line: int) -> list[str]:
    """The loss at the first progress line and at every 2000th step (newest ones), and how many are not numbers."""
    if not losses:
        return []
    lines_between = max(1, STEPS_BETWEEN_LOSSES_SHOWN // steps_per_log_line)
    shown = [(1, losses[0])]
    shown += [(index, losses[index - 1]) for index in range(lines_between, len(losses) + 1, lines_between)]
    shown = shown[:1] + shown[1:][-MOST_LOSSES_SHOWN:]
    history = " ".join(f"{index * steps_per_log_line}:{loss}" for index, loss in shown)
    not_numbers = sum(1 for loss in losses if not re.fullmatch(r"[0-9]+(\.[0-9]+)?(e[+-]?[0-9]+)?", loss))
    return [f"loss_at_step {history}", f"losses_that_are_not_numbers {not_numbers} of {len(losses)}"]


def report_lines(status_lines: list[str], steps_per_log_line: int) -> list[str]:
    total_steps = int(value_after(status_lines, "STEPS") or 0)
    log_lines = int(value_after(status_lines, "LOGLINES") or 0)
    steps_done = log_lines * steps_per_log_line
    first_line = value_after(status_lines, "FIRST")
    last_line = value_after(status_lines, "LAST")
    lines = [
        f"started_utc {value_after(status_lines, 'STARTED')} read_utc {value_after(status_lines, 'NOW')}"
        f" running {value_after(status_lines, 'RUNNING')}",
        f"steps_done {steps_done} of {total_steps} ({100 * steps_done / total_steps:.1f}%)"
        if total_steps
        else "steps unknown",
    ]
    first_time = time_in_log_line(first_line)
    last_time = time_in_log_line(last_line)
    if first_time and last_time and log_lines > 1 and last_time > first_time:
        seconds_per_step = (last_time - first_time).total_seconds() / ((log_lines - 1) * steps_per_log_line)
        remaining_seconds = max(0, total_steps - steps_done) * seconds_per_step
        lines.append(
            f"speed {1 / seconds_per_step:.2f} steps/s ({seconds_per_step:.3f} s/step)"
            f" | remaining {hours_and_minutes(remaining_seconds)}"
            f" | 10000 steps take {hours_and_minutes(10000 * seconds_per_step)}"
        )
    else:
        lines.append("speed not measurable yet (fewer than two progress lines)")
    progress_bar = PROGRESS_BAR.search(value_after(status_lines, "BAR"))
    if progress_bar:
        step_now, step_total, time_gone, time_left, steps_per_second = progress_bar.groups()
        lines.append(
            f"progress_bar step {step_now} of {step_total} | gone {time_gone} | left {time_left}"
            f" | {steps_per_second} steps/s"
        )
    measures = re.findall(r"\b(step|loss|grdn|lr|updt_s|data_s):(\S+)", last_line)
    if measures:
        lines.append("last_progress_line " + " ".join(f"{name}:{value}" for name, value in measures))
    lines.extend(loss_history_lines(value_after(status_lines, "LOSSES").split(), steps_per_log_line))
    lines.append(f"checkpoints {value_after(status_lines, 'CHECKPOINTS') or 'none yet'}")
    lines.append(f"gpu_utilization_and_memory_now {value_after(status_lines, 'GPU')}")
    lines.append(f"gpu_memory_largest_mib {value_after(status_lines, 'GPUMAX') or 'not sampled yet'}")
    excluded = value_after(status_lines, "EXCLUDED")
    if excluded:
        lines.append(f"episodes_left_out {excluded}")
    if "TAIL" in status_lines:
        lines.append("last_log_lines:")
        lines.extend("  " + line[:300] for line in status_lines[status_lines.index("TAIL") + 1 :][-4:])
    return lines


def main() -> None:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as status_file:
        status_lines = [line.rstrip("\n") for line in status_file]
    print("\n".join(report_lines(status_lines, int(sys.argv[2]))))


if __name__ == "__main__":
    main()
