"""Sums up the trials of an evaluation on the real arm.

Input: a tab-separated file with one line per trial: trial number, block place, outcome ("success" or "failure"),
seconds the rollout ran, control rate in Hz (or "-"). Prints the number of successes, the success rate with its
Wilson 95 % interval (a range that stays sensible for few trials and for rates near 0 or 1), and the count per place.
"""

from __future__ import annotations

import math
import sys

Z_FOR_95_PERCENT = 1.959964


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Lower and upper end of the Wilson score interval for a rate of successes out of trials."""
    if trials == 0:
        return 0.0, 1.0
    rate = successes / trials
    z_squared = Z_FOR_95_PERCENT**2
    denominator = 1 + z_squared / trials
    centre = (rate + z_squared / (2 * trials)) / denominator
    half_width = Z_FOR_95_PERCENT * math.sqrt(rate * (1 - rate) / trials + z_squared / (4 * trials**2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def summary_lines(rows: list[list[str]]) -> list[str]:
    outcomes = [row[2] for row in rows]
    trials = len(outcomes)
    successes = outcomes.count("success")
    lower, upper = wilson_interval(successes, trials)
    rate_text = f"{successes / trials:.2f}" if trials else "-"
    lines = [f"trials {trials} successes {successes} rate {rate_text} wilson_95_percent {lower:.2f}..{upper:.2f}"]
    for place in sorted({row[1] for row in rows}):
        outcomes_at_place = [row[2] for row in rows if row[1] == place]
        marks = "".join("o" if outcome == "success" else "x" for outcome in outcomes_at_place)
        lines.append(f"place {place}: {outcomes_at_place.count('success')}/{len(outcomes_at_place)} {marks}")
    rates = [float(row[4]) for row in rows if len(row) > 4 and row[4] not in ("-", "")]  # noqa: PLR2004
    if rates:
        lines.append(f"control_rate_hz lowest {min(rates):.2f} mean {sum(rates) / len(rates):.2f}")
    return lines


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as trials_file:
        rows = [line.rstrip("\n").split("\t") for line in trials_file if line.strip()]
    print("\n".join(summary_lines(rows)))


if __name__ == "__main__":
    main()
