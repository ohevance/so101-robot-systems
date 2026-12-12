"""Sums up the trials of an evaluation on the real arm.

Input: a tab-separated file with one line per trial: trial number, block place, outcome ("success" or "failure"),
seconds the rollout ran, control rate in Hz (or "-"). Prints the number of successes, the success rate with its
Wilson 95 % interval (a range that stays sensible for few trials and for rates near 0 or 1), and the count per place.
"""

from __future__ import annotations

import math
import sys

Z_FOR_95_PERCENT = 1.959964
COLUMN_OF_THE_PLACE = 1
COLUMN_OF_THE_OUTCOME = 2
COLUMN_OF_THE_CONTROL_RATE = 4
TEXTS_THAT_MEAN_NO_CONTROL_RATE = ("-", "")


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


def mark_of(outcome: str) -> str:
    if outcome == "success":
        return "o"
    return "x"


def control_rates_of(rows: list[list[str]]) -> list[float]:
    rates = []
    for row in rows:
        if len(row) <= COLUMN_OF_THE_CONTROL_RATE:
            continue
        rate_text = row[COLUMN_OF_THE_CONTROL_RATE]
        if rate_text in TEXTS_THAT_MEAN_NO_CONTROL_RATE:
            continue
        rates.append(float(rate_text))
    return rates


def summary_lines(rows: list[list[str]]) -> list[str]:
    outcomes = [row[COLUMN_OF_THE_OUTCOME] for row in rows]
    trials = len(outcomes)
    successes = outcomes.count("success")
    lower, upper = wilson_interval(successes, trials)
    rate_text = "-"
    if trials > 0:
        rate_text = f"{successes / trials:.2f}"
    lines = [f"trials {trials} successes {successes} rate {rate_text} wilson_95_percent {lower:.2f}..{upper:.2f}"]
    places = sorted({row[COLUMN_OF_THE_PLACE] for row in rows})
    for place in places:
        outcomes_at_place = [row[COLUMN_OF_THE_OUTCOME] for row in rows if row[COLUMN_OF_THE_PLACE] == place]
        marks = "".join(mark_of(outcome) for outcome in outcomes_at_place)
        lines.append(f"place {place}: {outcomes_at_place.count('success')}/{len(outcomes_at_place)} {marks}")
    rates = control_rates_of(rows)
    if len(rates) > 0:
        lines.append(f"control_rate_hz lowest {min(rates):.2f} mean {sum(rates) / len(rates):.2f}")
    return lines


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as trials_file:
        rows = [line.rstrip("\n").split("\t") for line in trials_file if line.strip() != ""]
    print("\n".join(summary_lines(rows)))


if __name__ == "__main__":
    main()
