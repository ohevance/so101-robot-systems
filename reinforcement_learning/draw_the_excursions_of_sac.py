"""SAC의 시드마다, 학습하는 동안의 오차(왼쪽)와 행동 가치의 예측(오른쪽)을 한 줄에 나란히 그린다.

왼쪽: 탐색 잡음이 있는 행동의 오차. 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간을 옅게 칠한다
     (count_the_excursions_of_the_error.py가 세는 구간과 같다).
오른쪽: 행동 가치의 평균(예측)과, 그때 받은 보상으로 셈한 값. 둘이 벌어지면 예측이 받은 것과 다르다는 뜻이다.

실행: python draw_the_excursions_of_sac.py --folder <seed_1, seed_2 … 폴더가 든 폴더> --picture <저장할 그림>
"""

import argparse
from pathlib import Path

from count_the_excursions_of_the_error import (
    COLUMN_OF_THE_ACTION_VALUE,
    COLUMN_OF_THE_ERROR,
    COLUMN_OF_THE_SUM_OF_REWARDS,
    DISCOUNT,
    NAME_OF_THE_LOG,
    STEPS_OF_ONE_EPISODE,
    excursions_in,
    rows_with_an_error,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SIZE_OF_ONE_ROW_IN_INCHES = (9.0, 1.75)
DOTS_PER_INCH = 200
STEPS_OF_A_THOUSAND = 1_000.0
CRITERION_CM = 1.5
COLOR_OF_THE_ERROR = "#f47230"
COLOR_OF_THE_PREDICTION = "#7a4fc9"
COLOR_OF_THE_RECEIVED = "#2e8b57"
COLOR_OF_AN_EXCURSION = "#fbd9c5"
COLOR_OF_THE_SECONDARY_TEXT = "#666666"
COLOR_OF_THE_GRID = "#e3e3e3"
TICKS_OF_THE_ERROR = (1, 3, 10, 30)
LIMITS_OF_THE_ERROR = (0.6, 40.0)
LIMITS_OF_THE_VALUE = (-35.0, 50.0)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC의 시드마다 오차와 행동 가치를 나란히 그린다.")
    parser.add_argument("--folder", type=Path, required=True, help="seed_1, seed_2 … 폴더가 든 폴더")
    parser.add_argument("--picture", type=Path, required=True, help="저장할 그림(png)")
    return parser.parse_args()


def dress_the_panel(panel: Axes) -> None:
    panel.grid(visible=True, which="major", color=COLOR_OF_THE_GRID, linewidth=0.7)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_the_error(panel: Axes, rows: list[dict[str, str]], name_of_the_seed: str) -> None:
    thousands_of_steps = [int(row["steps_done"]) / STEPS_OF_A_THOUSAND for row in rows]
    errors = [float(row[COLUMN_OF_THE_ERROR]) for row in rows]
    panel.plot(thousands_of_steps, errors, color=COLOR_OF_THE_ERROR, linewidth=1.2)
    panel.axhline(CRITERION_CM, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=0.9)
    panel.set_yscale("log")
    panel.set_ylim(LIMITS_OF_THE_ERROR)
    panel.set_yticks(TICKS_OF_THE_ERROR, [str(tick) for tick in TICKS_OF_THE_ERROR])
    panel.minorticks_off()
    panel.set_ylabel(name_of_the_seed.replace("_", " "), fontsize=9, fontweight="bold")
    dress_the_panel(panel)


def draw_the_values(panel: Axes, rows: list[dict[str, str]]) -> None:
    thousands_of_steps = []
    predicted_values = []
    values_from_the_rewards = []
    for row in rows:
        if row[COLUMN_OF_THE_ACTION_VALUE] != "nan":
            thousands_of_steps.append(int(row["steps_done"]) / STEPS_OF_A_THOUSAND)
            predicted_values.append(float(row[COLUMN_OF_THE_ACTION_VALUE]))
            sum_of_rewards = float(row[COLUMN_OF_THE_SUM_OF_REWARDS])
            values_from_the_rewards.append(sum_of_rewards / STEPS_OF_ONE_EPISODE / (1.0 - DISCOUNT))
    panel.plot(
        thousands_of_steps, values_from_the_rewards, color=COLOR_OF_THE_RECEIVED, linewidth=1.1, label="received"
    )
    panel.plot(thousands_of_steps, predicted_values, color=COLOR_OF_THE_PREDICTION, linewidth=1.6, label="predicted")
    panel.set_ylim(LIMITS_OF_THE_VALUE)
    dress_the_panel(panel)


def main() -> None:
    arguments = parsed_arguments()
    folders = sorted(arguments.folder.glob("seed_*"))
    width, height_of_one_row = SIZE_OF_ONE_ROW_IN_INCHES
    figure = Figure(figsize=(width, height_of_one_row * len(folders) + 0.7))
    panels = figure.subplots(len(folders), 2, sharex=True, squeeze=False)
    for folder, (left, right) in zip(folders, panels, strict=True):
        rows = rows_with_an_error(folder / NAME_OF_THE_LOG)
        draw_the_error(left, rows, folder.name)
        draw_the_values(right, rows)
        for excursion in excursions_in(rows):
            for panel in (left, right):
                panel.axvspan(
                    excursion.first_step / STEPS_OF_A_THOUSAND,
                    excursion.last_step / STEPS_OF_A_THOUSAND,
                    color=COLOR_OF_AN_EXCURSION,
                    linewidth=0,
                    zorder=0,
                )
    panels[0][0].set_title("Error with exploration noise (cm)", fontsize=10.5)
    panels[0][1].set_title("Action value: predicted and received", fontsize=10.5)
    panels[0][1].legend(fontsize=8, frameon=False, loc="lower right", ncols=2)
    for panel in panels[-1]:
        panel.set_xlabel("environment steps (thousands)", fontsize=9)
    figure.text(
        0.5,
        0.004,
        "shaded: the error went above 10 cm after it had been 5 cm or less.  dashed: criterion 1.5 cm",
        horizontalalignment="center",
        fontsize=8.5,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    figure.tight_layout(rect=(0.0, 0.02, 1.0, 1.0))
    figure.savefig(arguments.picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.picture.name}")


if __name__ == "__main__":
    main()
