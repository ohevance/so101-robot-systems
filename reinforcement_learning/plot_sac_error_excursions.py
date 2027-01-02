"""SAC의 시드마다, 학습하는 동안의 오차(왼쪽)와 행동 가치의 예측(오른쪽)을 한 줄에 나란히 그린다.

왼쪽: 탐색 잡음이 있는 명령으로 움직였을 때의 오차. 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간을 옅게 칠한다
(count_error_excursions.py가 세는 구간과 같다).
오른쪽: 행동 가치의 평균(신경망의 예측)과, 실제로 받은 보상으로 계산한 값. 둘의 차이가 크면 예측이 틀렸다는 뜻이다.

실행: python plot_sac_error_excursions.py --directory <seed_1, seed_2 … 폴더가 있는 폴더> --image <그림을 저장할 파일>
"""

import argparse
from pathlib import Path

from count_error_excursions import (
    ACTION_VALUE_COLUMN,
    DISCOUNT,
    EPISODE_RETURN_COLUMN,
    ERROR_COLUMN,
    LOG_FILE_NAME,
    STEPS_PER_EPISODE,
    find_excursions,
    read_rows_with_error,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROW_SIZE_INCHES = (9.0, 1.75)
DOTS_PER_INCH = 200
STEPS_PER_THOUSAND = 1_000.0
SUCCESS_THRESHOLD_CM = 1.5
ERROR_COLOR = "#f47230"
PREDICTION_COLOR = "#7a4fc9"
RECEIVED_COLOR = "#2e8b57"
EXCURSION_COLOR = "#fbd9c5"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e3e3e3"
ERROR_TICKS = (1, 3, 10, 30)
ERROR_LIMITS = (0.6, 40.0)
VALUE_LIMITS = (-35.0, 50.0)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC의 시드마다 오차와 행동 가치를 나란히 그린다.")
    parser.add_argument("--directory", type=Path, required=True, help="seed_1, seed_2 … 폴더가 있는 폴더")
    parser.add_argument("--image", type=Path, required=True, help="저장할 그림(png)")
    return parser.parse_args()


def style_panel(panel: Axes) -> None:
    panel.grid(visible=True, which="major", color=GRID_COLOR, linewidth=0.7)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_error(panel: Axes, rows: list[dict[str, str]], seed_name: str) -> None:
    steps_in_thousands = [int(row["environment_steps"]) / STEPS_PER_THOUSAND for row in rows]
    errors_cm = [float(row[ERROR_COLUMN]) for row in rows]
    panel.plot(steps_in_thousands, errors_cm, color=ERROR_COLOR, linewidth=1.2)
    panel.axhline(SUCCESS_THRESHOLD_CM, color=SECONDARY_TEXT_COLOR, linestyle=(0, (4, 3)), linewidth=0.9)
    panel.set_yscale("log")
    panel.set_ylim(ERROR_LIMITS)
    panel.set_yticks(ERROR_TICKS, [str(tick) for tick in ERROR_TICKS])
    panel.minorticks_off()
    panel.set_ylabel(seed_name.replace("_", " "), fontsize=9, fontweight="bold")
    style_panel(panel)


def draw_action_values(panel: Axes, rows: list[dict[str, str]]) -> None:
    steps_in_thousands = []
    predicted_values = []
    values_from_rewards = []
    for row in rows:
        if row[ACTION_VALUE_COLUMN] != "nan":
            steps_in_thousands.append(int(row["environment_steps"]) / STEPS_PER_THOUSAND)
            predicted_values.append(float(row[ACTION_VALUE_COLUMN]))
            episode_return = float(row[EPISODE_RETURN_COLUMN])
            values_from_rewards.append(episode_return / STEPS_PER_EPISODE / (1.0 - DISCOUNT))
    panel.plot(steps_in_thousands, values_from_rewards, color=RECEIVED_COLOR, linewidth=1.1, label="received")
    panel.plot(steps_in_thousands, predicted_values, color=PREDICTION_COLOR, linewidth=1.6, label="predicted")
    panel.set_ylim(VALUE_LIMITS)
    style_panel(panel)


def main() -> None:
    arguments = parse_arguments()
    directories = sorted(arguments.directory.glob("seed_*"))
    width, row_height_inches = ROW_SIZE_INCHES
    figure = Figure(figsize=(width, row_height_inches * len(directories) + 0.7))
    panels = figure.subplots(len(directories), 2, sharex=True, squeeze=False)
    for directory, (left, right) in zip(directories, panels, strict=True):
        rows = read_rows_with_error(directory / LOG_FILE_NAME)
        draw_error(left, rows, directory.name)
        draw_action_values(right, rows)
        for excursion in find_excursions(rows):
            for panel in (left, right):
                panel.axvspan(
                    excursion.first_step / STEPS_PER_THOUSAND,
                    excursion.last_step / STEPS_PER_THOUSAND,
                    color=EXCURSION_COLOR,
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
        color=SECONDARY_TEXT_COLOR,
    )
    figure.tight_layout(rect=(0.0, 0.02, 1.0, 1.0))
    figure.savefig(arguments.image, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.image.name}")


if __name__ == "__main__":
    main()
