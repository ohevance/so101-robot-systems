"""하나씩 바꾼 학습(변형)을 기본값의 학습과 견준다.

함께 견줄 것들(설정값 하나의 여러 값, 또는 과제에서 바꾼 것의 한 묶음)마다 표 하나와 그림의 칸 하나를 만든다.
표의 한 줄은 변형 하나이고, 시드 여러 개의 결과를 모은 것이다.

- 통과: 학습을 마친 정책의 평균 오차(목표 300개)가 기준(1.5cm) 이하인 시드의 수
- 오차: 그 평균 오차의 가운데값(가장 작은 시드~가장 큰 시드). 학습이 끝까지 가지 못한 시드는 빼고, 그 수를 적는다
- 처음 이른 스텝: 학습하는 동안의 평가가 기준 이하로 처음 내려온 스텝. 이르지 못한 시드는 가장 늦은 것으로 친다
- 튄 구간: 오차가 5cm 이하로 내려온 뒤에 다시 10cm를 넘은 구간의 수(count_the_excursions_of_the_error.py)
- 벌어짐: 학습의 뒤쪽 절반에서, 가장 큰 시드의 오차가 가장 작은 시드의 몇 배인가(평가마다 셈한 것의 가운데값).
  작을수록 시드가 바뀌어도 비슷하게 배우는 것이다
- 기본값과 견줌: 시드들의 범위가 기본값의 범위와 겹치지 않을 때만 '모두 작음'이나 '모두 큼'으로 적는다.
  시드가 다섯 개씩일 때, 두 값이 같아도 우연히 이렇게 갈라지는 비율은 0.8%다. 겹치면 '겹침'이다(차이를 말할 수 없음).

그림: 학습하는 동안의 평가 오차. 선은 시드들의 가운데값, 옅은 띠는 가장 작은 시드에서 가장 큰 시드까지다.
      검은 선이 기본값이다. 설정값의 그림에서는 파랑이 기본값보다 작은 값, 주황이 큰 값(또는 켜고 끄는 설정의
      다른 쪽)이다. 과제의 그림에서는 변형마다 색이 다르고 이름을 함께 적는다.

실행: python compare_the_variants.py --what ppo --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더> --picture <그림 파일>
"""

import argparse
import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    CRITERION_IN_CENTIMETERS,
    DOTS_PER_INCH,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    TICKS_OF_THE_DISTANCE,
    TICKS_OF_THE_STEPS,
    ResultOfOneTraining,
    first_evaluation_inside_the_criterion,
    result_of_the_training_in,
    short_text_of_a_number,
    text_of_the_range,
    ticks_inside,
)
from count_the_excursions_of_the_error import NAME_OF_THE_LOG, excursions_in, rows_with_an_error
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from ppo import SettingsOfPpo
from sac import SettingsOfSac
from variants_of_the_trainings import (
    ALL_VARIANTS,
    NAME_OF_PPO_IN_THE_COMMAND,
    NAME_OF_SAC_IN_THE_COMMAND,
    NAME_OF_THE_TASK_IN_THE_COMMAND,
    VARIANTS_OF_THE_ALGORITHMS,
    VARIANTS_OF_THE_TASK,
)

DEFAULT_SETTINGS = {NAME_OF_PPO_IN_THE_COMMAND: SettingsOfPpo(), NAME_OF_SAC_IN_THE_COMMAND: SettingsOfSac()}
# 엔트로피 계수의 기본값은 숫자가 아니라 '학습하면서 맞춤'이다. 시드 다섯 개의 끝에서 0.005~0.007이었으므로,
# 고정한 값이 그보다 큰지 작은지를 이 숫자로 가린다.
WHERE_THE_LEARNED_ENTROPY_COEFFICIENT_SETTLED = 0.006
NUMBERS_FOR_ON_AND_OFF = {"true": 1.0, "false": 0.0}
COLUMNS_OF_THE_FIGURE = 2
WIDTH_OF_A_PANEL_IN_INCHES = 5.6
HEIGHT_OF_A_PANEL_IN_INCHES = 3.5
COLOR_OF_THE_DEFAULT = "#191919"
COLORS_BELOW_THE_DEFAULT = ("#257de0", "#7fb6f2")
COLORS_ABOVE_THE_DEFAULT = ("#f47230", "#a83c08")
# 크고 작음이 없는 변형들의 색. 묶음 하나에 넷까지다.
COLORS_OF_THE_VARIANTS_OF_THE_TASK = ("#257de0", "#f47230", "#00b894", "#f2a600")
NAME_OF_THE_DEFAULT_TASK = "default"
OPACITY_OF_A_BAND = 0.12


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="하나씩 바꾼 학습을 기본값의 학습과 견준다.")
    parser.add_argument("--what", choices=tuple(ALL_VARIANTS), required=True, help="무엇을 바꾼 변형들인가")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--picture", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


@dataclass
class ResultsOfOneValue:
    """설정값 하나를 한 값으로 놓고 시드마다 학습한 결과. results에는 끝까지 간 시드만 있다."""

    text_of_the_value: str
    number_for_the_order: float
    is_the_default: bool
    results: list[ResultOfOneTraining]
    number_of_failed_seeds: int
    number_of_excursions: int

    def mean_distances(self) -> list[float]:
        return [float(numpy.mean(result.distances_at_the_end_in_centimeters)) for result in self.results]

    def mean_distances_of_all_seeds(self) -> list[float]:
        """기본값과 견줄 때 쓴다. 끝까지 가지 못한 시드의 오차는 무한대로 친다."""
        return self.mean_distances() + [math.inf] * self.number_of_failed_seeds

    def first_steps(self) -> list[float]:
        """시드마다 기준에 처음 이른 스텝. 이르지 못한 시드와 끝까지 가지 못한 시드는 무한대로 적는다."""
        steps = [math.inf] * self.number_of_failed_seeds
        for result in self.results:
            first_inside = first_evaluation_inside_the_criterion(result)
            if first_inside is None:
                steps.append(math.inf)
            else:
                steps.append(float(first_inside.steps))
        return steps

    def spread_of_the_seeds(self) -> float:
        """뒤쪽 절반의 평가마다, 가장 큰 시드의 오차가 가장 작은 시드의 몇 배인지 셈한 것의 가운데값."""
        distances = numpy.array(distances_during_the_training(self.results))
        later_distances = distances[:, distances.shape[1] // 2 :]
        return float(numpy.median(later_distances.max(axis=0) / later_distances.min(axis=0)))


def distances_during_the_training(results: list[ResultOfOneTraining]) -> list[list[float]]:
    """시드마다, 학습하는 동안의 평가 오차(cm)를 차례로 늘어놓은 것."""
    distances = []
    for result in results:
        distances.append([evaluation.mean_distance_in_centimeters for evaluation in result.evaluations])
    return distances


def number_for_the_order_of(value: object) -> float:
    """값의 크기 순서를 정하는 숫자. 꺼짐은 0, 켜짐은 1, None(학습하면서 맞춤)은 학습이 맞춘 값이다."""
    if value is None:
        return WHERE_THE_LEARNED_ENTROPY_COEFFICIENT_SETTLED
    return float(value)


def text_of_the_default(value: object) -> str:
    if value is None:
        return "learned"
    if isinstance(value, bool):
        return str(value).lower()
    return f"{value:g}"


def results_of_one_value_in(folder_of_the_seeds: Path, text: str, value: object) -> ResultsOfOneValue:
    """폴더에서 시드들의 결과를 읽어 모은다. 값 하나의 표 한 줄과 그림의 선 하나가 된다."""
    results = []
    number_of_failed_seeds = 0
    number_of_excursions = 0
    for folder in sorted(folder_of_the_seeds.glob("seed_*")):
        number_of_excursions += len(excursions_in(rows_with_an_error(folder / NAME_OF_THE_LOG)))
        if (folder / NAME_OF_THE_TABLE_OF_THE_EVALUATION).is_file():
            results.append(result_of_the_training_in(folder))
        else:
            number_of_failed_seeds += 1
    return ResultsOfOneValue(
        text_of_the_value=text,
        number_for_the_order=number_for_the_order_of(value),
        is_the_default=False,
        results=results,
        number_of_failed_seeds=number_of_failed_seeds,
        number_of_excursions=number_of_excursions,
    )


def results_of_the_default_in(folder: Path, text: str, value: object) -> ResultsOfOneValue:
    default = results_of_one_value_in(folder, text, value)
    default.is_the_default = True
    return default


def results_by_setting(algorithm: str, folder_of_the_default: Path, folder: Path) -> dict[str, list[ResultsOfOneValue]]:
    """설정값의 이름마다, 기본값과 변형들의 결과를 값이 작은 것부터 늘어놓은 것. 아직 학습하지 않은 변형은 뺀다."""
    default_values = dataclasses.asdict(DEFAULT_SETTINGS[algorithm])
    values_of_the_settings: dict[str, list[ResultsOfOneValue]] = {}
    for variant in VARIANTS_OF_THE_ALGORITHMS[algorithm]:
        folder_of_the_variant = folder / variant.name_of_the_folder()
        if not folder_of_the_variant.is_dir():
            continue
        name = variant.name_of_the_setting
        if name not in values_of_the_settings:
            default_value = default_values[name]
            text_of_the_value = text_of_the_default(default_value)
            values_of_the_settings[name] = [
                results_of_the_default_in(folder_of_the_default, text_of_the_value, default_value)
            ]
        text = variant.text_of_the_value
        value = NUMBERS_FOR_ON_AND_OFF.get(text, text)
        values_of_the_settings[name].append(results_of_one_value_in(folder_of_the_variant, text, value))
    for values in values_of_the_settings.values():
        values.sort(key=order_of_a_value)
    return values_of_the_settings


def order_of_a_value(value: ResultsOfOneValue) -> float:
    return value.number_for_the_order


def results_by_group_of_the_task(folder_of_the_default: Path, folder: Path) -> dict[str, list[ResultsOfOneValue]]:
    """과제의 묶음마다, 기본값을 맨 앞에 두고 변형들의 결과를 목록의 차례로 늘어놓은 것."""
    values_of_the_groups: dict[str, list[ResultsOfOneValue]] = {}
    for variant in VARIANTS_OF_THE_TASK:
        folder_of_the_variant = folder / variant.name_of_the_folder()
        if not folder_of_the_variant.is_dir():
            continue
        if variant.group not in values_of_the_groups:
            default = results_of_the_default_in(folder_of_the_default, NAME_OF_THE_DEFAULT_TASK, 0.0)
            values_of_the_groups[variant.group] = [default]
        place = float(len(values_of_the_groups[variant.group]))
        values_of_the_groups[variant.group].append(results_of_one_value_in(folder_of_the_variant, variant.name, place))
    return values_of_the_groups


def relation_to_the_default(numbers: list[float], numbers_of_the_default: list[float]) -> str:
    """시드들의 범위가 기본값의 범위와 겹치지 않을 때만 크거나 작다고 말한다."""
    if max(numbers) < min(numbers_of_the_default):
        return "모두 작음"
    if min(numbers) > max(numbers_of_the_default):
        return "모두 큼"
    return "겹침"


def text_of_the_first_steps(steps: list[float]) -> str:
    """처음 이른 스텝의 가운데값과 범위. 이르지 못한 시드가 있으면 이른 시드의 수를 적는다."""
    steps_that_reached = [step for step in steps if math.isfinite(step)]
    if not steps_that_reached:
        return "모두 이르지 못함"
    text = text_of_the_range(steps_that_reached, 0)
    if len(steps_that_reached) < len(steps):
        return f"{text} [{len(steps)}개 가운데 {len(steps_that_reached)}개만 이름]"
    return text


def print_the_table_of_one_group(name: str, values: list[ResultsOfOneValue]) -> None:
    default = next(value for value in values if value.is_the_default)
    print(f"[{name}] 기본값 {default.text_of_the_value}")
    width = max(len(value.text_of_the_value) for value in values)
    for value in values:
        print(f"  {value.text_of_the_value:>{width}} | {line_of_the_table(value, default)}")


def line_of_the_table(value: ResultsOfOneValue, default: ResultsOfOneValue) -> str:
    means = value.mean_distances()
    number_of_seeds = len(means) + value.number_of_failed_seeds
    if not means:
        return f"시드 {number_of_seeds}개 모두 학습이 끝까지 가지 못함"
    number_of_passes = sum(1 for mean in means if mean <= CRITERION_IN_CENTIMETERS)
    seconds = [result.seconds_of_the_training for result in value.results]
    line = (
        f"통과 {number_of_passes}/{number_of_seeds}"
        f" | 오차 {text_of_the_range(means, 2)} cm"
        f" | 처음 이른 스텝 {text_of_the_first_steps(value.first_steps())}"
        f" | 튄 구간 {value.number_of_excursions}개 | 벌어짐 {value.spread_of_the_seeds():.1f}배"
        f" | 학습 {numpy.median(seconds):,.0f}초"
    )
    if value.number_of_failed_seeds > 0:
        line += f" | 끝까지 가지 못한 시드 {value.number_of_failed_seeds}개"
    if value.is_the_default:
        return line
    errors = relation_to_the_default(value.mean_distances_of_all_seeds(), default.mean_distances_of_all_seeds())
    steps = relation_to_the_default(value.first_steps(), default.first_steps())
    return f"{line} | 기본값과 견줌: 오차 {errors}, 스텝 {steps}"


def colors_of_the_values(values: list[ResultsOfOneValue]) -> list[str]:
    """설정값의 색. 기본값보다 작은 쪽과 큰 쪽을 다른 색으로, 기본값에 가까운 것부터 차례로 앞의 색을 쓴다."""
    place_of_the_default = next(place for place, value in enumerate(values) if value.is_the_default)
    colors = []
    for place in range(len(values)):
        if place < place_of_the_default:
            colors.append(COLORS_BELOW_THE_DEFAULT[place_of_the_default - place - 1])
        elif place > place_of_the_default:
            colors.append(COLORS_ABOVE_THE_DEFAULT[place - place_of_the_default - 1])
        else:
            colors.append(COLOR_OF_THE_DEFAULT)
    return colors


def colors_of_the_task(values: list[ResultsOfOneValue]) -> list[str]:
    """과제의 변형의 색. 맨 앞의 기본값은 검정이고, 나머지는 목록의 차례대로다."""
    return [COLOR_OF_THE_DEFAULT, *COLORS_OF_THE_VARIANTS_OF_THE_TASK[: len(values) - 1]]


def draw_one_group(panel: Axes, name: str, values: list[ResultsOfOneValue], colors: list[str]) -> None:
    for value, color in zip(values, colors, strict=True):
        if not value.results:
            continue
        steps = [evaluation.steps for evaluation in value.results[0].evaluations]
        distances = numpy.array(distances_during_the_training(value.results))
        label = value.text_of_the_value
        if value.is_the_default and label != NAME_OF_THE_DEFAULT_TASK:
            label += " (default)"
        panel.fill_between(
            steps, distances.min(axis=0), distances.max(axis=0), color=color, alpha=OPACITY_OF_A_BAND, linewidth=0.0
        )
        panel.plot(steps, numpy.median(distances, axis=0), color=color, linewidth=1.8, label=label)
    panel.axhline(CRITERION_IN_CENTIMETERS, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.0)
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_xticks(ticks_inside(panel.get_xlim(), TICKS_OF_THE_STEPS))
    panel.set_yticks(ticks_inside(panel.get_ylim(), TICKS_OF_THE_DISTANCE))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_formatter(FuncFormatter(short_text_of_a_number))
        axis.set_minor_formatter(NullFormatter())
    panel.set_title(name, fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    panel.set_xlabel("environment steps", fontsize=9, color=COLOR_OF_THE_TEXT)
    panel.set_ylabel("mean distance (cm)", fontsize=9, color=COLOR_OF_THE_TEXT)
    panel.tick_params(labelsize=8.5)
    panel.grid(visible=True, which="major", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.legend(fontsize=8.5, frameon=False, loc="lower left")
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_all_groups(
    values_of_the_groups: dict[str, list[ResultsOfOneValue]],
    colors_of_a_group: Callable[[list[ResultsOfOneValue]], list[str]],
    file_of_the_picture: Path,
) -> None:
    number_of_rows = math.ceil(len(values_of_the_groups) / COLUMNS_OF_THE_FIGURE)
    size = (WIDTH_OF_A_PANEL_IN_INCHES * COLUMNS_OF_THE_FIGURE, HEIGHT_OF_A_PANEL_IN_INCHES * number_of_rows)
    figure = Figure(figsize=size)
    panels = figure.subplots(number_of_rows, COLUMNS_OF_THE_FIGURE, squeeze=False).flatten()
    for panel, (name, values) in zip(panels, values_of_the_groups.items(), strict=False):
        draw_one_group(panel, name, values, colors_of_a_group(values))
    for empty_panel in panels[len(values_of_the_groups) :]:
        empty_panel.set_visible(False)
    figure.tight_layout()
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {file_of_the_picture}")


def main() -> None:
    arguments = parsed_arguments()
    if arguments.what == NAME_OF_THE_TASK_IN_THE_COMMAND:
        values_of_the_groups = results_by_group_of_the_task(arguments.default, arguments.variants)
        colors_of_a_group = colors_of_the_task
    else:
        values_of_the_groups = results_by_setting(arguments.what, arguments.default, arguments.variants)
        colors_of_a_group = colors_of_the_values
    for name, values in values_of_the_groups.items():
        print_the_table_of_one_group(name, values)
    draw_all_groups(values_of_the_groups, colors_of_a_group, arguments.picture)


if __name__ == "__main__":
    main()
