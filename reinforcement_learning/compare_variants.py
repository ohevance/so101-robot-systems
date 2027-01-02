"""설정을 하나씩 바꾼 학습(변형)을 기본값으로 한 학습과 비교한다.

함께 비교할 것들(설정값 하나의 여러 값, 또는 과제에서 바꾼 것 한 묶음)마다 표 하나와 그래프 하나를 만든다.
표의 한 줄은 변형 하나이고, 여러 시드의 결과를 모은 것이다.

- 통과: 학습을 마친 정책의 평균 오차(목표 300개)가 합격 기준(1.5cm) 이하인 시드의 수
- 오차: 그 평균 오차의 중앙값(최솟값~최댓값). 학습을 끝내지 못한 시드는 빼고, 몇 개인지 적는다
- 처음 통과한 스텝: 학습하는 동안의 평가가 처음으로 기준을 통과한 스텝. 통과하지 못한 시드는 가장 늦은 것으로 계산한다
- 튄 구간: 오차가 5cm 이하로 내려온 뒤에 다시 10cm를 넘은 구간의 수(count_error_excursions.py)
- 시드 차이: 학습의 뒤쪽 절반에서, 오차가 가장 큰 시드가 가장 작은 시드의 몇 배인가(평가마다 계산한 값의 중앙값).
  작을수록 시드가 바뀌어도 비슷하게 학습한다는 뜻이다
- 기본값과 비교: 시드들의 범위가 기본값의 범위와 겹치지 않을 때만 '모두 작음'이나 '모두 큼'으로 적는다. 시드가 5개씩일
  때, 실제로는 차이가 없는데 우연히 이렇게 나뉠 확률은 0.8%다. 겹치면 '겹침'으로 적는다(차이가 있다고 말할 수 없다).

그림: 학습하는 동안의 평가 오차. 선은 시드들의 중앙값이고, 옅은 띠는 최솟값에서 최댓값까지다.
검은 선이 기본값이다. 설정값을 바꾼 그림에서는 파랑이 기본값보다 작은 값, 주황이 큰 값(또는 켜고 끄는 설정의 다른
쪽)이다. 과제를 바꾼 그림에서는 변형마다 색이 다르고 이름을 함께 적는다.

실행: python compare_variants.py --variant-kind ppo --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더> --image <그림을 저장할 파일>
"""

import argparse
import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
from compare_ppo_and_sac import (
    DOTS_PER_INCH,
    ERROR_TICKS,
    EVALUATION_TABLE_NAME,
    GRID_COLOR,
    SECONDARY_TEXT_COLOR,
    STEP_TICKS,
    SUCCESS_THRESHOLD_CM,
    TEXT_COLOR,
    TrainingResult,
    find_first_passing_evaluation,
    format_median_and_range,
    format_short_number,
    read_training_result,
    select_ticks_in_range,
)
from count_error_excursions import LOG_FILE_NAME, find_excursions, read_rows_with_error
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from ppo import PpoSettings
from sac import SacSettings
from training_variants import (
    ALGORITHM_VARIANTS,
    ALL_VARIANTS,
    PPO_ARGUMENT,
    SAC_ARGUMENT,
    TASK_ARGUMENT,
    TASK_VARIANTS,
)

DEFAULT_SETTINGS = {PPO_ARGUMENT: PpoSettings(), SAC_ARGUMENT: SacSettings()}
# 엔트로피 계수의 기본값은 숫자가 아니라 '학습하면서 조절함'이다. 시드 5개의 학습이 끝났을 때 0.005~0.007이었으므로,
# 고정한 값이 그보다 큰지 작은지를 이 숫자로 정한다.
LEARNED_ENTROPY_COEFFICIENT = 0.006
BOOLEAN_NUMBERS = {"true": 1.0, "false": 0.0}
FIGURE_COLUMN_COUNT = 2
PANEL_WIDTH_INCHES = 5.6
PANEL_HEIGHT_INCHES = 3.5
DEFAULT_COLOR = "#191919"
SMALLER_VALUE_COLORS = ("#257de0", "#7fb6f2")
LARGER_VALUE_COLORS = ("#f47230", "#a83c08")
# 크고 작음으로 나눌 수 없는 변형들의 색. 한 묶음에 4개까지다.
TASK_VARIANT_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
DEFAULT_TASK_NAME = "default"
BAND_OPACITY = 0.12


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="설정을 하나씩 바꾼 학습을 기본값으로 한 학습과 비교한다.")
    parser.add_argument("--variant-kind", choices=tuple(ALL_VARIANTS), required=True, help="무엇을 바꾼 변형들인가")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--image", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


@dataclass
class ValueResults:
    """설정값 하나를 한 값으로 정하고 시드마다 학습한 결과. results에는 학습을 끝낸 시드만 있다."""

    value_text: str
    sort_number: float
    is_default: bool
    results: list[TrainingResult]
    failed_seed_count: int
    excursion_count: int

    def compute_mean_errors(self) -> list[float]:
        return [float(numpy.mean(result.final_errors_cm)) for result in self.results]

    def compute_mean_errors_of_all_seeds(self) -> list[float]:
        """기본값과 비교할 때 쓴다. 학습을 끝내지 못한 시드의 오차는 무한대로 계산한다."""
        return self.compute_mean_errors() + [math.inf] * self.failed_seed_count

    def find_first_passing_steps(self) -> list[float]:
        """시드마다 기준을 처음 통과한 스텝. 통과하지 못한 시드와 학습을 끝내지 못한 시드는 무한대로 적는다."""
        steps = [math.inf] * self.failed_seed_count
        for result in self.results:
            first_passing_evaluation = find_first_passing_evaluation(result)
            if first_passing_evaluation is None:
                steps.append(math.inf)
            else:
                steps.append(float(first_passing_evaluation.environment_steps))
        return steps

    def compute_seed_spread(self) -> float:
        """학습의 뒤쪽 절반에서, 평가마다 오차가 가장 큰 시드가 가장 작은 시드의 몇 배인지 계산하고 그 중앙값을
        구한다."""
        evaluation_errors = numpy.array(collect_evaluation_errors(self.results))
        later_errors = evaluation_errors[:, evaluation_errors.shape[1] // 2 :]
        return float(numpy.median(later_errors.max(axis=0) / later_errors.min(axis=0)))


def collect_evaluation_errors(results: list[TrainingResult]) -> list[list[float]]:
    """시드마다, 학습하는 동안의 평가 오차(cm)를 순서대로 모은 것."""
    evaluation_errors = []
    for result in results:
        evaluation_errors.append([evaluation.mean_error_cm for evaluation in result.evaluations])
    return evaluation_errors


def get_sort_number(setting_value: object) -> float:
    """값을 크기 순서로 정렬할 때 쓰는 숫자. 꺼짐은 0, 켜짐은 1, None(학습하면서 조절함)은 학습이 끝났을 때의
    값이다."""
    if setting_value is None:
        return LEARNED_ENTROPY_COEFFICIENT
    return float(setting_value)


def format_default_value(default_value: object) -> str:
    if default_value is None:
        return "learned"
    if isinstance(default_value, bool):
        return str(default_value).lower()
    return f"{default_value:g}"


def read_value_results(seeds_directory: Path, value_text: str, setting_value: object) -> ValueResults:
    """폴더에서 시드들의 결과를 읽어 모은다. 결과 하나가 표의 한 줄과 그림의 선 하나가 된다."""
    results = []
    failed_seed_count = 0
    excursion_count = 0
    for directory in sorted(seeds_directory.glob("seed_*")):
        excursion_count += len(find_excursions(read_rows_with_error(directory / LOG_FILE_NAME)))
        if (directory / EVALUATION_TABLE_NAME).is_file():
            results.append(read_training_result(directory))
        else:
            failed_seed_count += 1
    return ValueResults(
        value_text=value_text,
        sort_number=get_sort_number(setting_value),
        is_default=False,
        results=results,
        failed_seed_count=failed_seed_count,
        excursion_count=excursion_count,
    )


def read_default_results(directory: Path, value_text: str, default_value: object) -> ValueResults:
    default_results = read_value_results(directory, value_text, default_value)
    default_results.is_default = True
    return default_results


def read_results_by_setting(algorithm: str, default_directory: Path, directory: Path) -> dict[str, list[ValueResults]]:
    """설정값의 이름마다, 기본값과 변형들의 결과를 값이 작은 것부터 정렬한 것. 아직 학습하지 않은 변형은 뺀다."""
    default_values = dataclasses.asdict(DEFAULT_SETTINGS[algorithm])
    results_by_setting_name: dict[str, list[ValueResults]] = {}
    for variant in ALGORITHM_VARIANTS[algorithm]:
        variant_directory = directory / variant.get_directory_name()
        if not variant_directory.is_dir():
            continue
        group_name = variant.setting_name
        if group_name not in results_by_setting_name:
            default_value = default_values[group_name]
            default_text = format_default_value(default_value)
            results_by_setting_name[group_name] = [read_default_results(default_directory, default_text, default_value)]
        value_text = variant.value_text
        setting_value = BOOLEAN_NUMBERS.get(value_text, value_text)
        results_by_setting_name[group_name].append(read_value_results(variant_directory, value_text, setting_value))
    for group_results in results_by_setting_name.values():
        group_results.sort(key=get_sort_key)
    return results_by_setting_name


def get_sort_key(value_results: ValueResults) -> float:
    return value_results.sort_number


def read_results_by_task_group(default_directory: Path, directory: Path) -> dict[str, list[ValueResults]]:
    """과제의 묶음마다, 기본값을 맨 앞에 두고 변형들의 결과를 목록의 순서대로 모은 것."""
    results_by_group_name: dict[str, list[ValueResults]] = {}
    for variant in TASK_VARIANTS:
        variant_directory = directory / variant.get_directory_name()
        if not variant_directory.is_dir():
            continue
        if variant.group not in results_by_group_name:
            default = read_default_results(default_directory, DEFAULT_TASK_NAME, 0.0)
            results_by_group_name[variant.group] = [default]
        variant_position = float(len(results_by_group_name[variant.group]))
        results_by_group_name[variant.group].append(
            read_value_results(variant_directory, variant.name, variant_position)
        )
    return results_by_group_name


def compare_with_default(numbers: list[float], default_numbers: list[float]) -> str:
    """시드들의 범위가 기본값의 범위와 겹치지 않을 때만 크거나 작다고 말한다."""
    if max(numbers) < min(default_numbers):
        return "모두 작음"
    if min(numbers) > max(default_numbers):
        return "모두 큼"
    return "겹침"


def format_first_steps(steps: list[float]) -> str:
    """기준을 처음 통과한 스텝의 중앙값과 범위. 통과하지 못한 시드가 있으면 통과한 시드의 수를 적는다."""
    reached_steps = [step for step in steps if math.isfinite(step)]
    if not reached_steps:
        return "모두 통과 못 함"
    steps_text = format_median_and_range(reached_steps, 0)
    if len(reached_steps) < len(steps):
        return f"{steps_text} [{len(steps)}개 가운데 {len(reached_steps)}개만 통과]"
    return steps_text


def print_group_table(group_name: str, values: list[ValueResults]) -> None:
    default = next(value_results for value_results in values if value_results.is_default)
    print(f"[{group_name}] 기본값 {default.value_text}")
    width = max(len(value_results.value_text) for value_results in values)
    for value_results in values:
        print(f"  {value_results.value_text:>{width}} | {format_table_row(value_results, default)}")


def format_table_row(value_results: ValueResults, default: ValueResults) -> str:
    mean_errors_cm = value_results.compute_mean_errors()
    seed_count = len(mean_errors_cm) + value_results.failed_seed_count
    if not mean_errors_cm:
        return f"시드 {seed_count}개 모두 학습을 끝내지 못함"
    pass_count = sum(1 for mean in mean_errors_cm if mean <= SUCCESS_THRESHOLD_CM)
    training_times_s = [result.training_time_s for result in value_results.results]
    line = (
        f"통과 {pass_count}/{seed_count}"
        f" | 오차 {format_median_and_range(mean_errors_cm, 2)} cm"
        f" | 처음 통과한 스텝 {format_first_steps(value_results.find_first_passing_steps())}"
        f" | 튄 구간 {value_results.excursion_count}개 | 시드 차이 {value_results.compute_seed_spread():.1f}배"
        f" | 학습 {numpy.median(training_times_s):,.0f}초"
    )
    if value_results.failed_seed_count > 0:
        line += f" | 학습을 끝내지 못한 시드 {value_results.failed_seed_count}개"
    if value_results.is_default:
        return line
    error_relation = compare_with_default(
        value_results.compute_mean_errors_of_all_seeds(), default.compute_mean_errors_of_all_seeds()
    )
    steps = compare_with_default(value_results.find_first_passing_steps(), default.find_first_passing_steps())
    return f"{line} | 기본값과 비교: 오차 {error_relation}, 스텝 {steps}"


def choose_value_colors(values: list[ValueResults]) -> list[str]:
    """설정값의 색. 기본값보다 작은 값과 큰 값을 다른 색으로 나누고, 기본값에 가까운 것부터 목록 앞쪽의 색을 쓴다."""
    default_index = next(
        variant_position for variant_position, value_results in enumerate(values) if value_results.is_default
    )
    colors = []
    for variant_position in range(len(values)):
        if variant_position < default_index:
            colors.append(SMALLER_VALUE_COLORS[default_index - variant_position - 1])
        elif variant_position > default_index:
            colors.append(LARGER_VALUE_COLORS[variant_position - default_index - 1])
        else:
            colors.append(DEFAULT_COLOR)
    return colors


def choose_task_colors(values: list[ValueResults]) -> list[str]:
    """과제 변형의 색. 맨 앞의 기본값은 검정이고, 나머지는 목록의 순서대로 정한다."""
    return [DEFAULT_COLOR, *TASK_VARIANT_COLORS[: len(values) - 1]]


def draw_group(panel: Axes, group_name: str, values: list[ValueResults], colors: list[str]) -> None:
    for value_results, color in zip(values, colors, strict=True):
        if not value_results.results:
            continue
        steps = [evaluation.environment_steps for evaluation in value_results.results[0].evaluations]
        evaluation_errors = numpy.array(collect_evaluation_errors(value_results.results))
        label = value_results.value_text
        if value_results.is_default and label != DEFAULT_TASK_NAME:
            label += " (default)"
        panel.fill_between(
            steps,
            evaluation_errors.min(axis=0),
            evaluation_errors.max(axis=0),
            color=color,
            alpha=BAND_OPACITY,
            linewidth=0.0,
        )
        panel.plot(steps, numpy.median(evaluation_errors, axis=0), color=color, linewidth=1.8, label=label)
    panel.axhline(SUCCESS_THRESHOLD_CM, color=SECONDARY_TEXT_COLOR, linestyle=(0, (4, 3)), linewidth=1.0)
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_xticks(select_ticks_in_range(panel.get_xlim(), STEP_TICKS))
    panel.set_yticks(select_ticks_in_range(panel.get_ylim(), ERROR_TICKS))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_major_formatter(FuncFormatter(format_short_number))
        axis.set_minor_formatter(NullFormatter())
    panel.set_title(group_name, fontsize=11, color=TEXT_COLOR, loc="left")
    panel.set_xlabel("environment steps", fontsize=9, color=TEXT_COLOR)
    panel.set_ylabel("mean distance (cm)", fontsize=9, color=TEXT_COLOR)
    panel.tick_params(labelsize=8.5)
    panel.grid(visible=True, which="major", color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.legend(fontsize=8.5, frameon=False, loc="lower left")
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_all_groups(
    results_by_group_name: dict[str, list[ValueResults]],
    choose_group_colors: Callable[[list[ValueResults]], list[str]],
    figure_file: Path,
) -> None:
    row_count = math.ceil(len(results_by_group_name) / FIGURE_COLUMN_COUNT)
    figure_size = (PANEL_WIDTH_INCHES * FIGURE_COLUMN_COUNT, PANEL_HEIGHT_INCHES * row_count)
    figure = Figure(figsize=figure_size)
    panels = figure.subplots(row_count, FIGURE_COLUMN_COUNT, squeeze=False).flatten()
    for panel, (group_name, values) in zip(panels, results_by_group_name.items(), strict=False):
        draw_group(panel, group_name, values, choose_group_colors(values))
    for empty_panel in panels[len(results_by_group_name) :]:
        empty_panel.set_visible(False)
    figure.tight_layout()
    figure.savefig(figure_file, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {figure_file}")


def main() -> None:
    arguments = parse_arguments()
    if arguments.variant_kind == TASK_ARGUMENT:
        results_by_group_name = read_results_by_task_group(arguments.default, arguments.variants)
        choose_group_colors = choose_task_colors
    else:
        results_by_group_name = read_results_by_setting(arguments.variant_kind, arguments.default, arguments.variants)
        choose_group_colors = choose_value_colors
    for group_name, values in results_by_group_name.items():
        print_group_table(group_name, values)
    draw_all_groups(results_by_group_name, choose_group_colors, arguments.image)


if __name__ == "__main__":
    main()
