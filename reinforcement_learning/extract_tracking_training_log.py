"""rsl_rl이 학습하면서 화면에 출력한 글에서 숫자를 읽어, 표와 그림으로 만든다. 학습하는 도중에 지금까지의 상태를 한
줄로 볼 수도 있다.

실행: python extract_tracking_training_log.py --screens <화면에 출력된 글.txt> [...] --names <동작> [...]
      --output-directory <폴더>
      python extract_tracking_training_log.py --screens <화면에 출력된 글.txt> --names <동작> --last-line-only
"""

import argparse
import csv
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

MOTION_STEPS_PER_SECOND = 50
NUMBER_AFTER_NAME_PATTERN = r":\s+(-?[0-9.]+)"
TABLE_NAME = "tracking_training.csv"
FIGURE_NAME = "tracking_training.png"
ITERATION_START_PATTERN = re.compile(r"Learning iteration (\d+)/(\d+)")
PIXELS_PER_INCH = 150


@dataclass(frozen=True)
class IterationRecord:
    """학습의 반복 1회. 글에 없는 값은 0이다(처음 몇 번은 끝난 에피소드가 없어서 값이 없다)."""

    motion: str
    iteration: int
    total_iterations: int
    environment_steps: int
    steps_per_second: int
    episode_duration_s: float
    mean_reward: float
    body_position_error_cm: float


def find_number(text: str, name: str) -> float:
    found = re.search(re.escape(name) + NUMBER_AFTER_NAME_PATTERN, text)
    if found is None:
        return 0.0
    return float(found.group(1))


def parse_iteration_records(screen_text: str, motion: str) -> list[IterationRecord]:
    """글을 반복마다 나눠서 숫자를 읽는다. 아직 다 출력되지 않은 마지막 반복은 뺀다."""
    starts = list(ITERATION_START_PATTERN.finditer(screen_text))
    records = []
    for index, start in enumerate(starts):
        end = len(screen_text)
        if index + 1 < len(starts):
            end = starts[index + 1].start()
        iteration_text = screen_text[start.start() : end]
        if "Iteration time" not in iteration_text:
            continue
        records.append(
            IterationRecord(
                motion=motion,
                iteration=int(start.group(1)) + 1,
                total_iterations=int(start.group(2)),
                environment_steps=int(find_number(iteration_text, "Total steps")),
                steps_per_second=int(find_number(iteration_text, "Steps per second")),
                episode_duration_s=find_number(iteration_text, "Mean episode length") / MOTION_STEPS_PER_SECOND,
                mean_reward=find_number(iteration_text, "Mean reward"),
                body_position_error_cm=100.0 * find_number(iteration_text, "motion/error_body_pos"),
            )
        )
    return records


def format_record(record: IterationRecord) -> str:
    return (
        f"{record.motion}: 반복 {record.iteration:,} / {record.total_iterations:,} | "
        f"넘어지지 않고 따라 한 시간 {record.episode_duration_s:.1f}초(최대 10초) | "
        f"보상 {record.mean_reward:.1f} | 초당 {record.steps_per_second:,}스텝"
    )


def save_table_as_csv(path: Path, records: Sequence[IterationRecord]) -> None:
    rows = [asdict(record) for record in records]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def plot_trainings(path: Path, records_by_motion: Sequence[Sequence[IterationRecord]]) -> None:
    """왼쪽은 넘어지지 않고 따라 한 시간, 오른쪽은 보상이다. 가로축은 학습의 반복이다."""
    from matplotlib import pyplot

    figure, (left, right) = pyplot.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for records in records_by_motion:
        iterations = [record.iteration for record in records]
        left.plot(iterations, [record.episode_duration_s for record in records], label=records[0].motion)
        right.plot(iterations, [record.mean_reward for record in records], label=records[0].motion)
    left.set_title("Time until the robot falls (s), 10 s at most")
    right.set_title("Episode reward")
    for axes in (left, right):
        axes.set_xlabel("training iteration")
        axes.grid(visible=True, alpha=0.3)
        axes.legend()
    figure.savefig(path, dpi=PIXELS_PER_INCH)
    print(f"[그림] 저장: {path}")


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습하면서 화면에 출력한 글에서 숫자를 읽는다.")
    parser.add_argument("--screens", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output-directory", type=Path, default=Path("."))
    parser.add_argument("--last-line-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = read_arguments()
    records_by_motion = []
    for screen_path, motion_name in zip(arguments.screens, arguments.names, strict=True):
        records = parse_iteration_records(screen_path.read_text(encoding="utf-8", errors="replace"), motion_name)
        if records:
            records_by_motion.append(records)
    if arguments.last_line_only:
        for records in records_by_motion:
            print(format_record(records[-1]))
        return
    all_records = []
    for records in records_by_motion:
        all_records.extend(records)
    save_table_as_csv(arguments.output_directory / TABLE_NAME, all_records)
    plot_trainings(arguments.output_directory / FIGURE_NAME, records_by_motion)


if __name__ == "__main__":
    main()
