"""rsl_rl이 학습하며 찍은 글에서 숫자를 꺼내 표와 그림으로 만든다. 학습이 도는 동안에 지금까지의 한 줄만 볼 수도 있다.

실행: python records_of_the_tracking_training.py --screens <학습의 글.txt> [...] --names <동작> [...]
      --output-folder <폴더>
      python records_of_the_tracking_training.py --screens <학습의 글.txt> --names <동작> --only-the-last-line
"""

import argparse
import csv
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

STEPS_IN_A_SECOND_OF_THE_MOTION = 50
NUMBER_AFTER_A_NAME = r":\s+(-?[0-9.]+)"
NAME_OF_THE_TABLE = "tracking_training.csv"
NAME_OF_THE_PICTURE = "tracking_training.png"
START_OF_AN_ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
PIXELS_PER_INCH = 150


@dataclass(frozen=True)
class RecordOfAnIteration:
    """반복 한 번. 없는 값(처음 몇 번은 끝난 에피소드가 없음)은 0이다."""

    motion: str
    iteration: int
    iterations_to_do: int
    steps: int
    steps_in_a_second: int
    seconds_of_an_episode: float
    reward: float
    error_of_the_places_in_centimeters: float


def number_in(text: str, name: str) -> float:
    found = re.search(re.escape(name) + NUMBER_AFTER_A_NAME, text)
    if found is None:
        return 0.0
    return float(found.group(1))


def records_in(screen: str, motion: str) -> list[RecordOfAnIteration]:
    """글을 반복마다 잘라 숫자를 꺼낸다. 아직 다 찍히지 않은 마지막 반복은 뺀다."""
    starts = list(START_OF_AN_ITERATION.finditer(screen))
    records = []
    for number, start in enumerate(starts):
        end = len(screen)
        if number + 1 < len(starts):
            end = starts[number + 1].start()
        text = screen[start.start() : end]
        if "Iteration time" not in text:
            continue
        records.append(
            RecordOfAnIteration(
                motion=motion,
                iteration=int(start.group(1)) + 1,
                iterations_to_do=int(start.group(2)),
                steps=int(number_in(text, "Total steps")),
                steps_in_a_second=int(number_in(text, "Steps per second")),
                seconds_of_an_episode=number_in(text, "Mean episode length") / STEPS_IN_A_SECOND_OF_THE_MOTION,
                reward=number_in(text, "Mean reward"),
                error_of_the_places_in_centimeters=100.0 * number_in(text, "motion/error_body_pos"),
            )
        )
    return records


def line_of(record: RecordOfAnIteration) -> str:
    return (
        f"{record.motion}: 반복 {record.iteration:,} / {record.iterations_to_do:,} | "
        f"넘어지지 않은 시간 {record.seconds_of_an_episode:.1f}초(가장 길어도 10초) | "
        f"보상 {record.reward:.1f} | 초당 {record.steps_in_a_second:,}스텝"
    )


def save_the_table(path: Path, records: Sequence[RecordOfAnIteration]) -> None:
    rows = [asdict(record) for record in records]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {path}")


def draw_the_trainings(path: Path, records_of_the_motions: Sequence[Sequence[RecordOfAnIteration]]) -> None:
    """왼쪽은 넘어지지 않은 시간, 오른쪽은 보상. 가로는 반복이다."""
    from matplotlib import pyplot

    figure, (left, right) = pyplot.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for records in records_of_the_motions:
        iterations = [record.iteration for record in records]
        left.plot(iterations, [record.seconds_of_an_episode for record in records], label=records[0].motion)
        right.plot(iterations, [record.reward for record in records], label=records[0].motion)
    left.set_title("Seconds before a fall (10 at most)")
    right.set_title("Reward of an episode")
    for axes in (left, right):
        axes.set_xlabel("iterations of the training")
        axes.grid(visible=True, alpha=0.3)
        axes.legend()
    figure.savefig(path, dpi=PIXELS_PER_INCH)
    print(f"[그림] 저장: {path}")


def read_the_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습하며 찍은 글에서 숫자를 꺼냅니다.")
    parser.add_argument("--screens", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output-folder", type=Path, default=Path("."))
    parser.add_argument("--only-the-last-line", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = read_the_arguments()
    records_of_the_motions = []
    for screen, name in zip(arguments.screens, arguments.names, strict=True):
        records = records_in(screen.read_text(encoding="utf-8", errors="replace"), name)
        if records:
            records_of_the_motions.append(records)
    if arguments.only_the_last_line:
        for records in records_of_the_motions:
            print(line_of(records[-1]))
        return
    all_records = []
    for records in records_of_the_motions:
        all_records.extend(records)
    save_the_table(arguments.output_folder / NAME_OF_THE_TABLE, all_records)
    draw_the_trainings(arguments.output_folder / NAME_OF_THE_PICTURE, records_of_the_motions)


if __name__ == "__main__":
    main()
