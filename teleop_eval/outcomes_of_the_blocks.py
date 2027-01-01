"""행동 트리로 블록을 여러 개 넣은 결과의 요약과 판정. ROS를 모른다.

트리의 노드(so101_task)가 블록마다 한 줄씩 남긴 표를 읽는다. 함께 고장을 냈으면 고장의 표도 읽어, 고장이 난 블록과 아닌
블록을 나누어 센다.

실행: python teleop_eval/outcomes_of_the_blocks.py <폴더>     폴더에 blocks.csv가 있고, broken.csv는 있을 때만 읽는다
폴더에 summary.txt를 남긴다.
"""

import argparse
import csv
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy

NAME_OF_THE_TABLE_OF_THE_BLOCKS = "blocks.csv"
NAME_OF_THE_TABLE_OF_THE_FAULTS = "broken.csv"
NAME_OF_THE_SUMMARY = "summary.txt"
# 기준. 세 번까지 다시 해도 된다면 블록 100개 가운데 95개는 상자에 들어가야 한다. 고장이 나도 같다.
LEAST_SHARE_IN_THE_BOX = 0.95


@dataclass(frozen=True)
class OutcomeOfABlock:
    block: int
    is_in_the_box: bool
    # 정책이 움직인 횟수. 정책이 움직이기 전에 그만두었으면 0이다.
    attempts: int
    seconds: float


def read_the_outcomes(path: Path) -> list[OutcomeOfABlock]:
    outcomes = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            outcomes.append(
                OutcomeOfABlock(
                    block=int(row["block"]),
                    is_in_the_box=row["is_in_the_box"] == "1",
                    attempts=int(row["attempts"]),
                    seconds=float(row["seconds"]),
                )
            )
    return outcomes


def blocks_with_a_fault(path: Path) -> set[int]:
    with path.open(encoding="utf-8", newline="") as file:
        return {int(row["block"]) for row in csv.DictReader(file)}


def text_of_the_outcomes(outcomes: Sequence[OutcomeOfABlock], broken_blocks: Collection[int]) -> str:
    undisturbed = [outcome for outcome in outcomes if outcome.block not in broken_blocks]
    disturbed = [outcome for outcome in outcomes if outcome.block in broken_blocks]
    lines = []
    if len(undisturbed) > 0:
        lines += lines_about("고장이 없던 블록", undisturbed)
    if len(disturbed) > 0:
        lines += lines_about("도중에 고장이 난 블록", disturbed)
    in_the_box = sum(outcome.is_in_the_box for outcome in outcomes)
    verdict = "[못 지킴]"
    if in_the_box >= LEAST_SHARE_IN_THE_BOX * len(outcomes):
        verdict = "[지킴]"
    lines.append(f"상자에 넣음: {in_the_box}/{len(outcomes)} (기준 {LEAST_SHARE_IN_THE_BOX:.0%}) {verdict}")
    return "\n".join(lines) + "\n"


def lines_about(name: str, outcomes: Sequence[OutcomeOfABlock]) -> list[str]:
    in_the_box = [outcome for outcome in outcomes if outcome.is_in_the_box]
    lines = [f"{name}: {len(outcomes)}개 가운데 {len(in_the_box)}개를 넣음"]
    if len(in_the_box) == 0:
        return lines
    for attempts in range(1, max(outcome.attempts for outcome in in_the_box) + 1):
        put_with_so_many = sum(outcome.attempts == attempts for outcome in in_the_box)
        lines.append(f"  정책이 {attempts}번 움직여 넣음: {put_with_so_many}개")
    seconds = [outcome.seconds for outcome in in_the_box]
    lines.append(f"  블록 하나에 걸린 시간: 가운데 {numpy.median(seconds):.1f}초, 가장 긴 것 {max(seconds):.1f}초")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    broken_blocks = set()
    if (folder / NAME_OF_THE_TABLE_OF_THE_FAULTS).is_file():
        broken_blocks = blocks_with_a_fault(folder / NAME_OF_THE_TABLE_OF_THE_FAULTS)
    text = text_of_the_outcomes(read_the_outcomes(folder / NAME_OF_THE_TABLE_OF_THE_BLOCKS), broken_blocks)
    (folder / NAME_OF_THE_SUMMARY).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
