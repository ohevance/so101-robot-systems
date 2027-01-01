"""블록을 차례로 놓을 자리를 표(CSV)로 쓴다. 평가(so101_pick_policy)와 같은 자리들을 자리 1부터 차례로 돌아가며 쓴다.

실행: python teleop_eval/places_for_the_blocks.py --blocks 25 --table <새 표.csv>
"""

import argparse
import csv
import math
from collections.abc import Sequence
from pathlib import Path

from so101_pick_policy import TrialToRun, places_of_the_block, trials_of_the_evaluation

NAMES_OF_THE_COLUMNS = ["forward", "left", "turn"]


def places_for(blocks: int) -> list[TrialToRun]:
    number_of_places = len(places_of_the_block())
    rounds = math.ceil(blocks / number_of_places)
    place_after_place = trials_of_the_evaluation(rounds)
    turn_by_turn = []
    for round_number in range(rounds):
        turn_by_turn += place_after_place[round_number::rounds]
    return turn_by_turn[:blocks]


def write_the_places(path: Path, places: Sequence[TrialToRun]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(NAMES_OF_THE_COLUMNS)
        for place in places:
            writer.writerow([place.forward, place.left, place.turn])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    write_the_places(arguments.table, places_for(arguments.blocks))


if __name__ == "__main__":
    main()
