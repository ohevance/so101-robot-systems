"""블록 집어 넣기 정책들이 시뮬레이션의 계산 간격에 기대고 있지 않은지 본다.

왜: 손으로 정육면체를 돌리는 과제에서, 물리를 10ms마다 셈할 때 25초에 4.3바퀴를 돌리던 움직임이 5ms마다 셈하면 전혀
돌리지 못했다. 손가락의 힘이 아니라 시뮬레이션의 떨림이 돌린 것이었다. 먼저 배운 정책들도 같은 방법으로 다시 확인한다.

어떻게: 학습한 간격(1/300초), 두 배 촘촘하게, 네 배 촘촘하게. 정책마다 같은 시도 300번을 세 번 돌린다. 팔은 학습할 때와
같은 로봇 파일의 팔이다.

기준: 성공률이 학습한 간격에서보다 5%포인트 넘게 떨어지지 않으면, 계산 간격에 기댄 것이 아니다. 300번에서 성공률이
90%쯤일 때 우연만으로도 3~4%포인트는 달라진다.

실행: python try_the_pick_policies_with_finer_physics.py --policies <정책 폴더> [<정책 폴더> ...] --table <표의 파일>
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from so101_pick_policy import (
    NAME_OF_THE_POLICY_FILE,
    TRIALS_ON_EACH_PLACE,
    PolicyInTheTableEnvironment,
    load_the_policy,
    share_of_successes,
    shares_of_successes_by_place,
    trials_of_the_evaluation,
)
from so101_table_environment import SECONDS_OF_ONE_PHYSICS_STEP

TIMES_FINER = (1, 2, 4)
LARGEST_LOSS_OF_THE_SHARE = 0.05
PERCENT = 100.0
MILLISECONDS = 1000.0


@dataclass(frozen=True)
class RowOfTheTable:
    policy: str
    milliseconds_of_a_physics_step: float
    trials: int
    share_of_successes: float
    lowest_share_of_a_place: float


def try_a_policy(folder: Path, times_finer: int) -> RowOfTheTable:
    policy, _ = load_the_policy(folder / NAME_OF_THE_POLICY_FILE)
    runner = PolicyInTheTableEnvironment(policy, times_finer=times_finer)
    results = [runner.run(trial) for trial in trials_of_the_evaluation(TRIALS_ON_EACH_PLACE)]
    return RowOfTheTable(
        policy=folder.name,
        milliseconds_of_a_physics_step=round(SECONDS_OF_ONE_PHYSICS_STEP / times_finer * MILLISECONDS, 3),
        trials=len(results),
        share_of_successes=round(share_of_successes(results), 4),
        lowest_share_of_a_place=round(min(shares_of_successes_by_place(results).values()), 4),
    )


def leans_on_the_step_of_the_physics(rows: list[RowOfTheTable]) -> bool:
    """첫 줄이 학습한 간격에서 잰 것이다."""
    as_trained = rows[0].share_of_successes
    return any(as_trained - row.share_of_successes > LARGEST_LOSS_OF_THE_SHARE for row in rows[1:])


def say_the_rows(rows: list[RowOfTheTable]) -> None:
    words = []
    for row in rows:
        words.append(
            f"{row.milliseconds_of_a_physics_step:.2f}ms {row.share_of_successes * PERCENT:.1f}%"
            f"(가장 낮은 자리 {row.lowest_share_of_a_place * PERCENT:.0f}%)"
        )
    word = "기대지 않음"
    if leans_on_the_step_of_the_physics(rows):
        word = "계산 간격에 기댐"
    print(f"  {rows[0].policy}: {', '.join(words)} → {word}", flush=True)


def save_the_table(rows: list[RowOfTheTable], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책들을 물리의 계산 간격을 줄여 가며 다시 잰다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책 폴더들")
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    table = []
    for folder in arguments.policies:
        rows = [try_a_policy(folder, times_finer) for times_finer in TIMES_FINER]
        say_the_rows(rows)
        table += rows
    save_the_table(table, arguments.table)


if __name__ == "__main__":
    main()
