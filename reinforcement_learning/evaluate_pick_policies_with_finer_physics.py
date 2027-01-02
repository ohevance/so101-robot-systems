"""블록 집어 넣기 정책들이 시뮬레이션의 계산 간격에 의존하지 않는지 확인한다.

확인하는 이유: 손으로 정육면체를 회전시키는 과제에서, 물리를 10ms마다 계산할 때 25초에 4.3바퀴를 회전시키던 정책이
5ms마다 계산하면 전혀 회전시키지 못했다. 손가락의 힘이 아니라 시뮬레이션의 떨림이 회전시킨 것이었다. 먼저 학습한
정책들도 같은 방법으로 확인한다.

방법: 학습할 때의 간격(1/300초), 2배 촘촘하게, 4배 촘촘하게 계산한다. 정책마다 같은 에피소드 300번을 세 번 실행한다.
팔은 학습할 때와 같은 로봇 모델의 팔이다.

합격 기준: 성공률이 학습할 때의 간격에서보다 5%포인트 넘게 낮아지지 않으면, 계산 간격에 의존하지 않는 것이다. 300번을
평가한 성공률이 90%쯤일 때 우연만으로도 3~4%포인트는 달라진다.

실행: python evaluate_pick_policies_with_finer_physics.py --policies <정책 폴더> [<정책 폴더> ...] --table <표를
저장할 파일>
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from so101_pick_policy import (
    EPISODES_PER_POSITION,
    NAME_OF_THE_POLICY_FILE,
    PolicyInTheTableEnvironment,
    compute_success_rate,
    compute_success_rates_by_position,
    load_the_policy,
    trials_of_the_evaluation,
)
from so101_table_environment import SECONDS_OF_ONE_PHYSICS_STEP

TIMES_FINER = (1, 2, 4)
MAX_SUCCESS_RATE_DROP = 0.05
PERCENT = 100.0
MILLISECONDS = 1000.0


@dataclass(frozen=True)
class TableRow:
    policy: str
    physics_step_ms: float
    episodes: int
    success_rate: float
    min_position_success_rate: float


def evaluate_policy(directory: Path, times_finer: int) -> TableRow:
    policy, _ = load_the_policy(directory / NAME_OF_THE_POLICY_FILE)
    runner = PolicyInTheTableEnvironment(policy, times_finer=times_finer)
    results = [runner.run(episode) for episode in trials_of_the_evaluation(EPISODES_PER_POSITION)]
    return TableRow(
        policy=directory.name,
        physics_step_ms=round(SECONDS_OF_ONE_PHYSICS_STEP / times_finer * MILLISECONDS, 3),
        episodes=len(results),
        success_rate=round(compute_success_rate(results), 4),
        min_position_success_rate=round(min(compute_success_rates_by_position(results).values()), 4),
    )


def depends_on_physics_step(rows: list[TableRow]) -> bool:
    """첫 줄이 학습할 때의 간격에서 측정한 것이다."""
    as_trained = rows[0].success_rate
    return any(as_trained - row.success_rate > MAX_SUCCESS_RATE_DROP for row in rows[1:])


def print_rows(rows: list[TableRow]) -> None:
    text = []
    for row in rows:
        text.append(
            f"{row.physics_step_ms:.2f}ms {row.success_rate * PERCENT:.1f}%"
            f"(가장 낮은 위치 {row.min_position_success_rate * PERCENT:.0f}%)"
        )
    verdict_text = "의존하지 않음"
    if depends_on_physics_step(rows):
        verdict_text = "계산 간격에 의존함"
    print(f"  {rows[0].policy}: {', '.join(text)} → {verdict_text}", flush=True)


def save_table(rows: list[TableRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"[표] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="블록 집어 넣기 정책들을 물리의 계산 간격을 줄여 가며 다시 측정한다.")
    parser.add_argument("--policies", type=Path, nargs="+", required=True, help="정책 폴더들")
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    table = []
    for directory in arguments.policies:
        rows = [evaluate_policy(directory, times_finer) for times_finer in TIMES_FINER]
        print_rows(rows)
        table += rows
    save_table(table, arguments.table)


if __name__ == "__main__":
    main()
