"""PPO와 SAC를 할인율 둘(0.99, 0.9)로 999,424스텝까지 학습한 네 묶음을 한 표에 놓는다.

묶음마다 시드 폴더(seed_1 … seed_5)가 있고, 그 안의 두 파일을 읽는다.
- evaluation_of_the_reach_policy.csv: 학습을 마친 정책을 목표 300개로 평가한 표
- training_log.csv: 학습하는 동안의 표(평가는 열 줄마다 한 번, 목표 30개)

찍는 것: 시드마다의 평균 오차, 기준 안에 든 목표, 마지막 1초에도 움직이던 목표, 기준에 처음 이른 스텝,
그 뒤에 기준을 다시 넘은 평가의 수. 끝에는 how_often_chance_would_separate_them.py에 그대로 넣을 수 있게
묶음마다 값 다섯 개를 한 줄로 찍는다.

실행: python table_of_the_four_trainings.py --group <이름>=<폴더> [--group <이름>=<폴더> …]
"""

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

CRITERION_CM = 1.5
COLUMN_OF_THE_STEPS = "steps_done"
COLUMN_OF_THE_EVALUATION = "mean_distance_of_the_evaluation_cm"
COLUMN_OF_THE_DISTANCE = "distance_at_the_end_cm"
COLUMN_OF_THE_SUCCESS = "is_success"
COLUMN_OF_THE_STAY = "stayed_inside_for_the_last_second"
COLUMN_OF_THE_SPEED = "largest_speed_of_a_joint_in_the_last_second_rad_per_s"
SPEED_THAT_COUNTS_AS_MOVING_RAD_PER_S = 1.0  # compare_the_reach_learning_of_ppo_and_sac.py와 같은 값


@dataclass(frozen=True)
class FactsOfASeed:
    name_of_the_seed: str
    mean_error_cm: float
    targets_inside: int
    targets_that_stayed_inside: int
    targets_still_moving: int
    number_of_targets: int
    step_of_the_first_arrival: int
    evaluations_after_the_arrival: int
    evaluations_over_the_criterion_after_the_arrival: int
    steps_done: int


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def facts_of_the_evaluation(folder: Path) -> tuple[float, int, int, int, int]:
    rows = rows_of(folder / "evaluation_of_the_reach_policy.csv")
    distances = []
    targets_inside = 0
    targets_that_stayed_inside = 0
    targets_still_moving = 0
    for row in rows:
        distances.append(float(row[COLUMN_OF_THE_DISTANCE]))
        targets_inside += int(row[COLUMN_OF_THE_SUCCESS])
        targets_that_stayed_inside += int(row[COLUMN_OF_THE_STAY])
        if float(row[COLUMN_OF_THE_SPEED]) > SPEED_THAT_COUNTS_AS_MOVING_RAD_PER_S:
            targets_still_moving += 1
    return statistics.fmean(distances), targets_inside, targets_that_stayed_inside, targets_still_moving, len(rows)


def facts_of_the_training(folder: Path) -> tuple[int, int, int, int]:
    step_of_the_first_arrival = 0
    evaluations_after_the_arrival = 0
    evaluations_over_the_criterion = 0
    steps_done = 0
    for row in rows_of(folder / "training_log.csv"):
        steps_done = int(row[COLUMN_OF_THE_STEPS])
        text_of_the_evaluation = row[COLUMN_OF_THE_EVALUATION]
        if text_of_the_evaluation == "":
            continue
        error = float(text_of_the_evaluation)
        if step_of_the_first_arrival == 0:
            if error <= CRITERION_CM:
                step_of_the_first_arrival = steps_done
            continue
        evaluations_after_the_arrival += 1
        if error > CRITERION_CM:
            evaluations_over_the_criterion += 1
    return step_of_the_first_arrival, evaluations_after_the_arrival, evaluations_over_the_criterion, steps_done


def facts_of_a_group(folder: Path) -> list[FactsOfASeed]:
    facts = []
    for folder_of_the_seed in sorted(folder.glob("seed_*")):
        mean_error, inside, stayed, moving, number_of_targets = facts_of_the_evaluation(folder_of_the_seed)
        first_arrival, evaluations, evaluations_over, steps_done = facts_of_the_training(folder_of_the_seed)
        facts.append(
            FactsOfASeed(
                name_of_the_seed=folder_of_the_seed.name,
                mean_error_cm=mean_error,
                targets_inside=inside,
                targets_that_stayed_inside=stayed,
                targets_still_moving=moving,
                number_of_targets=number_of_targets,
                step_of_the_first_arrival=first_arrival,
                evaluations_after_the_arrival=evaluations,
                evaluations_over_the_criterion_after_the_arrival=evaluations_over,
                steps_done=steps_done,
            )
        )
    return facts


def print_the_group(name: str, facts: list[FactsOfASeed]) -> None:
    print(f"[{name}] 시드 {len(facts)}개, 시드마다 {facts[0].steps_done:,}스텝")
    print(
        "  시드   | 평균 오차(cm) | 기준 안 | 1초 내내 안 | 끝까지 움직임 | 기준에 처음 이른 스텝 | 그 뒤에 넘은 평가"
    )
    for fact in facts:
        print(
            f"  {fact.name_of_the_seed} | {fact.mean_error_cm:13.4f} | {fact.targets_inside:5d}개 | "
            f"{fact.targets_that_stayed_inside:9d}개 | {fact.targets_still_moving:11d}개 | "
            f"{fact.step_of_the_first_arrival:21,d} | "
            f"{fact.evaluations_after_the_arrival}번 가운데 {fact.evaluations_over_the_criterion_after_the_arrival}번"
        )
    errors = [fact.mean_error_cm for fact in facts]
    arrivals = [fact.step_of_the_first_arrival for fact in facts]
    passed = sum(error <= CRITERION_CM for error in errors)
    print(
        f"  평균 오차의 가운데값(범위): {statistics.median(errors):.2f}({min(errors):.2f}~{max(errors):.2f}) cm"
        f" | 판정(평균 {CRITERION_CM} cm 이하)을 통과한 시드: {len(facts)}개 가운데 {passed}개"
    )
    middle_of_the_arrivals = statistics.median(arrivals)
    print(
        f"  기준에 처음 이른 스텝의 가운데값(범위): {middle_of_the_arrivals:,.0f}({min(arrivals):,}~{max(arrivals):,})"
    )
    total_evaluations = sum(fact.evaluations_after_the_arrival for fact in facts)
    total_over = sum(fact.evaluations_over_the_criterion_after_the_arrival for fact in facts)
    print(f"  기준에 이른 뒤의 평가: {total_evaluations}번 가운데 {total_over}번이 기준을 다시 넘음")


def print_the_values_in_one_line(name: str, facts: list[FactsOfASeed]) -> None:
    errors = " ".join(f"{fact.mean_error_cm:.4f}" for fact in facts)
    arrivals = " ".join(str(fact.step_of_the_first_arrival) for fact in facts)
    moving = " ".join(str(fact.targets_still_moving) for fact in facts)
    inside = " ".join(str(fact.targets_inside) for fact in facts)
    print(f"[{name}]")
    print(f"  평균 오차: {errors}")
    print(f"  기준에 처음 이른 스텝: {arrivals}")
    print(f"  끝까지 움직인 목표: {moving}")
    print(f"  기준 안에 든 목표: {inside}")


def main() -> None:
    parser = argparse.ArgumentParser(description="학습 묶음 여럿을 한 표에 놓는다.")
    parser.add_argument("--group", action="append", required=True, help="<이름>=<시드 폴더들이 있는 폴더>")
    arguments = parser.parse_args()

    facts_of_the_groups = []
    for text in arguments.group:
        name, text_of_the_folder = text.split("=", maxsplit=1)
        facts_of_the_groups.append((name, facts_of_a_group(Path(text_of_the_folder))))
    for name, facts in facts_of_the_groups:
        print_the_group(name, facts)
    print("시드마다의 값을 한 줄로(시드 1부터)")
    for name, facts in facts_of_the_groups:
        print_the_values_in_one_line(name, facts)


if __name__ == "__main__":
    main()
