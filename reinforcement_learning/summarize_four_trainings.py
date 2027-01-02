"""PPO와 SAC를 할인율 2가지(0.99, 0.9)로 999,424스텝까지 학습한 네 묶음을 표 하나로 비교한다.

묶음마다 시드 폴더(seed_1 … seed_5)가 있고, 그 안의 파일 2개를 읽는다.
- evaluation_of_the_reach_policy.csv: 학습을 마친 정책을 목표 300개로 평가한 표
- training_log.csv: 학습 기록 표(평가는 10줄마다 한 번, 목표 30개)

출력하는 것: 시드마다의 평균 오차, 기준을 통과한 목표, 마지막 1초에도 움직이던 목표, 기준을 처음 통과한 스텝,
그 뒤에 기준을 다시 넘은 평가의 수. 마지막에는 estimate_chance_separation.py에 그대로 넣을 수 있게
묶음마다 값 5개를 한 줄로 출력한다.

실행: python summarize_four_trainings.py --group <이름>=<폴더> [--group <이름>=<폴더> …]
"""

import argparse
import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

SUCCESS_THRESHOLD_CM = 1.5
STEPS_COLUMN = "environment_steps"
EVALUATION_ERROR_COLUMN = "evaluation_mean_error_cm"
FINAL_ERROR_COLUMN = "final_error_cm"
SUCCESS_COLUMN = "is_success"
STAYED_COLUMN = "has_stayed_inside"
SPEED_COLUMN = "last_second_max_joint_speed_radps"
MOVING_SPEED_THRESHOLD_RADPS = 1.0  # compare_ppo_and_sac.py와 같은 값


@dataclass(frozen=True)
class SeedSummary:
    seed_name: str
    mean_error_cm: float
    success_count: int
    stayed_count: int
    moving_target_count: int
    target_count: int
    first_passing_step: int
    later_evaluation_count: int
    later_failure_count: int
    completed_steps: int


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize_evaluation(directory: Path) -> tuple[float, int, int, int, int]:
    rows = read_rows(directory / "evaluation_of_the_reach_policy.csv")
    final_errors_cm = []
    success_count = 0
    stayed_count = 0
    moving_target_count = 0
    for row in rows:
        final_errors_cm.append(float(row[FINAL_ERROR_COLUMN]))
        success_count += int(row[SUCCESS_COLUMN])
        stayed_count += int(row[STAYED_COLUMN])
        if float(row[SPEED_COLUMN]) > MOVING_SPEED_THRESHOLD_RADPS:
            moving_target_count += 1
    return statistics.fmean(final_errors_cm), success_count, stayed_count, moving_target_count, len(rows)


def summarize_training(directory: Path) -> tuple[int, int, int, int]:
    first_passing_step = 0
    later_evaluation_count = 0
    later_failure_count = 0
    completed_steps = 0
    for row in read_rows(directory / "training_log.csv"):
        completed_steps = int(row[STEPS_COLUMN])
        evaluation_text = row[EVALUATION_ERROR_COLUMN]
        if evaluation_text == "":
            continue
        error_cm = float(evaluation_text)
        if first_passing_step == 0:
            if error_cm <= SUCCESS_THRESHOLD_CM:
                first_passing_step = completed_steps
            continue
        later_evaluation_count += 1
        if error_cm > SUCCESS_THRESHOLD_CM:
            later_failure_count += 1
    return first_passing_step, later_evaluation_count, later_failure_count, completed_steps


def summarize_group(directory: Path) -> list[SeedSummary]:
    seed_summaries = []
    for seed_directory in sorted(directory.glob("seed_*")):
        mean_error, success_count, stayed_count, moving_target_count, target_count = summarize_evaluation(
            seed_directory
        )
        first_passing_step, later_evaluation_count, later_failure_count, completed_steps = summarize_training(
            seed_directory
        )
        seed_summaries.append(
            SeedSummary(
                seed_name=seed_directory.name,
                mean_error_cm=mean_error,
                success_count=success_count,
                stayed_count=stayed_count,
                moving_target_count=moving_target_count,
                target_count=target_count,
                first_passing_step=first_passing_step,
                later_evaluation_count=later_evaluation_count,
                later_failure_count=later_failure_count,
                completed_steps=completed_steps,
            )
        )
    return seed_summaries


def print_group(name: str, seed_summaries: list[SeedSummary]) -> None:
    print(f"[{name}] 시드 {len(seed_summaries)}개, 시드마다 {seed_summaries[0].completed_steps:,}스텝")
    print("  시드   | 평균 오차(cm) | 기준 통과 | 1초 동안 유지 | 계속 움직임 | 처음 통과한 스텝 | 그 뒤에 넘은 평가")
    for seed_summary in seed_summaries:
        print(
            f"  {seed_summary.seed_name} | {seed_summary.mean_error_cm:13.4f} | {seed_summary.success_count:5d}개 | "
            f"{seed_summary.stayed_count:9d}개 | {seed_summary.moving_target_count:11d}개 | "
            f"{seed_summary.first_passing_step:21,d} | "
            f"{seed_summary.later_evaluation_count}번 가운데 {seed_summary.later_failure_count}번"
        )
    errors_cm = [seed_summary.mean_error_cm for seed_summary in seed_summaries]
    first_passing_steps = [seed_summary.first_passing_step for seed_summary in seed_summaries]
    passed = sum(error_cm <= SUCCESS_THRESHOLD_CM for error_cm in errors_cm)
    print(
        f"  평균 오차의 중앙값(범위): {statistics.median(errors_cm):.2f}({min(errors_cm):.2f}~{max(errors_cm):.2f}) cm"
        f" | 판정(평균 {SUCCESS_THRESHOLD_CM} cm 이하)을 통과한 시드: {len(seed_summaries)}개 가운데 {passed}개"
    )
    median_first_passing_step = statistics.median(first_passing_steps)
    print(
        f"  기준을 처음 통과한 스텝의 중앙값(범위): {median_first_passing_step:,.0f}"
        f"({min(first_passing_steps):,}~{max(first_passing_steps):,})"
    )
    total_evaluations = sum(seed_summary.later_evaluation_count for seed_summary in seed_summaries)
    total_failure_count = sum(seed_summary.later_failure_count for seed_summary in seed_summaries)
    print(f"  기준을 통과한 뒤의 평가: {total_evaluations}번 가운데 {total_failure_count}번이 기준을 다시 넘음")


def print_values_in_one_line(name: str, seed_summaries: list[SeedSummary]) -> None:
    errors_cm = " ".join(f"{seed_summary.mean_error_cm:.4f}" for seed_summary in seed_summaries)
    first_passing_steps = " ".join(str(seed_summary.first_passing_step) for seed_summary in seed_summaries)
    moving_target_counts = " ".join(str(seed_summary.moving_target_count) for seed_summary in seed_summaries)
    success_counts = " ".join(str(seed_summary.success_count) for seed_summary in seed_summaries)
    print(f"[{name}]")
    print(f"  평균 오차: {errors_cm}")
    print(f"  기준을 처음 통과한 스텝: {first_passing_steps}")
    print(f"  계속 움직인 목표: {moving_target_counts}")
    print(f"  기준을 통과한 목표: {success_counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="학습 여러 묶음을 표 하나로 비교한다.")
    parser.add_argument("--group", action="append", required=True, help="<이름>=<시드 폴더들이 있는 폴더>")
    arguments = parser.parse_args()

    group_summaries = []
    for text in arguments.group:
        name, directory_text = text.split("=", maxsplit=1)
        group_summaries.append((name, summarize_group(Path(directory_text))))
    for name, seed_summaries in group_summaries:
        print_group(name, seed_summaries)
    print("시드마다의 값을 한 줄로(시드 1부터)")
    for name, seed_summaries in group_summaries:
        print_values_in_one_line(name, seed_summaries)


if __name__ == "__main__":
    main()
