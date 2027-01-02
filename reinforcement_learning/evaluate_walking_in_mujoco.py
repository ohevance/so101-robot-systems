"""보행 정책 세 개를 MuJoCo에서 평가한다. 모델 그대로일 때와 조건을 하나씩 바꿨을 때 얼마나 넘어지는지 센다.

합격 기준은 학습할 때와 같다(locomotion_runs.py). 로봇을 밀지 않고 20초씩 걷게 했을 때 넘어진 비율이 5% 이하이고,
명령한 속도와 실제 속도의 차이가 평균 0.25m/s 이하이면 통과다. 조건을 바꾼 경우도 같은 기준으로 판정한다.

에피소드마다 시드(seed)가 정해져 있다. 그래서 조건이 달라도 걸으라고 준 속도와 출발 상태가 같은 에피소드끼리 비교한다.

실행: python evaluate_walking_in_mujoco.py --output <폴더> [--robots h1 g1 go2] [--episodes 200] [--workers 4]
      [--conditions firm_floor delay_2] [--policy <추가 학습한 policy.pt>]
만드는 파일: walks.csv(에피소드마다 한 줄), walk_in_mujoco.csv(로봇과 조건마다 한 줄)
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
import torch
from locomotion_runs import MAX_FALL_RATE_PERCENT, MAX_VELOCITY_ERROR_MPS
from mujoco_walking_simulation import EpisodeResult, SimulationSettings, WalkingSimulation, load_policy, run_episode
from walking_robots import UNITREE_GO2, WALKING_ROBOTS

PERCENT = 100.0
EPISODES_PER_JOB = 25
FIRST_SEED = 20261231
DEFAULT_MODEL_CONDITION = "as_it_is"
# Menagerie의 Go2 모델에는 관절의 움직임을 늦추는 힘(감쇠)이 2N·m·s/rad로 적혀 있다. 로봇을 만든 회사의 MuJoCo 모델은
# 0.1이고, 학습할 때의 모델은 0이다. Go2의 나머지 조건은 모두 로봇을 만든 회사의 값(0.1)으로 평가한다.
GO2_MANUFACTURER_JOINT_DAMPING = 0.1
MANUFACTURER_DAMPING_CONDITION = "damping_of_the_maker"
STIFF_CONTACT_CONDITION = "firm_floor"
PUSH_VELOCITIES_MPS = (0.5, 1.0, 1.5, 2.0)
FLOOR_FRICTIONS = (0.2, 0.4, 0.6, 0.8)
TRUNK_MASS_SCALES = (0.7, 1.3, 1.6)
EVALUATED_ACTION_DELAY_STEPS = (1, 2, 3)
TERRAIN_HEIGHTS_CM = (2, 4, 6, 8, 10)
CENTIMETERS_PER_METER = 100.0
GO2_JOINT_DAMPING_VALUES = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class EvaluationJob:
    """프로세스 하나가 한 번에 맡는 평가 작업: 로봇 하나, 조건 하나, 시드 여러 개."""

    robot_name: str
    condition_name: str
    settings: SimulationSettings
    seeds: tuple[int, ...]
    policy_path: Path | None = None  # 없으면 Isaac Lab에서 학습한 정책을 쓴다


@dataclass(frozen=True)
class EpisodeRecord:
    robot_name: str
    condition_name: str
    seed: int
    result: EpisodeResult


def make_evaluation_conditions(robot_name: str) -> dict[str, SimulationSettings]:
    """그 로봇을 평가할 조건들.

    첫 조건은 모델에 적힌 그대로다. 나머지는 바닥을 단단하게 설정한 상태에서 값을 하나씩 바꾼 것이다.
    """
    conditions = {DEFAULT_MODEL_CONDITION: SimulationSettings()}
    stiff_contact_settings = SimulationSettings(uses_stiff_contact=True)
    if robot_name == UNITREE_GO2.name:
        manufacturer_damping_settings = SimulationSettings(joint_damping=GO2_MANUFACTURER_JOINT_DAMPING)
        conditions[MANUFACTURER_DAMPING_CONDITION] = manufacturer_damping_settings
        stiff_contact_settings = replace(stiff_contact_settings, joint_damping=GO2_MANUFACTURER_JOINT_DAMPING)
        for joint_damping in GO2_JOINT_DAMPING_VALUES:
            conditions[f"damping_{joint_damping}"] = replace(stiff_contact_settings, joint_damping=joint_damping)
    conditions[STIFF_CONTACT_CONDITION] = stiff_contact_settings
    for push_velocity_mps in PUSH_VELOCITIES_MPS:
        conditions[f"push_{push_velocity_mps}"] = replace(stiff_contact_settings, push_velocity_mps=push_velocity_mps)
    for floor_friction in FLOOR_FRICTIONS:
        conditions[f"friction_{floor_friction}"] = replace(stiff_contact_settings, floor_friction=floor_friction)
    for mass_scale in TRUNK_MASS_SCALES:
        conditions[f"trunk_{mass_scale}"] = replace(stiff_contact_settings, trunk_mass_scale=mass_scale)
    for delay_steps in EVALUATED_ACTION_DELAY_STEPS:
        conditions[f"delay_{delay_steps}"] = replace(stiff_contact_settings, action_delay_steps=delay_steps)
    conditions["noise"] = replace(stiff_contact_settings, adds_sensor_noise=True)
    for height_cm in TERRAIN_HEIGHTS_CM:
        height_m = height_cm / CENTIMETERS_PER_METER
        conditions[f"bumps_{height_cm}cm"] = replace(stiff_contact_settings, terrain_height_m=height_m)
    return conditions


def run_job(job: EvaluationJob) -> list[EpisodeRecord]:
    torch.set_num_threads(1)
    robot = WALKING_ROBOTS[job.robot_name]
    simulation, policy = WalkingSimulation(robot, job.settings), load_policy(robot, job.policy_path)
    records = []
    for seed in job.seeds:
        records.append(EpisodeRecord(job.robot_name, job.condition_name, seed, run_episode(simulation, policy, seed)))
    return records


def make_jobs(
    robot_name: str, condition_name: str, episode_count: int, policy_path: Path | None = None
) -> list[EvaluationJob]:
    seeds = tuple(range(FIRST_SEED, FIRST_SEED + episode_count))
    settings = make_evaluation_conditions(robot_name)[condition_name]
    jobs = []
    for start in range(0, episode_count, EPISODES_PER_JOB):
        job_seeds = seeds[start : start + EPISODES_PER_JOB]
        jobs.append(EvaluationJob(robot_name, condition_name, settings, job_seeds, policy_path))
    return jobs


def write_episode_table(records: list[EpisodeRecord], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["robot", "condition", "seed", "has_fallen", "duration_s", "velocity_error_mps", "yaw_rate_error_radps"]
        )
        for record in records:
            result = record.result
            values = [result.duration_s, round(result.velocity_error_mps, 4), round(result.yaw_rate_error_radps, 4)]
            writer.writerow([record.robot_name, record.condition_name, record.seed, result.has_fallen, *values])


def summarize(robot_name: str, condition_name: str, records: list[EpisodeRecord]) -> dict[str, object]:
    results = [record.result for record in records]
    falls = sum(result.has_fallen for result in results)
    return {
        "robot": robot_name,
        "condition": condition_name,
        "episodes": len(results),
        "falls": falls,
        "fall_rate_percent": round(PERCENT * falls / len(results), 2),
        "velocity_error_mps": round(float(numpy.mean([result.velocity_error_mps for result in results])), 3),
        "yaw_rate_error_radps": round(float(numpy.mean([result.yaw_rate_error_radps for result in results])), 3),
    }


def write_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def format_verdict(row: dict[str, object]) -> str:
    fall_rate_passes = float(row["fall_rate_percent"]) <= MAX_FALL_RATE_PERCENT
    if fall_rate_passes and float(row["velocity_error_mps"]) <= MAX_VELOCITY_ERROR_MPS:
        return "통과"
    return "기준에 못 미침"


def main() -> None:
    parser = argparse.ArgumentParser(description="Isaac Lab에서 학습한 보행 정책을 MuJoCo에서 평가한다.")
    parser.add_argument("--robots", nargs="+", default=list(WALKING_ROBOTS), choices=list(WALKING_ROBOTS))
    parser.add_argument("--conditions", nargs="+", default=None, help="평가할 조건. 적지 않으면 모든 조건을 평가한다")
    parser.add_argument("--policy", type=Path, default=None, help="추가 학습한 정책 파일. 로봇을 하나만 적었을 때 쓴다")
    parser.add_argument("--episodes", type=int, default=200, help="조건마다 실행할 에피소드 수")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.policy is not None and len(arguments.robots) != 1:
        parser.error("--policy는 로봇 하나의 정책입니다. --robots에 그 로봇 하나만 적으세요.")
    arguments.output.mkdir(parents=True, exist_ok=True)
    all_records: list[EpisodeRecord] = []
    rows = []
    with ProcessPoolExecutor(arguments.workers) as pool:
        for robot_name in arguments.robots:
            for condition_name in make_evaluation_conditions(robot_name):
                if arguments.conditions is not None and condition_name not in arguments.conditions:
                    continue
                records = []
                jobs = make_jobs(robot_name, condition_name, arguments.episodes, arguments.policy)
                for job_records in pool.map(run_job, jobs):
                    records.extend(job_records)
                row = summarize(robot_name, condition_name, records)
                print(
                    f"{robot_name:4s} {condition_name:22s} 넘어짐 {row['falls']}/{row['episodes']}"
                    f"({row['fall_rate_percent']}%) | "
                    f"명령한 속도와의 차이 {row['velocity_error_mps']}m/s | {format_verdict(row)}",
                    flush=True,
                )
                all_records.extend(records)
                rows.append(row)
                # 조건 하나가 끝날 때마다 파일에 저장한다. 도중에 멈춰도 거기까지의 결과는 남는다.
                write_episode_table(all_records, arguments.output / "walks.csv")
                write_summary_table(rows, arguments.output / "walk_in_mujoco.csv")


if __name__ == "__main__":
    main()
