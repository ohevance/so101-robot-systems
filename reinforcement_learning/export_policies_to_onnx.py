"""학습한 정책들을 ONNX 파일로 내보내고, 원래의 PyTorch 정책과 같은 명령을 내는지 확인한다.

순서:
  1. 정책마다 ONNX 파일로 내보낸다.
  2. PyTorch 정책으로 에피소드 300번을 실행하면서 관측과 명령을 저장한다. 같은 에피소드를 ONNX 정책으로도 실행한다.
  3. 저장해 둔 관측을 ONNX 정책에 넣어 명령을 비교하고 시간을 측정한다(check_onnx_policies.py).
     시간은 다른 일이 모두 끝난 뒤에 측정한다.

명령의 차이와 시간의 합격 기준은 check_onnx_policies.py에 있고, 여기서 하나를 더한다. 같은 에피소드 300번에서 성공한
횟수의 차이가, 같은 정책을 두 번 평가해도 우연히 생길 수 있는 차이(차이의 표준오차의 2배) 이하여야 한다. 블록을 쥐는
순간에는 아주 작은 차이로도 결과가 달라지므로, 명령이 100만분의 1만 달라도 에피소드 몇 번은 성공과 실패가 바뀐다.

실행: MUJOCO_GL=egl python export_policies_to_onnx.py --reach <policy.pt> --pick <정책 폴더> [...]
      --student <student 폴더> [...] --teacher <teacher 폴더> --output-directory <폴더> [--workers 4]
"""

import argparse
import csv
import math
import multiprocessing
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import torch
from check_onnx_policies import (
    ACTION_NAME,
    EXPECTED_ACTIONS_NAME,
    ONNX_FILE_NAME,
    CheckResult,
    check_policy,
    format_verdict,
    print_check,
)
from policies_in_onnx import (
    OBSERVATION_NAME,
    STUDENT_INPUT_NAMES,
    OnnxPolicy,
    OnnxStudent,
    export_ppo_policy,
    export_student,
)
from so101_pick_policy import NAME_OF_THE_POLICY_FILE, PolicyInTheTableEnvironment, trials_of_the_evaluation
from so101_pick_policy import load_the_policy as load_pick_policy
from so101_reach_policy import environment_for_the_policy_of, evaluate_without_noise
from so101_reach_policy import load_the_policy as load_reach_policy
from so101_student_policy import STUDENT_FILE_NAME, TableEnvironmentStudent, load_the_student

KIND_REACH = "reach"
KIND_PICK = "pick"
KIND_STUDENT = "student"
DEFAULT_EPISODES_PER_POSITION = 60
# 팔 뻗기는 에피소드 하나에 목표가 3개이고, 집어 넣기는 블록 위치가 5곳이다. 둘 다 합쳐서 300번이 되게 횟수를 정한다.
REACH_EPISODES_PER_PICK_EPISODE = 5 / 3
MAX_SAVED_OBSERVATION_COUNT = {KIND_REACH: 2000, KIND_PICK: 2000, KIND_STUDENT: 300}
CHANCE_STANDARD_ERROR_COUNT = 2.0
TABLE_NAME = "onnx_policies.csv"


@dataclass(frozen=True)
class ExportablePolicy:
    """내보낼 정책 하나. student는 과제 환경을 만들 때 teacher의 파일도 쓴다."""

    kind: str
    policy_file: Path
    directory: Path
    episodes_per_position: int
    teacher_file: Path | None = None


@dataclass(frozen=True)
class SuccessCounts:
    """같은 에피소드를 PyTorch 정책과 ONNX 정책으로 실행한 결과."""

    episode_count: int
    pytorch_success_count: int
    onnx_success_count: int

    def compute_max_chance_difference(self) -> float:
        """성공률이 같은 두 정책을 같은 횟수만큼 평가할 때, 성공한 횟수가 우연히 다를 수 있는 크기."""
        fraction = (self.pytorch_success_count + self.onnx_success_count) / (2 * self.episode_count)
        standard_error = math.sqrt(2 * self.episode_count * fraction * (1.0 - fraction))
        return CHANCE_STANDARD_ERROR_COUNT * standard_error

    def are_close(self) -> bool:
        difference = abs(self.pytorch_success_count - self.onnx_success_count)
        return difference <= self.compute_max_chance_difference()


class RecordingPolicy:
    """PyTorch 정책을 감싸서, 받은 관측과 낸 명령을 저장한다. 어느 과제의 평가에도 그대로 쓸 수 있다."""

    def __init__(self, policy: object, max_count: int) -> None:
        self.policy = policy
        self.max_count = max_count
        self.observations: list[dict[str, numpy.ndarray]] = []
        self.actions: list[numpy.ndarray] = []

    def remember(self, observation: dict[str, numpy.ndarray], actions: numpy.ndarray) -> None:
        if len(self.actions) < self.max_count:
            self.observations.append(observation)
            self.actions.append(actions)

    def predict_actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        actions = self.policy.predict_actions_without_noise(observations)
        self.remember({OBSERVATION_NAME: observations.astype(numpy.float32)}, actions)
        return actions

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        action = self.policy.action_without_noise(observation)
        self.remember({OBSERVATION_NAME: observation[None, :].astype(numpy.float32)}, action[None, :])
        return action

    def __call__(self, *values: torch.Tensor) -> torch.Tensor:
        actions = self.policy(*values)
        observation = {}
        for name, value in zip(STUDENT_INPUT_NAMES, values, strict=True):
            observation[name] = value.numpy().copy()
        self.remember(observation, actions.numpy())
        return actions

    def save(self, path: Path) -> None:
        arrays = {ACTION_NAME: numpy.concatenate(self.actions)}
        for name in self.observations[0]:
            arrays[name] = numpy.concatenate([observation[name] for observation in self.observations])
        numpy.savez_compressed(path, **arrays)


def count_successes(
    remembering: RecordingPolicy, onnx_policy: OnnxPolicy, run_episodes: Callable[[object], list]
) -> SuccessCounts:
    pytorch_results = run_episodes(remembering)
    onnx_results = run_episodes(onnx_policy)
    return SuccessCounts(
        episode_count=len(pytorch_results),
        pytorch_success_count=sum(result.is_success for result in pytorch_results),
        onnx_success_count=sum(result.is_success for result in onnx_results),
    )


def evaluate_reach_policy(job: ExportablePolicy) -> tuple[RecordingPolicy, SuccessCounts]:
    policy, metadata = load_reach_policy(job.policy_file)
    onnx_file = job.directory / ONNX_FILE_NAME
    export_ppo_policy(policy.networks, policy.observation_statistics, onnx_file)
    remembering = RecordingPolicy(policy, MAX_SAVED_OBSERVATION_COUNT[KIND_REACH])
    environment = environment_for_the_policy_of(metadata)
    episodes = round(job.episodes_per_position * REACH_EPISODES_PER_PICK_EPISODE)

    def run_episodes(policy: object) -> list:
        return evaluate_without_noise(policy, environment, episodes)

    return remembering, count_successes(remembering, OnnxPolicy(onnx_file), run_episodes)


def evaluate_pick_policy(job: ExportablePolicy) -> tuple[RecordingPolicy, SuccessCounts]:
    policy, _ = load_pick_policy(job.policy_file)
    onnx_file = job.directory / ONNX_FILE_NAME
    export_ppo_policy(policy.networks, policy.observation_statistics, onnx_file)
    remembering = RecordingPolicy(policy, MAX_SAVED_OBSERVATION_COUNT[KIND_PICK])
    episodes = trials_of_the_evaluation(job.episodes_per_position)

    def run_episodes(policy: object) -> list:
        runner = PolicyInTheTableEnvironment(policy)
        return [runner.run(episode) for episode in episodes]

    return remembering, count_successes(remembering, OnnxPolicy(onnx_file), run_episodes)


def evaluate_student(job: ExportablePolicy) -> tuple[RecordingPolicy, SuccessCounts]:
    student, _ = load_the_student(job.policy_file)
    onnx_file = job.directory / ONNX_FILE_NAME
    export_student(student, onnx_file)
    remembering = RecordingPolicy(student, MAX_SAVED_OBSERVATION_COUNT[KIND_STUDENT])
    teacher, _ = load_pick_policy(job.teacher_file)
    environment = TableEnvironmentStudent(teacher)
    episodes = trials_of_the_evaluation(job.episodes_per_position)

    def run_episodes(student: object) -> list:
        return [environment.run(student, episode) for episode in episodes]

    return remembering, count_successes(remembering, OnnxStudent(onnx_file), run_episodes)


INFERENCE_METHODS = {KIND_REACH: evaluate_reach_policy, KIND_PICK: evaluate_pick_policy, KIND_STUDENT: evaluate_student}


def export_and_evaluate(job: ExportablePolicy) -> SuccessCounts:
    """정책 하나를 내보내고 에피소드를 실행한 뒤, 저장해 둔 관측과 명령을 파일로 쓴다. 작업 프로세스 하나가 정책
    하나를 맡는다."""
    torch.set_num_threads(1)
    job.directory.mkdir(parents=True, exist_ok=True)
    remembering, successes = INFERENCE_METHODS[job.kind](job)
    remembering.save(job.directory / EXPECTED_ACTIONS_NAME)
    return successes


def get_requested_tasks(arguments: argparse.Namespace) -> list[ExportablePolicy]:
    jobs = []
    for path in arguments.reach:
        directory = arguments.output_directory / f"reach_{path.parent.name}"
        jobs.append(ExportablePolicy(KIND_REACH, path, directory, arguments.episodes_per_position))
    for path in arguments.pick:
        directory = arguments.output_directory / f"pick_{path.name}"
        jobs.append(
            ExportablePolicy(KIND_PICK, path / NAME_OF_THE_POLICY_FILE, directory, arguments.episodes_per_position)
        )
    for path in arguments.student:
        jobs.append(
            ExportablePolicy(
                KIND_STUDENT,
                path / STUDENT_FILE_NAME,
                arguments.output_directory / f"student_{path.name}",
                arguments.episodes_per_position,
                arguments.teacher / NAME_OF_THE_POLICY_FILE,
            )
        )
    return jobs


def make_table_row(job: ExportablePolicy, successes: SuccessCounts, check: CheckResult) -> dict[str, object]:
    kilobytes = (job.directory / ONNX_FILE_NAME).stat().st_size / 1024
    is_passing = check.is_same() and check.is_fast_enough() and successes.are_close()
    row = {"kind": job.kind, "kilobytes": round(kilobytes, 1), "is_passing": is_passing}
    return row | asdict(check) | asdict(successes)


def main() -> None:
    parser = argparse.ArgumentParser(description="학습한 정책들을 ONNX로 내보내고 같은지 확인한다.")
    parser.add_argument("--reach", type=Path, nargs="*", default=[], help="팔 뻗기 정책의 파일(policy.pt)들")
    parser.add_argument("--pick", type=Path, nargs="*", default=[], help="집어 넣기 정책의 폴더들")
    parser.add_argument("--student", type=Path, nargs="*", default=[], help="카메라를 보는 student의 폴더들")
    parser.add_argument("--teacher", type=Path, default=None, help="student를 학습시킬 때 쓴 teacher의 폴더")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--episodes-per-position", type=int, default=DEFAULT_EPISODES_PER_POSITION)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.student and arguments.teacher is None:
        parser.error("--student에는 --teacher가 있어야 합니다.")
    jobs = get_requested_tasks(arguments)
    if not jobs:
        parser.error("내보낼 정책이 없습니다.")

    print(f"[내보내기] 정책 {len(jobs)}개를 ONNX로 내보내고, 같은 에피소드를 PyTorch와 ONNX로 실행합니다.", flush=True)
    context = multiprocessing.get_context("spawn")
    results = []
    with context.Pool(min(arguments.workers, len(jobs))) as pool:
        for job, successes in zip(jobs, pool.imap(export_and_evaluate, jobs), strict=True):
            results.append(successes)
            print(
                f"  {job.directory.name}: 성공 PyTorch {successes.pytorch_success_count}, "
                f"ONNX {successes.onnx_success_count} / {successes.episode_count}"
                f"(횟수 차이의 기준 {successes.compute_max_chance_difference():.1f}번 이하, "
                f"{format_verdict(is_passing=successes.are_close())})",
                flush=True,
            )
    print("[확인] 저장해 둔 관측으로 두 명령을 비교하고 시간을 측정합니다.", flush=True)
    rows = []
    for job, successes in zip(jobs, results, strict=True):
        check = check_policy(job.directory)
        print_check(check)
        rows.append(make_table_row(job, successes, check))
    path = arguments.output_directory / TABLE_NAME
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pass_count = sum(bool(row["is_passing"]) for row in rows)
    print(f"[판정] 정책 {len(rows)}개 가운데 {pass_count}개가 세 기준을 모두 통과")
    print(f"[표] 저장: {path}")


if __name__ == "__main__":
    main()
