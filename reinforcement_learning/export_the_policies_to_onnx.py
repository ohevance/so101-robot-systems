"""학습한 정책들을 ONNX 파일로 내보내고, 원래의 PyTorch 정책과 같은지 확인한다.

차례:
  1. 정책마다 ONNX 파일로 내보낸다.
  2. PyTorch의 정책으로 시도 300번을 돌리며, 받은 관측과 낸 행동을 적어 둔다. 같은 시도를 ONNX의 정책으로도 돌린다.
  3. 적어 둔 관측을 ONNX의 정책에 넣어 행동을 견주고 시간을 잰다(check_the_onnx_policies.py).
     시간은 다른 일이 모두 끝난 뒤에 잰다.

행동의 차이와 시간의 기준은 check_the_onnx_policies.py에 있고, 하나를 더한다: 같은 시도 300번에서 성공한 횟수의 차이가,
같은 정책을 두 번 시험해도 생기는 우연의 폭(차이의 표준오차의 두 배) 안이다. 블록을 쥐는 순간은 아주 작은 차이로도
갈리므로, 행동이 100만분의 1만 달라도 몇 번은 결과가 바뀐다.

실행: MUJOCO_GL=egl python export_the_policies_to_onnx.py --reach <policy.pt> --pick <정책 폴더> [...]
      --student <student 폴더> [...] --teacher <teacher 폴더> --output-folder <폴더> [--workers 4]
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
from check_the_onnx_policies import (
    NAME_OF_THE_ACTION,
    NAME_OF_THE_ANSWERS,
    NAME_OF_THE_ONNX_FILE,
    ResultOfTheCheck,
    check_the_policy,
    say_the_check,
    word_of,
)
from policies_in_onnx import (
    NAME_OF_THE_OBSERVATION,
    NAMES_OF_THE_INPUTS_OF_A_STUDENT,
    PolicyInOnnx,
    StudentInOnnx,
    export_a_policy_of_ppo,
    export_a_student,
)
from so101_pick_policy import NAME_OF_THE_POLICY_FILE, PolicyInTheTableEnvironment, trials_of_the_evaluation
from so101_pick_policy import load_the_policy as load_the_pick_policy
from so101_reach_policy import environment_for_the_policy_of, evaluate_without_noise
from so101_reach_policy import load_the_policy as load_the_reach_policy
from so101_student_policy import NAME_OF_THE_STUDENT_FILE, StudentInTheTableEnvironment, load_the_student

KIND_REACH = "reach"
KIND_PICK = "pick"
KIND_STUDENT = "student"
DEFAULT_TRIALS_ON_EACH_PLACE = 60
# 팔 뻗기는 에피소드 하나에 목표가 셋, 집어 넣기는 자리가 다섯이다. 둘 다 300번이 되게 맞춘다.
EPISODES_OF_THE_REACH_TASK_FOR_ONE_TRIAL_ON_EACH_PLACE = 5 / 3
MOST_OBSERVATIONS_TO_REMEMBER = {KIND_REACH: 2000, KIND_PICK: 2000, KIND_STUDENT: 300}
STANDARD_ERRORS_THAT_ARE_CHANCE = 2.0
NAME_OF_THE_TABLE = "onnx_policies.csv"


@dataclass(frozen=True)
class PolicyToExport:
    """내보낼 정책 하나. student는 과제 환경을 만들 때 teacher의 파일도 쓴다."""

    kind: str
    file_of_the_policy: Path
    folder: Path
    trials_on_each_place: int
    file_of_the_teacher: Path | None = None


@dataclass(frozen=True)
class SuccessesOfTheTwo:
    """같은 시도를 PyTorch의 정책과 ONNX의 정책으로 돌린 결과."""

    number_of_trials: int
    successes_of_pytorch: int
    successes_of_onnx: int

    def largest_difference_by_chance(self) -> float:
        """성공률이 같은 두 정책을 같은 횟수만큼 시험할 때, 성공한 횟수가 우연히 벌어지는 폭."""
        share = (self.successes_of_pytorch + self.successes_of_onnx) / (2 * self.number_of_trials)
        standard_error = math.sqrt(2 * self.number_of_trials * share * (1.0 - share))
        return STANDARD_ERRORS_THAT_ARE_CHANCE * standard_error

    def are_close(self) -> bool:
        difference = abs(self.successes_of_pytorch - self.successes_of_onnx)
        return difference <= self.largest_difference_by_chance()


class PolicyThatRemembers:
    """PyTorch의 정책을 감싸, 받은 관측과 낸 행동을 적어 둔다. 어느 과제의 평가에도 그대로 들어간다."""

    def __init__(self, policy: object, most: int) -> None:
        self.policy = policy
        self.most = most
        self.observations: list[dict[str, numpy.ndarray]] = []
        self.actions: list[numpy.ndarray] = []

    def remember(self, observation: dict[str, numpy.ndarray], actions: numpy.ndarray) -> None:
        if len(self.actions) < self.most:
            self.observations.append(observation)
            self.actions.append(actions)

    def actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        actions = self.policy.actions_without_noise(observations)
        self.remember({NAME_OF_THE_OBSERVATION: observations.astype(numpy.float32)}, actions)
        return actions

    def action_without_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        action = self.policy.action_without_noise(observation)
        self.remember({NAME_OF_THE_OBSERVATION: observation[None, :].astype(numpy.float32)}, action[None, :])
        return action

    def __call__(self, *values: torch.Tensor) -> torch.Tensor:
        actions = self.policy(*values)
        observation = {}
        for name, value in zip(NAMES_OF_THE_INPUTS_OF_A_STUDENT, values, strict=True):
            observation[name] = value.numpy().copy()
        self.remember(observation, actions.numpy())
        return actions

    def save(self, path: Path) -> None:
        arrays = {NAME_OF_THE_ACTION: numpy.concatenate(self.actions)}
        for name in self.observations[0]:
            arrays[name] = numpy.concatenate([observation[name] for observation in self.observations])
        numpy.savez_compressed(path, **arrays)


def successes_of_the_two(
    remembering: PolicyThatRemembers, in_onnx: PolicyInOnnx, run_the_trials: Callable[[object], list]
) -> SuccessesOfTheTwo:
    results_of_pytorch = run_the_trials(remembering)
    results_of_onnx = run_the_trials(in_onnx)
    return SuccessesOfTheTwo(
        number_of_trials=len(results_of_pytorch),
        successes_of_pytorch=sum(result.is_success for result in results_of_pytorch),
        successes_of_onnx=sum(result.is_success for result in results_of_onnx),
    )


def try_a_reach_policy(work: PolicyToExport) -> tuple[PolicyThatRemembers, SuccessesOfTheTwo]:
    policy, facts = load_the_reach_policy(work.file_of_the_policy)
    file_of_the_onnx = work.folder / NAME_OF_THE_ONNX_FILE
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, file_of_the_onnx)
    remembering = PolicyThatRemembers(policy, MOST_OBSERVATIONS_TO_REMEMBER[KIND_REACH])
    environment = environment_for_the_policy_of(facts)
    episodes = round(work.trials_on_each_place * EPISODES_OF_THE_REACH_TASK_FOR_ONE_TRIAL_ON_EACH_PLACE)

    def run_the_trials(any_policy: object) -> list:
        return evaluate_without_noise(any_policy, environment, episodes)

    return remembering, successes_of_the_two(remembering, PolicyInOnnx(file_of_the_onnx), run_the_trials)


def try_a_pick_policy(work: PolicyToExport) -> tuple[PolicyThatRemembers, SuccessesOfTheTwo]:
    policy, _ = load_the_pick_policy(work.file_of_the_policy)
    file_of_the_onnx = work.folder / NAME_OF_THE_ONNX_FILE
    export_a_policy_of_ppo(policy.networks, policy.average_of_the_observations, file_of_the_onnx)
    remembering = PolicyThatRemembers(policy, MOST_OBSERVATIONS_TO_REMEMBER[KIND_PICK])
    trials = trials_of_the_evaluation(work.trials_on_each_place)

    def run_the_trials(any_policy: object) -> list:
        runner = PolicyInTheTableEnvironment(any_policy)
        return [runner.run(trial) for trial in trials]

    return remembering, successes_of_the_two(remembering, PolicyInOnnx(file_of_the_onnx), run_the_trials)


def try_a_student(work: PolicyToExport) -> tuple[PolicyThatRemembers, SuccessesOfTheTwo]:
    student, _ = load_the_student(work.file_of_the_policy)
    file_of_the_onnx = work.folder / NAME_OF_THE_ONNX_FILE
    export_a_student(student, file_of_the_onnx)
    remembering = PolicyThatRemembers(student, MOST_OBSERVATIONS_TO_REMEMBER[KIND_STUDENT])
    teacher, _ = load_the_pick_policy(work.file_of_the_teacher)
    environment = StudentInTheTableEnvironment(teacher)
    trials = trials_of_the_evaluation(work.trials_on_each_place)

    def run_the_trials(any_student: object) -> list:
        return [environment.run(any_student, trial) for trial in trials]

    return remembering, successes_of_the_two(remembering, StudentInOnnx(file_of_the_onnx), run_the_trials)


WAYS_TO_TRY = {KIND_REACH: try_a_reach_policy, KIND_PICK: try_a_pick_policy, KIND_STUDENT: try_a_student}


def export_and_try(work: PolicyToExport) -> SuccessesOfTheTwo:
    """정책 하나를 내보내고 시도를 돌리고, 적어 둔 관측과 행동을 저장한다. 일꾼 프로세스 하나가 맡는다."""
    torch.set_num_threads(1)
    work.folder.mkdir(parents=True, exist_ok=True)
    remembering, successes = WAYS_TO_TRY[work.kind](work)
    remembering.save(work.folder / NAME_OF_THE_ANSWERS)
    return successes


def works_asked_by(arguments: argparse.Namespace) -> list[PolicyToExport]:
    works = []
    for path in arguments.reach:
        folder = arguments.output_folder / f"reach_{path.parent.name}"
        works.append(PolicyToExport(KIND_REACH, path, folder, arguments.trials_on_each_place))
    for path in arguments.pick:
        folder = arguments.output_folder / f"pick_{path.name}"
        works.append(PolicyToExport(KIND_PICK, path / NAME_OF_THE_POLICY_FILE, folder, arguments.trials_on_each_place))
    for path in arguments.student:
        works.append(
            PolicyToExport(
                KIND_STUDENT,
                path / NAME_OF_THE_STUDENT_FILE,
                arguments.output_folder / f"student_{path.name}",
                arguments.trials_on_each_place,
                arguments.teacher / NAME_OF_THE_POLICY_FILE,
            )
        )
    return works


def row_of_the_table(work: PolicyToExport, successes: SuccessesOfTheTwo, check: ResultOfTheCheck) -> dict[str, object]:
    kilobytes = (work.folder / NAME_OF_THE_ONNX_FILE).stat().st_size / 1024
    passes = check.is_the_same() and check.is_fast_enough() and successes.are_close()
    row = {"kind": work.kind, "kilobytes": round(kilobytes, 1), "passes": passes}
    return row | asdict(check) | asdict(successes)


def main() -> None:
    parser = argparse.ArgumentParser(description="학습한 정책들을 ONNX로 내보내고 같은지 확인한다.")
    parser.add_argument("--reach", type=Path, nargs="*", default=[], help="팔 뻗기 정책의 파일(policy.pt)들")
    parser.add_argument("--pick", type=Path, nargs="*", default=[], help="집어 넣기 정책의 폴더들")
    parser.add_argument("--student", type=Path, nargs="*", default=[], help="카메라를 보는 student의 폴더들")
    parser.add_argument("--teacher", type=Path, default=None, help="student를 가르친 teacher의 폴더")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--trials-on-each-place", type=int, default=DEFAULT_TRIALS_ON_EACH_PLACE)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.student and arguments.teacher is None:
        parser.error("--student에는 --teacher가 있어야 합니다.")
    works = works_asked_by(arguments)
    if not works:
        parser.error("내보낼 정책이 없습니다.")

    print(f"[내보내기] 정책 {len(works)}개를 ONNX로 내보내고, 같은 시도를 PyTorch와 ONNX로 돌립니다.", flush=True)
    context = multiprocessing.get_context("spawn")
    results = []
    with context.Pool(min(arguments.workers, len(works))) as pool:
        for work, successes in zip(works, pool.imap(export_and_try, works), strict=True):
            results.append(successes)
            print(
                f"  {work.folder.name}: 성공 PyTorch {successes.successes_of_pytorch}, "
                f"ONNX {successes.successes_of_onnx} / {successes.number_of_trials}"
                f"(차이의 기준 {successes.largest_difference_by_chance():.1f}번 이하, "
                f"{word_of(passes=successes.are_close())})",
                flush=True,
            )
    print("[확인] 적어 둔 관측에서 두 행동을 견주고 시간을 잽니다.", flush=True)
    rows = []
    for work, successes in zip(works, results, strict=True):
        check = check_the_policy(work.folder)
        say_the_check(check)
        rows.append(row_of_the_table(work, successes, check))
    path = arguments.output_folder / NAME_OF_THE_TABLE
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    number_of_passes = sum(bool(row["passes"]) for row in rows)
    print(f"[판정] 정책 {len(rows)}개 가운데 {number_of_passes}개가 세 기준을 모두 통과")
    print(f"[표] 저장: {path}")


if __name__ == "__main__":
    main()
