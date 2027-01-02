"""에이전트가 보상과 환경 설정을 코드로 쓰고, 학습을 실행하고, 결과를 읽고 고치는 일을 반복한다.

사람이 하는 일은 과제를 프롬프트로 적어 주는 것(agent_prompts.py)뿐이다. 에이전트는 이 PC에서 실행하는 공개 언어
모델이고, 할 수 있는 일은 도구 네 개(reward_experiment_tools.py)뿐이다. 에이전트가 쓴 코드는 검사를 통과해야
실행되고, 학습은 별도의 프로세스에서 정해 둔 스텝 수와 제한 시간 안에서 실행된다.

--output 폴더에 저장하는 것:
    round_1/<후보 이름>/   에이전트가 쓴 코드(고쳐 쓴 것 포함), 설정, 이유, 학습 결과
    conversation.jsonl     주고받은 모든 메시지: 에이전트의 생각과 답, 호출한 도구, 도구가 돌려준 글
    candidates.csv         후보마다 한 줄

    python run_agent_reward_experiment.py --scene <장면 json> --motors <모터 json> --output <폴더> --model qwen3.5:9b
"""

import argparse
import csv
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_conversation import ConversationRecord, run_round
from agent_prompts import build_round_prompt, build_task_prompt
from demonstration_selection import collect_successful_demonstrations
from local_language_model import DEFAULT_MODEL, LOCAL_SERVER_URL, LanguageModel, LocalLanguageModel
from motors_of_the_so101 import load_the_motors
from real_table_environment import build_real_table, load_scene
from reward_experiment_tools import (
    PERCENT,
    TRAINING_DIRECTORY_NAME,
    ExperimentLimits,
    RewardExperimentTools,
    get_success_rate,
    load_result,
)
from so101_table_judgment import compute_box_inner_limits
from train_candidate import DEFAULT_TRAINING_STEPS

CANDIDATE_CSV_NAME = "candidates.csv"
# 실험이 끝나면 쓰는 파일. 가장 좋았던 후보의 폴더가 적혀 있다.
BEST_CANDIDATE_FILE_NAME = "best_candidate.txt"
TRAINING_SCREEN_FILE_NAME = "training_screen.txt"
TRAINING_SCRIPT_PATH = Path(__file__).resolve().parent / "train_candidate.py"
MAX_TRAINING_DURATION_S = 3600
POLL_INTERVAL_S = 1.0


@dataclass(frozen=True)
class TrainingOptions:
    """후보를 학습시키는 조건. 에이전트는 바꿀 수 없다.

    initial_policy_path가 있으면 그 정책에서 시작해 추가로 학습한다.
    """

    scene: Path
    motors: Path
    steps: int
    seed: int
    thread_count: int
    parallel_trainings: int
    initial_policy_path: Path | None = None


class CandidateTrainer:
    """후보마다 프로세스 하나로 학습시킨다. 정해 둔 개수만큼 동시에 실행하고, 제한 시간을 넘기면 중단한다."""

    def __init__(self, options: TrainingOptions) -> None:
        self.options = options

    def __call__(self, directories: Sequence[Path]) -> list[dict[str, object] | str]:
        waiting = list(directories)
        running: dict[Path, tuple[subprocess.Popen[bytes], float]] = {}
        exit_messages: dict[Path, str] = {}
        try:
            while waiting or running:
                while waiting and len(running) < self.options.parallel_trainings:
                    directory = waiting.pop(0)
                    running[directory] = (self.start_training(directory), time.monotonic())
                self.collect_finished(running, exit_messages)
                time.sleep(POLL_INTERVAL_S)
        finally:
            for process, _ in running.values():
                process.kill()
        return [self.read_training_answer(directory, exit_messages[directory]) for directory in directories]

    def start_training(self, directory: Path) -> "subprocess.Popen[bytes]":
        output = directory / TRAINING_DIRECTORY_NAME
        output.mkdir(parents=True, exist_ok=True)
        options = self.options
        command = [sys.executable, "-u", str(TRAINING_SCRIPT_PATH), "--candidate", str(directory)]
        command += ["--scene", str(options.scene), "--motors", str(options.motors), "--output", str(output)]
        command += ["--steps", str(options.steps), "--seed", str(options.seed), "--threads", str(options.thread_count)]
        if options.initial_policy_path is not None:
            command += ["--start-from", str(options.initial_policy_path)]
        with (output / TRAINING_SCREEN_FILE_NAME).open("wb") as screen_file:
            return subprocess.Popen(command, stdout=screen_file, stderr=subprocess.STDOUT)

    def collect_finished(
        self, running: dict[Path, tuple["subprocess.Popen[bytes]", float]], exit_messages: dict[Path, str]
    ) -> None:
        for directory, (process, start_time_s) in list(running.items()):
            if process.poll() is None and time.monotonic() - start_time_s > MAX_TRAINING_DURATION_S:
                process.kill()
                process.wait()
                exit_messages[directory] = f"{MAX_TRAINING_DURATION_S // 60}분 안에 끝나지 않았습니다."
                del running[directory]
            elif process.poll() is not None:
                exit_messages[directory] = ""
                if process.returncode != 0:
                    exit_messages[directory] = read_last_line(
                        directory / TRAINING_DIRECTORY_NAME / TRAINING_SCREEN_FILE_NAME
                    )
                del running[directory]

    def read_training_answer(self, directory: Path, exit_message: str) -> dict[str, object] | str:
        result = load_result(directory)
        if exit_message or result is None:
            return f"까닭: {exit_message}"
        return result


def read_last_line(path: Path) -> str:
    lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not lines:
        return "화면에 나온 글이 없습니다."
    return lines[-1].strip()


def save_candidate_table(tools: RewardExperimentTools, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["round", "candidate", "write_count", "accepted", "success_rate", "environment_steps", "reason"]
        )
        for candidate in tools.candidates.values():
            success_rate = ""
            steps = ""
            if candidate.result is not None:
                success_rate = get_success_rate(candidate)
                steps = candidate.result["environment_steps"]
            row = [candidate.round_number, candidate.name, candidate.write_count, candidate.is_accepted]
            writer.writerow([*row, success_rate, steps, candidate.reason])


def run_experiment(model: LanguageModel, tools: RewardExperimentTools, output: Path, task: str) -> None:
    record = ConversationRecord(output)
    record.add(0, "task", text=task)
    while tools.round_number < tools.limits.round_count and not tools.has_finished:
        print(f"  회차 {tools.round_number + 1} / {tools.limits.round_count}", flush=True)
        tools.start_round()
        run_round(model, tools, record, task, build_round_prompt(tools))
        save_candidate_table(tools, output / CANDIDATE_CSV_NAME)
        for candidate in tools.get_round_candidates():
            if candidate.result is not None:
                print(f"    {candidate.name}: 성공률 {get_success_rate(candidate) * PERCENT:.0f}%", flush=True)
    best_candidate = tools.find_best_candidate()
    if best_candidate is None:
        raise RuntimeError("학습까지 마친 후보가 없습니다. 대화 기록(conversation.jsonl)을 확인하세요.")
    (output / BEST_CANDIDATE_FILE_NAME).write_text(
        f"{best_candidate.directory.relative_to(output)}\n", encoding="utf-8"
    )
    print(
        f"[에이전트] 가장 좋았던 후보: {best_candidate.name}, "
        f"성공률 {get_success_rate(best_candidate) * PERCENT:.0f}% ({best_candidate.directory})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 보상과 환경 설정을 쓰고 학습을 반복한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", default=LOCAL_SERVER_URL)
    parser.add_argument("--rounds", type=int, default=ExperimentLimits.round_count)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAINING_STEPS, help="후보 하나를 학습시키는 환경 스텝 수")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1, help="학습 하나가 물리 계산에 쓸 CPU 스레드 수")
    parser.add_argument("--parallel-trainings", type=int, default=ExperimentLimits.max_candidates_per_round)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    real_table = build_real_table(load_scene(arguments.scene), motors)
    limits = ExperimentLimits(round_count=arguments.rounds)
    options = TrainingOptions(
        scene=arguments.scene,
        motors=arguments.motors,
        steps=arguments.steps,
        seed=arguments.seed,
        thread_count=arguments.threads,
        parallel_trainings=arguments.parallel_trainings,
    )
    tools = RewardExperimentTools(
        directory=arguments.output,
        limits=limits,
        trainer=CandidateTrainer(options),
        demonstrations=collect_successful_demonstrations(real_table.scene, motors),
        box_limits=compute_box_inner_limits(real_table.task_table.box_center_m),
    )
    tools.load_completed_rounds()
    model = LocalLanguageModel(arguments.model, arguments.address, arguments.seed)
    run_experiment(model, tools, arguments.output, build_task_prompt(limits, arguments.steps))


if __name__ == "__main__":
    main()
