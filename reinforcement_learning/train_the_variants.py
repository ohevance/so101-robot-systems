"""하나씩만 바꾼 학습(변형)을 차례로 돌리고, 학습을 마친 정책을 평가한다.

변형의 목록은 variants_of_the_trainings.py에 셋이 있다. ppo와 sac는 그 알고리즘의 설정값을, task는 과제를 바꾼 것이다.
변형 하나는 시드 여러 개를 한꺼번에 학습한다(train_with_several_seeds.py).
결과는 <결과를 둘 폴더>/<변형의 이름>/seed_<시드>에 남는다.

- 몇 시간이 걸리는 일이라 이어서 할 수 있게 했다. 다시 실행하면 이미 끝난 시드는 건너뛴다.
- 변형 하나가 끝날 때마다 걸린 시간, 판정을 통과한 시드의 수, 평균 오차를 한 줄로 찍는다.
- 값을 크게 바꾸면 신경망의 숫자가 무너져 학습이 끝까지 가지 못할 수 있다. 그것도 결과이므로, 그 시드를 적고
  다음 변형으로 넘어간다.

실행: python train_the_variants.py --what ppo --output <결과를 둘 폴더> [--steps 1000000]
      [--seeds 1 2 3 4 5] [--at-once <한꺼번에 돌릴 수>] [--seconds-between-lines 60]
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    CRITERION_IN_CENTIMETERS,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    result_of_the_training_in,
    text_of_the_range,
)
from so101_reach_policy import NAME_OF_THE_POLICY_FILE
from variants_of_the_trainings import (
    ALL_VARIANTS,
    NAME_OF_PPO_IN_THE_COMMAND,
    NAME_OF_SAC_IN_THE_COMMAND,
    NAME_OF_THE_TASK_IN_THE_COMMAND,
    VariantOfTheSettings,
    VariantOfTheTask,
)

FOLDER_OF_THE_SCRIPTS = Path(__file__).resolve().parent
SCRIPT_THAT_TRAINS_SEVERAL_SEEDS = FOLDER_OF_THE_SCRIPTS / "train_with_several_seeds.py"
SCRIPT_THAT_EVALUATES = FOLDER_OF_THE_SCRIPTS / "look_at_the_reach_policy.py"
SCRIPTS_OF_THE_TRAININGS = {
    NAME_OF_PPO_IN_THE_COMMAND: FOLDER_OF_THE_SCRIPTS / "train_so101_reach_with_ppo.py",
    NAME_OF_SAC_IN_THE_COMMAND: FOLDER_OF_THE_SCRIPTS / "train_so101_reach_with_sac.py",
    NAME_OF_THE_TASK_IN_THE_COMMAND: FOLDER_OF_THE_SCRIPTS / "train_so101_reach_with_ppo.py",
}
# 앞의 비교에서 쓴 스텝의 수와 같다. 기본값의 결과를 그때의 것으로 쓰기 때문이다.
DEFAULT_STEPS_OF_THE_TRAININGS = {
    NAME_OF_PPO_IN_THE_COMMAND: 1_000_000,
    NAME_OF_SAC_IN_THE_COMMAND: 307_200,
    NAME_OF_THE_TASK_IN_THE_COMMAND: 1_000_000,
}
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_SECONDS_BETWEEN_LINES = 60.0
SECONDS_PER_MINUTE = 60.0
NAME_OF_THE_SCREEN_OF_THE_EVALUATION = "evaluation.txt"


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="하나씩만 바꾼 학습을 차례로 돌린다.")
    parser.add_argument("--what", choices=tuple(ALL_VARIANTS), required=True, help="무엇을 바꾼 변형들인가")
    parser.add_argument("--output", type=Path, required=True, help="변형마다의 폴더를 만들 곳")
    parser.add_argument("--steps", type=int, default=None, help="학습 하나의 환경 스텝(안 주면 앞의 비교와 같은 수)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="난수의 시드들")
    parser.add_argument("--at-once", type=int, default=None, help="한꺼번에 돌릴 학습의 수(안 주면 코어의 수로 정함)")
    parser.add_argument(
        "--seconds-between-lines", type=float, default=DEFAULT_SECONDS_BETWEEN_LINES, help="진행을 찍는 간격(초)"
    )
    return parser.parse_args()


class TrainingsOfOneVariant:
    """변형 하나를 시드마다 한 번씩 학습하고 평가하는 일."""

    def __init__(
        self, script: Path, variant: VariantOfTheSettings | VariantOfTheTask, output: Path, seeds: list[int]
    ) -> None:
        self.script = script
        self.variant = variant
        self.folder = output / variant.name_of_the_folder()
        self.folders_of_the_seeds = [self.folder / f"seed_{seed}" for seed in seeds]
        self.seeds = seeds

    def folders_without(self, name_of_a_file: str) -> list[Path]:
        return [folder for folder in self.folders_of_the_seeds if not (folder / name_of_a_file).is_file()]

    def is_finished(self) -> bool:
        """평가는 학습이 끝난 뒤에만 하므로, 평가 표가 모두 있으면 끝난 것이다."""
        return not self.folders_without(NAME_OF_THE_TABLE_OF_THE_EVALUATION)

    def train(self, steps: int, number_at_once: int | None, seconds_between_lines: float) -> None:
        """시드들을 한꺼번에 학습한다. 끝까지 가지 못한 시드는 그 도구가 화면에 적는다."""
        command = [
            sys.executable,
            "-u",
            str(SCRIPT_THAT_TRAINS_SEVERAL_SEEDS),
            "--script",
            str(self.script),
            "--output",
            str(self.folder),
            "--steps",
            str(steps),
            "--seconds-between-lines",
            str(seconds_between_lines),
            *self.variant.arguments_of_the_training(),
            "--seeds",
            *[str(seed) for seed in self.seeds],
        ]
        if number_at_once is not None:
            command.extend(["--at-once", str(number_at_once)])
        subprocess.run(command, check=False)

    def evaluate(self) -> None:
        """학습은 끝났고 평가 표가 없는 시드의 정책들을 한꺼번에 평가한다."""
        folders_without_a_policy = self.folders_without(NAME_OF_THE_POLICY_FILE)
        folders = []
        for folder in self.folders_without(NAME_OF_THE_TABLE_OF_THE_EVALUATION):
            if folder not in folders_without_a_policy:
                folders.append(folder)
        with ThreadPoolExecutor(max_workers=len(self.seeds)) as pool:
            for _ in pool.map(evaluate_the_policy_in, folders):
                pass

    def print_the_result(self) -> None:
        means = []
        for folder in self.folders_of_the_seeds:
            if (folder / NAME_OF_THE_TABLE_OF_THE_EVALUATION).is_file():
                result = result_of_the_training_in(folder)
                means.append(float(numpy.mean(result.distances_at_the_end_in_centimeters)))
        number_of_seeds = len(self.seeds)
        if not means:
            print(f"  결과: 시드 {number_of_seeds}개 모두 학습이 끝까지 가지 못함", flush=True)
            return
        number_of_passes = sum(1 for mean in means if mean <= CRITERION_IN_CENTIMETERS)
        line = (
            f"  결과: 판정(평균 {CRITERION_IN_CENTIMETERS:.1f} cm 이하)을 통과한 시드 {number_of_seeds}개 가운데"
            f" {number_of_passes}개, 평균 오차 {text_of_the_range(means, 2)} cm"
        )
        if len(means) < number_of_seeds:
            line += f"(끝까지 가지 못한 시드 {number_of_seeds - len(means)}개는 뺌)"
        print(line, flush=True)


def evaluate_the_policy_in(folder: Path) -> None:
    """정책 하나를 목표 300개로 평가하고 표와 그림을 남긴다. 화면에 찍는 글은 그 폴더의 파일로 보낸다."""
    command = [
        sys.executable,
        "-u",
        str(SCRIPT_THAT_EVALUATES),
        "--folder",
        str(folder),
        "--episodes-in-the-video",
        "0",
    ]
    with (folder / NAME_OF_THE_SCREEN_OF_THE_EVALUATION).open("w", encoding="utf-8") as file_of_the_screen:
        subprocess.run(command, stdout=file_of_the_screen, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    arguments = parsed_arguments()
    steps = arguments.steps
    if steps is None:
        steps = DEFAULT_STEPS_OF_THE_TRAININGS[arguments.what]
    script = SCRIPTS_OF_THE_TRAININGS[arguments.what]
    waiting = []
    variants = ALL_VARIANTS[arguments.what]
    for variant in variants:
        trainings = TrainingsOfOneVariant(script, variant, arguments.output, arguments.seeds)
        if not trainings.is_finished():
            waiting.append(trainings)
    print(
        f"[변형] {arguments.what}, {len(variants)}가지 가운데 {len(waiting)}가지가 남음"
        f"(가지마다 시드 {len(arguments.seeds)}개, {steps:,}스텝)",
        flush=True,
    )
    for number, trainings in enumerate(waiting, start=1):
        print(f"[변형 {number}/{len(waiting)}] {trainings.variant.name_of_the_folder()}", flush=True)
        started_at = time.monotonic()
        trainings.train(steps, arguments.at_once, arguments.seconds_between_lines)
        trainings.evaluate()
        trainings.print_the_result()
        print(f"  걸린 시간 {(time.monotonic() - started_at) / SECONDS_PER_MINUTE:.1f}분", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("멈췄습니다. 다시 실행하면 끝나지 않은 시드부터 이어서 합니다.")
        sys.exit(1)
