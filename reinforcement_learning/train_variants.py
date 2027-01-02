"""설정을 하나씩만 바꾼 학습(변형)을 순서대로 실행하고, 학습을 마친 정책을 평가한다.

변형의 목록은 training_variants.py에 3개가 있다. ppo와 sac는 그 알고리즘의 설정값을, task는 과제를 바꾼 것이다.
변형마다 여러 시드를 한꺼번에 학습한다(train_with_multiple_seeds.py).
결과는 <결과를 저장할 폴더>/<변형의 이름>/seed_<시드>에 저장된다.

- 몇 시간이 걸리는 일이라서 이어서 할 수 있게 했다. 다시 실행하면 이미 끝난 시드는 건너뛴다.
- 변형 하나가 끝날 때마다 걸린 시간, 합격 기준을 통과한 시드의 수, 평균 오차를 한 줄로 출력한다.
- 값을 크게 바꾸면 신경망의 값이 발산해서 학습을 끝내지 못할 수 있다. 그것도 결과이므로, 그 시드를 적고
  다음 변형으로 넘어간다.

실행: python train_variants.py --variant-kind ppo --output <결과를 저장할 폴더> [--steps 1000000]
      [--seeds 1 2 3 4 5] [--parallel <한꺼번에 실행할 수>] [--print-interval-s 60]
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
from compare_ppo_and_sac import (
    EVALUATION_TABLE_NAME,
    SUCCESS_THRESHOLD_CM,
    format_median_and_range,
    read_training_result,
)
from so101_reach_policy import NAME_OF_THE_POLICY_FILE
from training_variants import (
    ALL_VARIANTS,
    PPO_ARGUMENT,
    SAC_ARGUMENT,
    TASK_ARGUMENT,
    SettingVariant,
    TaskVariant,
)

SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
MULTIPLE_SEED_SCRIPT = SCRIPTS_DIRECTORY / "train_with_multiple_seeds.py"
EVALUATION_SCRIPT = SCRIPTS_DIRECTORY / "evaluate_reach_policy.py"
TRAINING_SCRIPTS = {
    PPO_ARGUMENT: SCRIPTS_DIRECTORY / "train_reach_policy_with_ppo.py",
    SAC_ARGUMENT: SCRIPTS_DIRECTORY / "train_reach_policy_with_sac.py",
    TASK_ARGUMENT: SCRIPTS_DIRECTORY / "train_reach_policy_with_ppo.py",
}
# 이전 비교에서 쓴 스텝의 수와 같다. 기본값의 결과로 그때의 것을 쓰기 때문이다.
DEFAULT_TRAINING_STEPS = {
    PPO_ARGUMENT: 1_000_000,
    SAC_ARGUMENT: 307_200,
    TASK_ARGUMENT: 1_000_000,
}
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_PRINT_INTERVAL_S = 60.0
SECONDS_PER_MINUTE = 60.0
EVALUATION_SCREEN_FILE_NAME = "evaluation.txt"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="설정을 하나씩만 바꾼 학습을 순서대로 실행한다.")
    parser.add_argument("--variant-kind", choices=tuple(ALL_VARIANTS), required=True, help="무엇을 바꾼 변형들인가")
    parser.add_argument("--output", type=Path, required=True, help="변형마다의 폴더를 만들 곳")
    parser.add_argument(
        "--steps", type=int, default=None, help="학습 하나의 환경 스텝(적지 않으면 이전 비교와 같은 수)"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="난수의 시드들")
    parser.add_argument("--parallel", type=int, default=None, help="한꺼번에 실행할 학습의 수(기본: 코어 수에 맞춤)")
    parser.add_argument(
        "--print-interval-s", type=float, default=DEFAULT_PRINT_INTERVAL_S, help="진행 상황을 출력하는 간격(초)"
    )
    return parser.parse_args()


class VariantTrainings:
    """변형 하나를 시드마다 한 번씩 학습하고 평가하는 일."""

    def __init__(self, script: Path, variant: SettingVariant | TaskVariant, output: Path, seeds: list[int]) -> None:
        self.script = script
        self.variant = variant
        self.output_directory = output / variant.get_directory_name()
        self.seed_directories = [self.output_directory / f"seed_{seed}" for seed in seeds]
        self.seeds = seeds

    def find_directories_without(self, file_name: str) -> list[Path]:
        return [directory for directory in self.seed_directories if not (directory / file_name).is_file()]

    def is_finished(self) -> bool:
        """평가는 학습이 끝난 뒤에만 하므로, 평가 표가 모두 있으면 끝난 것이다."""
        return not self.find_directories_without(EVALUATION_TABLE_NAME)

    def train(self, step_count: int, parallel_count: int | None, print_interval_s: float) -> None:
        """여러 시드를 한꺼번에 학습한다. 학습을 끝내지 못한 시드는 train_with_multiple_seeds.py가 화면에 출력한다."""
        command = [
            sys.executable,
            "-u",
            str(MULTIPLE_SEED_SCRIPT),
            "--script",
            str(self.script),
            "--output",
            str(self.output_directory),
            "--steps",
            str(step_count),
            "--print-interval-s",
            str(print_interval_s),
            *self.variant.make_training_arguments(),
            "--seeds",
            *[str(seed) for seed in self.seeds],
        ]
        if parallel_count is not None:
            command.extend(["--parallel", str(parallel_count)])
        subprocess.run(command, check=False)

    def evaluate(self) -> None:
        """학습은 끝났고 평가 표가 없는 시드의 정책들을 한꺼번에 평가한다."""
        directories_without_policy = self.find_directories_without(NAME_OF_THE_POLICY_FILE)
        directories = []
        for directory in self.find_directories_without(EVALUATION_TABLE_NAME):
            if directory not in directories_without_policy:
                directories.append(directory)
        with ThreadPoolExecutor(max_workers=len(self.seeds)) as pool:
            for _ in pool.map(evaluate_saved_policy, directories):
                pass

    def print_result(self) -> None:
        mean_errors_cm = []
        for directory in self.seed_directories:
            if (directory / EVALUATION_TABLE_NAME).is_file():
                result = read_training_result(directory)
                mean_errors_cm.append(float(numpy.mean(result.final_errors_cm)))
        seed_count = len(self.seeds)
        if not mean_errors_cm:
            print(f"  결과: 시드 {seed_count}개 모두 학습을 끝내지 못함", flush=True)
            return
        pass_count = sum(1 for mean in mean_errors_cm if mean <= SUCCESS_THRESHOLD_CM)
        summary_line = (
            f"  결과: 판정(평균 {SUCCESS_THRESHOLD_CM:.1f} cm 이하)을 통과한 시드 {seed_count}개 가운데"
            f" {pass_count}개, 평균 오차 {format_median_and_range(mean_errors_cm, 2)} cm"
        )
        if len(mean_errors_cm) < seed_count:
            summary_line += f"(학습을 끝내지 못한 시드 {seed_count - len(mean_errors_cm)}개는 뺌)"
        print(summary_line, flush=True)


def evaluate_saved_policy(directory: Path) -> None:
    """정책 하나를 목표 300개로 평가하고 표와 그림을 저장한다. 화면에 출력할 글은 그 폴더의 파일로 보낸다."""
    command = [
        sys.executable,
        "-u",
        str(EVALUATION_SCRIPT),
        "--directory",
        str(directory),
        "--video-episodes",
        "0",
    ]
    with (directory / EVALUATION_SCREEN_FILE_NAME).open("w", encoding="utf-8") as screen_file:
        subprocess.run(command, stdout=screen_file, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    arguments = parse_arguments()
    step_count = arguments.steps
    if step_count is None:
        step_count = DEFAULT_TRAINING_STEPS[arguments.variant_kind]
    script = TRAINING_SCRIPTS[arguments.variant_kind]
    unfinished_variants = []
    variants = ALL_VARIANTS[arguments.variant_kind]
    for variant in variants:
        variant_trainings = VariantTrainings(script, variant, arguments.output, arguments.seeds)
        if not variant_trainings.is_finished():
            unfinished_variants.append(variant_trainings)
    print(
        f"[변형] {arguments.variant_kind}, {len(variants)}가지 가운데 {len(unfinished_variants)}가지가 남음"
        f"(변형마다 시드 {len(arguments.seeds)}개, {step_count:,}스텝)",
        flush=True,
    )
    for variant_number, variant_trainings in enumerate(unfinished_variants, start=1):
        print(
            f"[변형 {variant_number}/{len(unfinished_variants)}] {variant_trainings.variant.get_directory_name()}",
            flush=True,
        )
        start_time_s = time.monotonic()
        variant_trainings.train(step_count, arguments.parallel, arguments.print_interval_s)
        variant_trainings.evaluate()
        variant_trainings.print_result()
        print(f"  걸린 시간 {(time.monotonic() - start_time_s) / SECONDS_PER_MINUTE:.1f}분", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("멈췄습니다. 다시 실행하면 끝나지 않은 시드부터 이어서 합니다.")
        sys.exit(1)
