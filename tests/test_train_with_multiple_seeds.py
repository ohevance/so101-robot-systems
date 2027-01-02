"""시드를 바꿔 여러 번 학습하는 스크립트(reinforcement_learning/train_with_multiple_seeds.py)의 테스트.

학습 스크립트 대신, 표와 정책 파일을 바로 쓰고 끝나는 작은 스크립트를 실행한다.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import train_with_multiple_seeds

TEST_STEPS = 60
TEST_TRAINING_DURATION_S = 0.3
FAKE_TRAINING_SCRIPT = f"""
import argparse
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path)
parser.add_argument("--steps", type=int)
parser.add_argument("--seed", type=int)
parser.add_argument("--setting", action="append", default=[])
parser.add_argument("--task", action="append", default=[])
arguments = parser.parse_args()
if arguments.seed == 13:
    print("this seed fails")
    sys.exit(3)
with (arguments.output / "training_log.csv").open("w", encoding="utf-8") as file:
    file.write("row,environment_steps,elapsed_s\\n")
    for row in range(1, 7):
        file.write(f"{{row}},{{row * 10}},{{row * 0.5}}\\n")
time.sleep({TEST_TRAINING_DURATION_S})
(arguments.output / "changes.txt").write_text(" ".join(arguments.setting + arguments.task), encoding="utf-8")
(arguments.output / "policy.pt").write_text(f"seed {{arguments.seed}}", encoding="utf-8")
print("done")
"""


@pytest.fixture
def write_test_script(tmp_path: Path) -> Path:
    script = tmp_path / "small_training.py"
    script.write_text(FAKE_TRAINING_SCRIPT, encoding="utf-8")
    return script


def run_tool(
    script: Path, output: Path, seeds: list[int], parallel_count: int, extra_arguments: list[str] | None = None
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-u",
        train_with_multiple_seeds.__file__,
        "--script",
        str(script),
        "--output",
        str(output),
        "--steps",
        str(TEST_STEPS),
        "--parallel",
        str(parallel_count),
        "--print-interval-s",
        "0.5",
        "--seeds",
        *[str(seed) for seed in seeds],
    ]
    if extra_arguments is not None:
        command.extend(extra_arguments)
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)


def test_every_seed_has_its_own_directory(write_test_script: Path, tmp_path: Path) -> None:
    result = run_tool(write_test_script, tmp_path / "output", [1, 2, 3], parallel_count=2)
    assert result.returncode == 0
    for seed in (1, 2, 3):
        directory = tmp_path / "output" / f"seed_{seed}"
        assert (directory / "policy.pt").read_text(encoding="utf-8") == f"seed {seed}"
        assert (directory / "training_screen.txt").read_text(encoding="utf-8") == "done\n"


def test_seed_with_saved_policy_is_not_trained_again(write_test_script: Path, tmp_path: Path) -> None:
    finished_seed_directory = tmp_path / "output" / "seed_1"
    finished_seed_directory.mkdir(parents=True)
    (finished_seed_directory / "policy.pt").write_text("from an earlier run", encoding="utf-8")
    result = run_tool(write_test_script, tmp_path / "output", [1, 2], parallel_count=2)
    assert result.returncode == 0
    assert "시드 1: 이미 학습한 결과가 있음" in result.stdout
    assert (finished_seed_directory / "policy.pt").read_text(encoding="utf-8") == "from an earlier run"
    assert (tmp_path / "output" / "seed_2" / "policy.pt").is_file()


def test_failed_training_is_reported_and_others_continue(write_test_script: Path, tmp_path: Path) -> None:
    result = run_tool(write_test_script, tmp_path / "output", [13, 2], parallel_count=1)
    assert result.returncode == 1
    assert "시드 13이 학습을 끝내지 못했습니다: this seed fails" in result.stdout
    assert (tmp_path / "output" / "seed_2" / "policy.pt").is_file()


def test_setting_changes_reach_every_seed(write_test_script: Path, tmp_path: Path) -> None:
    arguments = ["--setting", "discount=0.9", "--setting", "clip_range=0.1", "--task", "nearness_weight=0"]
    result = run_tool(write_test_script, tmp_path / "output", [1, 2], parallel_count=2, extra_arguments=arguments)
    assert result.returncode == 0
    for seed in (1, 2):
        change_file = tmp_path / "output" / f"seed_{seed}" / "changes.txt"
        assert change_file.read_text(encoding="utf-8") == "discount=0.9 clip_range=0.1 nearness_weight=0"


def test_parallel_count_respects_cores_memory_and_seeds() -> None:
    assert train_with_multiple_seeds.choose_parallel_training_count(5, cores=12, megabytes=11_000) == 5
    assert train_with_multiple_seeds.choose_parallel_training_count(5, cores=6, megabytes=11_000) == 4
    assert train_with_multiple_seeds.choose_parallel_training_count(5, cores=12, megabytes=5_500) == 3
    assert train_with_multiple_seeds.choose_parallel_training_count(5, cores=2, megabytes=800) == 1


def test_progress_is_read_from_training_log(write_test_script: Path, tmp_path: Path) -> None:
    directory = tmp_path / "seed_1"
    training = train_with_multiple_seeds.SeedTraining(
        write_test_script, directory, step_count=120, seed=1, extra_arguments=[]
    )
    assert training.read_progress().completed_steps == 0
    training.start()
    training.process.wait(timeout=30)
    progress = training.read_progress()
    assert progress.completed_steps == TEST_STEPS
    # 표는 10스텝에 0.5초의 속도다. 남은 60스텝은 3초, 즉 0.05분이다.
    assert progress.remaining_minutes == pytest.approx(0.05)
