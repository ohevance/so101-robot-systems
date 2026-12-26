"""시드를 바꿔 여러 번 학습하는 도구(reinforcement_learning/train_with_several_seeds.py)의 테스트.

학습 스크립트 대신, 표와 정책 파일을 바로 써 놓고 끝나는 작은 스크립트를 돌린다.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import train_with_several_seeds

STEPS_OF_THE_TEST = 60
SECONDS_OF_THE_TEST_TRAINING = 0.3
SCRIPT_THAT_LEAVES_A_TABLE_AND_A_POLICY = f"""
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
    file.write("number_of_the_row,steps_done,seconds_since_the_start\\n")
    for number_of_the_row in range(1, 7):
        file.write(f"{{number_of_the_row}},{{number_of_the_row * 10}},{{number_of_the_row * 0.5}}\\n")
time.sleep({SECONDS_OF_THE_TEST_TRAINING})
(arguments.output / "changes.txt").write_text(" ".join(arguments.setting + arguments.task), encoding="utf-8")
(arguments.output / "policy.pt").write_text(f"seed {{arguments.seed}}", encoding="utf-8")
print("done")
"""


@pytest.fixture
def script_of_the_test(tmp_path: Path) -> Path:
    script = tmp_path / "small_training.py"
    script.write_text(SCRIPT_THAT_LEAVES_A_TABLE_AND_A_POLICY, encoding="utf-8")
    return script


def run_the_tool(
    script: Path, output: Path, seeds: list[int], number_at_once: int, more_arguments: list[str] | None = None
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-u",
        train_with_several_seeds.__file__,
        "--script",
        str(script),
        "--output",
        str(output),
        "--steps",
        str(STEPS_OF_THE_TEST),
        "--at-once",
        str(number_at_once),
        "--seconds-between-lines",
        "0.5",
        "--seeds",
        *[str(seed) for seed in seeds],
    ]
    if more_arguments is not None:
        command.extend(more_arguments)
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)


def test_every_seed_leaves_its_own_folder(script_of_the_test: Path, tmp_path: Path) -> None:
    result = run_the_tool(script_of_the_test, tmp_path / "output", [1, 2, 3], number_at_once=2)
    assert result.returncode == 0
    for seed in (1, 2, 3):
        folder = tmp_path / "output" / f"seed_{seed}"
        assert (folder / "policy.pt").read_text(encoding="utf-8") == f"seed {seed}"
        assert (folder / "training_screen.txt").read_text(encoding="utf-8") == "done\n"


def test_a_seed_that_has_a_policy_is_not_trained_again(script_of_the_test: Path, tmp_path: Path) -> None:
    folder_of_the_finished_seed = tmp_path / "output" / "seed_1"
    folder_of_the_finished_seed.mkdir(parents=True)
    (folder_of_the_finished_seed / "policy.pt").write_text("from an earlier run", encoding="utf-8")
    result = run_the_tool(script_of_the_test, tmp_path / "output", [1, 2], number_at_once=2)
    assert result.returncode == 0
    assert "시드 1: 이미 학습한 결과가 있음" in result.stdout
    assert (folder_of_the_finished_seed / "policy.pt").read_text(encoding="utf-8") == "from an earlier run"
    assert (tmp_path / "output" / "seed_2" / "policy.pt").is_file()


def test_a_training_that_fails_is_named_and_the_others_go_on(script_of_the_test: Path, tmp_path: Path) -> None:
    result = run_the_tool(script_of_the_test, tmp_path / "output", [13, 2], number_at_once=1)
    assert result.returncode == 1
    assert "시드 13이 끝까지 가지 못했습니다: this seed fails" in result.stdout
    assert (tmp_path / "output" / "seed_2" / "policy.pt").is_file()


def test_the_changes_reach_the_training_of_every_seed(script_of_the_test: Path, tmp_path: Path) -> None:
    arguments = ["--setting", "discount=0.9", "--setting", "clip_range=0.1", "--task", "weight_of_being_near=0"]
    result = run_the_tool(script_of_the_test, tmp_path / "output", [1, 2], number_at_once=2, more_arguments=arguments)
    assert result.returncode == 0
    for seed in (1, 2):
        file_of_the_changes = tmp_path / "output" / f"seed_{seed}" / "changes.txt"
        assert file_of_the_changes.read_text(encoding="utf-8") == "discount=0.9 clip_range=0.1 weight_of_being_near=0"


def test_the_number_at_once_respects_the_cores_the_memory_and_the_seeds() -> None:
    assert train_with_several_seeds.number_of_trainings_at_once(5, cores=12, megabytes=11_000) == 5
    assert train_with_several_seeds.number_of_trainings_at_once(5, cores=6, megabytes=11_000) == 4
    assert train_with_several_seeds.number_of_trainings_at_once(5, cores=12, megabytes=5_500) == 3
    assert train_with_several_seeds.number_of_trainings_at_once(5, cores=2, megabytes=800) == 1


def test_the_progress_is_read_from_the_table_of_the_training(script_of_the_test: Path, tmp_path: Path) -> None:
    folder = tmp_path / "seed_1"
    training = train_with_several_seeds.TrainingOfOneSeed(
        script_of_the_test, folder, steps=120, seed=1, more_arguments=[]
    )
    assert training.progress().steps_done == 0
    training.start()
    training.process.wait(timeout=30)
    progress = training.progress()
    assert progress.steps_done == STEPS_OF_THE_TEST
    # 표는 10스텝에 0.5초의 속도다. 남은 60스텝은 3초, 곧 0.05분이다.
    assert progress.minutes_left == pytest.approx(0.05)
