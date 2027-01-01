"""그림을 내는 데 걸린 시간을 재는 프로그램(time_the_publishing.py)의 시험. ROS 2 안에서 돈다."""

import csv
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("rclpy")

PROGRAM = Path(__file__).resolve().parents[1] / "teleop_eval/ros2/so101_nodes/nodes/time_the_publishing.py"
LONGEST_START = 20.0
LONGEST_RUN = 40.0


def start_the_program(table: Path, seconds: float, seconds_to_wait: float) -> "subprocess.Popen[str]":
    settings = ["-p", f"seconds:={seconds}", "-p", f"table:={table}", "-p", f"seconds_to_wait:={seconds_to_wait}"]
    return subprocess.Popen(["python", str(PROGRAM), "--ros-args", *settings], stdout=subprocess.PIPE, text=True)


def number_of_the_process_that_publishes(program: int) -> int:
    children = Path(f"/proc/{program}/task/{program}/children").read_text(encoding="utf-8").split()
    for child in children:
        if "publish_pictures" in Path(f"/proc/{child}/cmdline").read_text(encoding="utf-8"):
            return int(child)
    raise AssertionError("그림을 내는 프로세스가 없다")


def wait_for_rows(table: Path) -> None:
    deadline = time.monotonic() + LONGEST_START
    while time.monotonic() < deadline:
        if table.exists() and len(table.read_text(encoding="utf-8").splitlines()) > 10:
            return
        time.sleep(0.05)
    raise AssertionError("표에 줄이 생기지 않는다")


def test_every_picture_has_its_time(tmp_path: Path) -> None:
    table = tmp_path / "publishing.csv"
    program = start_the_program(table, seconds=2.0, seconds_to_wait=10.0)
    printed, _ = program.communicate(timeout=LONGEST_RUN)
    with table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    # 그림 셋을 1초에 30번씩 2초 동안 낸다. 바쁜 PC에서는 조금 적을 수 있다.
    assert 90 <= len(rows) <= 183
    assert "껐다" not in printed


def test_ends_even_when_a_publish_never_comes_back(tmp_path: Path) -> None:
    table = tmp_path / "publishing.csv"
    program = start_the_program(table, seconds=20.0, seconds_to_wait=2.0)
    wait_for_rows(table)
    os.kill(number_of_the_process_that_publishes(program.pid), signal.SIGSTOP)
    printed, _ = program.communicate(timeout=LONGEST_RUN)
    [longest_ms] = re.findall(r"가장 긴 것 (\d+)ms", printed)
    assert 2000 <= int(longest_ms) <= 3000
    assert "돌아오지 않아 노드를 껐다" in printed
