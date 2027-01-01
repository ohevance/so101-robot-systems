#!/usr/bin/env python3
"""블록 몇 개마다 한 번, 정책이 첫 시도를 하는 도중에 고장을 내는 노드. 행동 트리가 이어서 해내는지 볼 때 함께 켠다.

고장의 종류는 차례로 바꾼다. 감독은 1분에 다섯 번보다 많이 고장 나면 멈추고 사람을 부르므로, 블록마다 내지는 않는다.

실행: ros2 run so101_nodes break_something_now_and_then.py --ros-args -p folder:=/결과를/둘/폴더
폴더에 broken.csv(고장을 낸 블록, 고장, 낸 때)를 남긴다. 세 블록에 한 번만 내려면 -p blocks_for_each_fault:=3을 더한다.
Ctrl+C로 끝낸다.
"""

import csv
import random
import sys
from pathlib import Path

import rclpy
from node_that_asks_others import NodeThatAsksOthers, WorkCannotGoOnError
from rclpy.executors import ExternalShutdownException
from so101_interfaces.msg import TaskProgress
from ways_to_break_the_arm import EARLIEST_FAULT_SECONDS, FAULTS, LATEST_FAULT_SECONDS, BreakerOfTheArm

NAME_OF_THE_LEAF_THAT_DRIVES = "PolicyPutsTheBlockIntoTheBox"
MESSAGES_KEPT = 10
SECONDS_BETWEEN_TWO_LOOKS = 1.0
SEED = 20261230


class WatcherOfTheTask(NodeThatAsksOthers):
    def __init__(self) -> None:
        super().__init__("break_something_now_and_then")
        self.folder = Path(self.declare_parameter("folder", "/tmp/so101_task").value)
        self.faults = list(self.declare_parameter("faults", list(FAULTS)).value)
        self.blocks_for_each_fault = int(self.declare_parameter("blocks_for_each_fault", 2).value)
        self._block_to_break: int | None = None
        self.create_subscription(TaskProgress, "/task_of_the_arm/progress", self._look_at, MESSAGES_KEPT)

    def next_block_to_break(self) -> int:
        """고장을 낼 블록의 첫 시도가 시작될 때까지 기다린다."""
        self._block_to_break = None
        while not self.listen_until(self._it_is_time, SECONDS_BETWEEN_TWO_LOOKS):
            pass
        return self._block_to_break

    def _look_at(self, progress: TaskProgress) -> None:
        is_the_first_attempt = progress.leaf == NAME_OF_THE_LEAF_THAT_DRIVES and progress.attempt == 1
        if is_the_first_attempt and progress.block % self.blocks_for_each_fault == 0:
            self._block_to_break = progress.block

    def _it_is_time(self) -> bool:
        return self._block_to_break is not None


def main() -> int:
    rclpy.init()
    watcher = WatcherOfTheTask()
    watcher.folder.mkdir(parents=True, exist_ok=True)
    breaker = BreakerOfTheArm(watcher)
    dice = random.Random(SEED)
    faults_made = 0
    try:
        with (watcher.folder / "broken.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["block", "fault", "seconds_after_the_policy_woke"])
            while True:
                block = watcher.next_block_to_break()
                name = watcher.faults[faults_made % len(watcher.faults)]
                seconds = dice.uniform(EARLIEST_FAULT_SECONDS, LATEST_FAULT_SECONDS)
                watcher.listen_for(seconds)
                breaker.make_it_happen(FAULTS[name])
                faults_made += 1
                writer.writerow([block, name, round(seconds, 3)])
                file.flush()
                print(f"블록 {block}: {FAULTS[name].name}", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except WorkCannotGoOnError as failure:
        print(f"멈춤: {failure}", file=sys.stderr)
        return 1
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
