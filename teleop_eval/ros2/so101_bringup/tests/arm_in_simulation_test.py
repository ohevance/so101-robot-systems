"""드라이버, 제어기, 정책, 감독, 시뮬레이션을 모두 켜고 함께 도는지 본다.

  1. 행동 트리가 블록 셋을 하나씩 상자에 넣는다. 둘 이상 넣어야 한다. 성공률을 재는 시험이 아니라 이음새를 보는
     시험이다. 한 번의 성공률이 70%밖에 안 되는 느린 PC에서도, 세 번씩 해서 둘을 못 넣을 확률은 0.2%다.
  2. 정책이 갑자기 죽거나 케이블이 빠지면 팔이 멈추고, 저절로 되살아난다.

실행: colcon test --packages-select so101_bringup, 또는 launch_test <이 파일>
"""

import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import launch
import launch_testing.actions
from faults_on_the_running_arm import LONGEST_TIME_TO_STOP_THE_COMMAND_MS
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from outcomes_of_the_blocks import read_the_outcomes
from places_for_the_blocks import places_for, write_the_places

REPOSITORY = Path(__file__).resolve().parents[4]
FILE_OF_THE_POLICY = REPOSITORY / "results" / "2026-12-29" / "pick_student" / "students" / "both_seed_1" / "student.pt"
BLOCKS = 3
LEAST_BLOCKS_IN_THE_BOX = 2
LONGEST_SECONDS_OF_A_TEST = 400


def generate_test_description() -> launch.LaunchDescription:
    arm = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("so101_bringup"), "launch", "arm.launch.py"])
        ),
        launch_arguments={"policy": str(FILE_OF_THE_POLICY), "port": f"/tmp/so101_test_{os.getpid()}"}.items(),
    )
    return launch.LaunchDescription([arm, launch_testing.actions.ReadyToTest()])


class TestTheArmInSimulation(unittest.TestCase):
    """이름의 차례대로 돈다."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def screen_of(self, package: str, program: str, parameters: dict[str, object]) -> str:
        """프로그램을 끝까지 돌리고, 화면에 낸 글을 돌려준다."""
        command = ["ros2", "run", package, program, "--ros-args"]
        for name, value in parameters.items():
            command += ["-p", f"{name}:={value}"]
        finished = subprocess.run(
            command, capture_output=True, text=True, timeout=LONGEST_SECONDS_OF_A_TEST, check=False
        )
        screen = finished.stdout + finished.stderr
        self.assertEqual(finished.returncode, 0, screen)
        return screen

    def test_1_the_blocks_go_into_the_box(self) -> None:
        places = self.folder / "places.csv"
        table = self.folder / "blocks.csv"
        write_the_places(places, places_for(BLOCKS))
        screen = self.screen_of(
            "so101_task", "put_the_blocks_into_the_box", {"blocks": BLOCKS, "places": places, "table": table}
        )
        print(screen)
        outcomes = read_the_outcomes(table)
        self.assertEqual(len(outcomes), BLOCKS, screen)
        in_the_box = sum(outcome.is_in_the_box for outcome in outcomes)
        self.assertGreaterEqual(in_the_box, LEAST_BLOCKS_IN_THE_BOX, screen)

    def test_2_the_arm_stops_at_a_fault_and_comes_back(self) -> None:
        screen = self.screen_of(
            "so101_nodes",
            "try_the_faults.py",
            {"times": 1, "faults": "[policy_dies,cable_is_pulled]", "folder": self.folder},
        )
        print(screen)
        with (self.folder / "faults.csv").open(encoding="utf-8", newline="") as file:
            faults = list(csv.DictReader(file))
        self.assertEqual([fault["fault"] for fault in faults], ["policy_dies", "cable_is_pulled"], screen)
        for fault in faults:
            self.assertLessEqual(
                float(fault["time_to_stop_the_command_ms"]), LONGEST_TIME_TO_STOP_THE_COMMAND_MS, screen
            )
            self.assertNotEqual(fault["time_to_be_ready_s"], "", screen)
