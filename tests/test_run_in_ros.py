"""ROS 2 안에서 명령을 돌리는 스크립트(teleop_eval/ros2/run.sh)가 바깥 셸의 Python과 ROS를 가지고 들어가지 않는지 본다.

ROS 2는 설치하지 않는다. 환경에 들어가는 프로그램(micromamba)의 자리에, 받은 환경 변수를 그대로 찍는 대역을 둔다.
"""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "teleop_eval" / "ros2" / "run.sh"
STAND_IN = "#!/usr/bin/env bash\nexec env\n"
VARIABLES_OF_ANOTHER_ENVIRONMENT = (
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "PYTHONHOME",
    "AMENT_PREFIX_PATH",
    "CMAKE_PREFIX_PATH",
    "COLCON_PREFIX_PATH",
    "LD_LIBRARY_PATH",
)


def environment_inside(folder: Path, given: dict[str, str]) -> dict[str, str]:
    """run.sh로 들어간 안쪽의 환경 변수들."""
    stand_in = folder / "micromamba"
    stand_in.write_text(STAND_IN, encoding="utf-8")
    stand_in.chmod(0o755)
    outside = {"PATH": os.environ["PATH"], "HOME": str(folder), "SO101_ROS2_FOLDER": str(folder), **given}
    finished = subprocess.run(
        ["bash", str(SCRIPT), "ros2", "topic", "list"], env=outside, capture_output=True, text=True, check=True
    )
    inside = {}
    for line in finished.stdout.splitlines():
        name, _, value = line.partition("=")
        inside[name] = value
    return inside


@pytest.mark.parametrize("name", VARIABLES_OF_ANOTHER_ENVIRONMENT)
def test_another_environment_does_not_come_along(tmp_path: Path, name: str) -> None:
    # 가상 환경이 켜진 터미널에서 빌드하면 CMake가 그쪽의 Python을 골라 메시지의 코드가 컴파일되지 않았다.
    # 시스템에 설치한 ROS가 적용된 터미널에서는 두 ROS의 라이브러리가 섞인다.
    assert name not in environment_inside(tmp_path, {name: "/somewhere/else"})


def test_the_middleware_and_the_range_are_given(tmp_path: Path) -> None:
    inside = environment_inside(tmp_path, {})
    assert inside["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert inside["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"


def test_another_middleware_may_be_chosen(tmp_path: Path) -> None:
    inside = environment_inside(tmp_path, {"RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"})
    assert inside["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
