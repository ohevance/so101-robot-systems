"""ROS 2가 읽는 로봇의 설명 가운데 링크와 관절의 부분을 파일로 쓴다. 로봇 모델을 새로 받으면 다시 돌린다.

실행: PYTHONPATH=reinforcement_learning python teleop_eval/write_the_description_of_the_so101.py
"""

from pathlib import Path
from xml.etree import ElementTree

from description_of_the_so101 import description_of_the_arm
from so101_table_environment import build_the_model_of_the_environment

FILE_OF_THE_DESCRIPTION = (
    Path(__file__).resolve().parent / "ros2" / "so101_description" / "urdf" / "links_and_joints.urdf.xacro"
)
FIRST_LINES = """<?xml version="1.0"?>
<!-- 이 파일은 teleop_eval/write_the_description_of_the_so101.py가 쓴 것이다. 손으로 고치지 않는다.
     MuJoCo Menagerie의 robotstudio_so101(Apache License 2.0)에서 셈한 값이다. -->
"""


def text_of_the_description() -> str:
    robot = description_of_the_arm(build_the_model_of_the_environment())
    ElementTree.indent(robot, space="  ")
    return FIRST_LINES + ElementTree.tostring(robot, encoding="unicode") + "\n"


def main() -> None:
    FILE_OF_THE_DESCRIPTION.parent.mkdir(parents=True, exist_ok=True)
    FILE_OF_THE_DESCRIPTION.write_text(text_of_the_description(), encoding="utf-8")
    print(f"썼습니다: {FILE_OF_THE_DESCRIPTION}")


if __name__ == "__main__":
    main()
