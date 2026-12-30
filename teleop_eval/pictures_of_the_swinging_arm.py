"""시뮬레이션의 위쪽 카메라가 1초에 30장씩 찍은 장면을 만든다. 팔은 좌우로 빠르게 흔든다.

장면을 다른 프로세스로 넘기는 실험(read_pictures_with_and_without_borrowing.py)이 카메라의 장면으로 쓴다. 넘기는 때가
그리는 시간에 흔들리지 않게, 미리 그려 배열 하나로 돌려준다. 관절의 각도를 정해 놓고 그리므로 힘은 계산하지 않는다.
"""

from __future__ import annotations

import math

import mujoco
import numpy
from numpy.typing import NDArray
from so101_table_scene import NAME_OF_THE_TOP_CAMERA, build_the_table_scene

PICTURES_PER_SECOND = 30
NUMBER_OF_COLORS = 3
# 받침 관절을 좌우로 45도씩, 1.6초에 한 번 오간다. 가장 빠를 때 1초에 177도다.
LARGEST_ANGLE_OF_THE_SWING_RAD = math.radians(45.0)
SECONDS_OF_A_SWING = 1.6
JOINT_THAT_SWINGS = "shoulder_pan"
# 위에서 팔이 길게 보이는 자세(rad).
ANGLES_OF_THE_OTHER_JOINTS_RAD = {
    "shoulder_lift": 0.6,
    "elbow_flex": -0.6,
    "wrist_flex": 0.5,
    "wrist_roll": 0.0,
    "gripper": 0.8,
}


def angle_of_the_swing_rad(seconds: float) -> float:
    return LARGEST_ANGLE_OF_THE_SWING_RAD * math.sin(2.0 * math.pi * seconds / SECONDS_OF_A_SWING)


def pictures_of_the_swinging_arm(how_many: int, height: int, width: int) -> NDArray[numpy.uint8]:
    """(장면, 높이, 너비, 색) 배열. 장면 사이는 1/30초다."""
    model = build_the_table_scene()
    data = mujoco.MjData(model)
    for name, angle in ANGLES_OF_THE_OTHER_JOINTS_RAD.items():
        data.joint(name).qpos[0] = angle
    pictures = numpy.empty((how_many, height, width, NUMBER_OF_COLORS), dtype=numpy.uint8)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for number, picture in enumerate(pictures):
            data.joint(JOINT_THAT_SWINGS).qpos[0] = angle_of_the_swing_rad(number / PICTURES_PER_SECOND)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            renderer.update_scene(data, camera=NAME_OF_THE_TOP_CAMERA)
            renderer.render(out=picture)
    return pictures
