"""팔의 모양으로 셈하는 것: 손끝의 자리, 목표를 주면 팔이 가서 설 자세, 팔과 책상 사이와 팔의 두 부분 사이의 틈.

MuJoCo의 모델을 계산에만 쓴다. 시간은 흐르지 않는다. 안전 장치와 정책을 돌리는 코드가 함께 쓴다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy
from so101_reach_environment import INDEX_OF_THE_WORLD_BODY, build_the_model_of_the_reach_environment
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAMES_OF_THE_ARM_JOINTS

NAME_OF_THE_DESK = "desk"
ROUNDS_TO_FIND_THE_RESTING_ANGLES = 3
NUMBER_OF_POSITION_VALUES = 3
# 틈을 살피는 거리(m). 한 스텝에 손끝이 움직이는 것은 보통 1~2cm다.
WIDEST_GAP_TO_LOOK_AT_IN_METERS = 0.03


@dataclass(frozen=True)
class Gap:
    """팔과 책상, 또는 팔의 두 부분 사이의 틈 하나. 파고들었으면 distance가 0보다 작다."""

    between: tuple[str, str]
    distance: float
    # 관절마다, 1rad를 돌리면 틈이 몇 m 바뀌는가.
    slopes: numpy.ndarray


class ShapeOfTheArm:
    """관절 여섯의 각도나 목표를 받아 셈한다. stiffness는 실제 팔의 기록에서 찾은 버티는 힘(강성, N·m/rad)이다."""

    def __init__(self, widest_gap_that_is_looked_at: float, stiffness: Sequence[float]) -> None:
        self.model = build_the_model_of_the_reach_environment()
        # 여유(margin)를 주면 MuJoCo가 닿기 전부터 두 물체 사이의 거리를 알려 준다. 모양 조각의 여유만 바꾸면 안 된다.
        # MuJoCo는 몸체의 여유로 먼 짝을 먼저 걸러 내는데, 그 값은 모델을 만들 때 정해져 저절로 따라 바뀌지 않는다.
        self.model.geom_margin[:] = widest_gap_that_is_looked_at
        self.model.body_margin[:] = widest_gap_that_is_looked_at
        self.widest_gap = widest_gap_that_is_looked_at
        self.stiffness = numpy.asarray(stiffness)
        self.data = mujoco.MjData(self.model)
        self.addresses_of_the_angles = [int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_speeds = [int(self.model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]

    def take_the_pose(self, angles: numpy.ndarray) -> None:
        self.data.qpos[self.addresses_of_the_angles] = angles
        mujoco.mj_forward(self.model, self.data)

    def position_of_the_gripper(self, angles: numpy.ndarray) -> numpy.ndarray:
        self.take_the_pose(angles)
        return self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()

    def resting_angles(self, targets: numpy.ndarray) -> numpy.ndarray:
        """이 목표를 주고 기다리면 팔이 설 각도.

        팔은 무게 때문에 목표보다 조금 처져서 선다. 모터가 버티는 힘(강성 x 벌어진 각도)과 무게가 같아지는 곳이다.
        """
        angles = targets
        for _ in range(ROUNDS_TO_FIND_THE_RESTING_ANGLES):
            self.take_the_pose(angles)
            angles = targets - self.data.qfrc_bias[self.addresses_of_the_speeds] / self.stiffness
        return angles

    def targets_that_hold(self, angles: numpy.ndarray) -> numpy.ndarray:
        """팔이 이 각도에 그대로 서 있게 하는 목표. 무게로 처질 만큼을 미리 더한 것이다."""
        self.take_the_pose(angles)
        return angles + self.data.qfrc_bias[self.addresses_of_the_speeds] / self.stiffness

    def gaps_at(self, angles: numpy.ndarray) -> list[Gap]:
        """이 자세에서 살피는 거리보다 좁은 틈들. 모양 조각의 짝마다 하나씩이라, 한 물체에서도 여러 개가 나온다."""
        self.take_the_pose(angles)
        return [self.gap_of(self.data.contact[index]) for index in range(self.data.ncon)]

    def gap_of(self, contact: mujoco.MjContact) -> Gap:
        """틈의 기울기: 두 물체의 가장 가까운 점이 서로 멀어지는 빠르기를, 관절 하나하나가 1rad/s로 돌 때마다 셈한다."""
        bodies = (int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2]))
        direction_from_the_first_to_the_second = contact.frame[:NUMBER_OF_POSITION_VALUES]
        moves = []
        for body in bodies:
            move_of_the_point = numpy.zeros((NUMBER_OF_POSITION_VALUES, self.model.nv))
            mujoco.mj_jac(self.model, self.data, move_of_the_point, None, contact.pos, body)
            moves.append(move_of_the_point[:, self.addresses_of_the_speeds])
        first, second = moves
        slopes = direction_from_the_first_to_the_second @ (second - first)
        return Gap((self.name_of(bodies[0]), self.name_of(bodies[1])), float(contact.dist), slopes)

    def name_of(self, body: int) -> str:
        if body == INDEX_OF_THE_WORLD_BODY:
            return NAME_OF_THE_DESK
        return self.model.body(body).name

    def smallest_gap_at(self, angles: numpy.ndarray) -> float:
        """이 자세에서 가장 좁은 틈(m). 살피는 거리보다 모두 넓으면 그 거리를 돌려준다."""
        self.take_the_pose(angles)
        smallest = self.widest_gap
        for index in range(self.data.ncon):
            smallest = min(smallest, float(self.data.contact[index].dist))
        return smallest
