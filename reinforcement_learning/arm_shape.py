"""팔의 모양으로 계산하는 것: 손끝의 위치, 목표를 보내면 팔이 도달할 자세, 팔과 책상 사이의 틈, 팔의 두 부분 사이의
틈.

MuJoCo의 모델을 계산에만 쓴다. 시뮬레이션의 시간은 흐르지 않는다. 안전 장치와 정책을 실행하는 코드가 함께 쓴다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy
from so101_reach_environment import WORLD_BODY_ID, build_the_model_of_the_reach_environment
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAMES_OF_THE_ARM_JOINTS

DESK_NAME = "desk"
MAX_RESTING_POSE_ITERATIONS = 3
NUMBER_OF_POSITION_VALUES = 3
# 틈을 확인하는 거리(m). 한 스텝에 손끝은 보통 1~2cm 움직인다.
MAX_CHECKED_GAP_M = 0.03


@dataclass(frozen=True)
class Gap:
    """팔과 책상, 또는 팔의 두 부분 사이의 틈 하나. 파고들었으면 distance가 0보다 작다."""

    between: tuple[str, str]
    distance: float
    # 관절마다, 1rad를 회전시키면 틈이 몇 m 바뀌는지.
    slopes: numpy.ndarray


class ArmShape:
    """관절 6개의 각도나 목표를 받아 계산한다. stiffness는 실제 팔의 기록에서 찾은 버티는 힘(강성, N·m/rad)이다."""

    def __init__(self, max_checked_gap_m: float, stiffness: Sequence[float]) -> None:
        self.model = build_the_model_of_the_reach_environment()
        # 여유(margin)를 주면 MuJoCo가 닿기 전부터 두 물체 사이의 거리를 알려 준다. 도형의 여유만 바꾸면 안 된다.
        # MuJoCo는 몸체의 여유로 멀리 있는 쌍을 먼저 제외하는데, 이 값은 모델을 만들 때 정해지고 자동으로 바뀌지
        # 않는다.
        self.model.geom_margin[:] = max_checked_gap_m
        self.model.body_margin[:] = max_checked_gap_m
        self.widest_gap = max_checked_gap_m
        self.stiffness = numpy.asarray(stiffness)
        self.data = mujoco.MjData(self.model)
        self.addresses_of_the_angles = [int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.joint_velocity_addresses = [int(self.model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]

    def set_pose(self, angles: numpy.ndarray) -> None:
        self.data.qpos[self.addresses_of_the_angles] = angles
        mujoco.mj_forward(self.model, self.data)

    def compute_gripper_position(self, angles: numpy.ndarray) -> numpy.ndarray:
        self.set_pose(angles)
        return self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()

    def compute_resting_angles(self, targets: numpy.ndarray) -> numpy.ndarray:
        """이 목표를 보내고 기다리면 팔이 도달할 각도.

        팔은 무게 때문에 목표보다 조금 처진 자세로 멈춘다. 모터가 버티는 힘(강성 x 각도의 차이)과 무게가 같아지는
        자세다.
        """
        angles = targets
        for _ in range(MAX_RESTING_POSE_ITERATIONS):
            self.set_pose(angles)
            angles = targets - self.data.qfrc_bias[self.joint_velocity_addresses] / self.stiffness
        return angles

    def compute_holding_targets(self, angles: numpy.ndarray) -> numpy.ndarray:
        """팔이 이 각도에 그대로 서 있게 하는 목표. 무게 때문에 처질 만큼을 미리 더한 것이다."""
        self.set_pose(angles)
        return angles + self.data.qfrc_bias[self.joint_velocity_addresses] / self.stiffness

    def compute_gaps(self, angles: numpy.ndarray) -> list[Gap]:
        """이 자세에서 확인하는 거리보다 좁은 틈들. 도형의 쌍마다 하나씩이라서, 한 물체에서도 여러 개가 나온다."""
        self.set_pose(angles)
        return [self.compute_gap(self.data.contact[index]) for index in range(self.data.ncon)]

    def compute_gap(self, contact: mujoco.MjContact) -> Gap:
        """틈의 기울기: 관절을 하나씩 1rad/s로 회전시킬 때, 두 물체의 가장 가까운 점이 서로 멀어지는 속도를
        계산한다."""
        bodies = (int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2]))
        direction = contact.frame[:NUMBER_OF_POSITION_VALUES]
        moves = []
        for body in bodies:
            point_jacobian = numpy.zeros((NUMBER_OF_POSITION_VALUES, self.model.nv))
            mujoco.mj_jac(self.model, self.data, point_jacobian, None, contact.pos, body)
            moves.append(point_jacobian[:, self.joint_velocity_addresses])
        first, second = moves
        slopes = direction @ (second - first)
        return Gap((self.get_geom_label(bodies[0]), self.get_geom_label(bodies[1])), float(contact.dist), slopes)

    def get_geom_label(self, body: int) -> str:
        if body == WORLD_BODY_ID:
            return DESK_NAME
        return self.model.body(body).name

    def compute_min_gap(self, angles: numpy.ndarray) -> float:
        """이 자세에서 가장 좁은 틈(m). 모두 확인하는 거리보다 넓으면 그 거리를 돌려준다."""
        self.set_pose(angles)
        narrowest_gap_m = self.widest_gap
        for index in range(self.data.ncon):
            narrowest_gap_m = min(narrowest_gap_m, float(self.data.contact[index].dist))
        return narrowest_gap_m
