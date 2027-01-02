"""G1의 동작으로 바꾼 결과가 학습에 쓸 만한지 측정한다.

네 가지를 측정한다. 바닥을 딛고 있는 발이 미끄러지는지, 발이 바닥을 뚫고 내려가는지, 팔다리의 방향이 사람과 같은지,
관절이 너무 빨리 움직이지 않는지다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from footstep_retargeting import Footsteps
from g1_retargeting_solver import (
    AXIS_COUNT,
    BASE_POSE_SIZE,
    LIMB_TARGETS,
    SIDES,
    G1RetargetingSolver,
)

CENTIMETERS_PER_METER = 100.0

# 학습하기 전에 정한 기준이다. 관절 속도의 20rad/s는 이 로봇의 모터 가운데 가장 느린 무릎 모터의 최고 속도다.
MAX_STANCE_SLIP_CMPS = 5.0
MIN_SOLE_HEIGHT_CM = -2.0
MAX_LIMB_ANGLE_ERROR_DEG = 5.0
MAX_JOINT_SPEED_RADPS = 20.0


@dataclass(frozen=True)
class RetargetedMotionQuality:
    """동작 하나를 측정한 값."""

    duration_s: float
    stance_slip_cmps: float
    min_sole_height_cm: float
    limb_angle_error_deg: float
    max_joint_speed_radps: float

    @property
    def meets_criteria(self) -> bool:
        """기준 네 가지를 모두 통과하는가."""
        return (
            self.stance_slip_cmps <= MAX_STANCE_SLIP_CMPS
            and self.min_sole_height_cm >= MIN_SOLE_HEIGHT_CM
            and self.limb_angle_error_deg <= MAX_LIMB_ANGLE_ERROR_DEG
            and self.max_joint_speed_radps <= MAX_JOINT_SPEED_RADPS
        )


class G1SoleGeometry:
    """발바닥에서 가장 낮은 점의 높이를 계산한다. 발바닥은 충돌 계산용 캡슐 7개로 되어 있다."""

    def __init__(self, solver: G1RetargetingSolver) -> None:
        self.model = solver.model
        self.data = mujoco.MjData(solver.model)
        self.sole_capsule_ids = []
        for side in SIDES:
            capsule_ids = []
            for geom_id in range(self.model.ngeom):
                if self.model.geom(geom_id).name.startswith(f"{side}_foot"):
                    capsule_ids.append(geom_id)
            self.sole_capsule_ids.append(capsule_ids)

    def compute_min_heights_m(self, poses: numpy.ndarray) -> numpy.ndarray:
        """프레임마다 두 발의 가장 낮은 점의 높이를 계산한다. 배열은 [프레임, 왼쪽/오른쪽]이다."""
        heights_m = numpy.zeros((len(poses), len(SIDES)))
        for frame, pose in enumerate(poses):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            for side, capsule_ids in enumerate(self.sole_capsule_ids):
                heights_m[frame, side] = self.compute_min_height_m(capsule_ids)
        return heights_m

    def compute_min_height_m(self, capsule_ids: list[int]) -> float:
        center_heights_m = self.data.geom_xpos[capsule_ids, 2]
        capsule_rotations = self.data.geom_xmat[capsule_ids].reshape(-1, AXIS_COUNT, AXIS_COUNT)
        radii_m = self.model.geom_size[capsule_ids, 0]
        half_extents_m = numpy.abs(capsule_rotations[:, 2, 2]) * self.model.geom_size[capsule_ids, 1]
        return float(numpy.min(center_heights_m - half_extents_m - radii_m))


def compute_foot_positions_m(solver: G1RetargetingSolver, poses: numpy.ndarray) -> numpy.ndarray:
    """발목의 위치를 계산한다. 배열은 [프레임, 왼쪽/오른쪽, 3]이다."""
    data = mujoco.MjData(solver.model)
    foot_positions_m = numpy.zeros((len(poses), len(SIDES), AXIS_COUNT))
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(solver.model, data)
        foot_positions_m[frame] = data.xpos[solver.foot_body_ids]
    return foot_positions_m


def compute_limb_angle_errors_deg(
    solver: G1RetargetingSolver, poses: numpy.ndarray, directions: numpy.ndarray
) -> numpy.ndarray:
    """사람과 로봇의 팔다리 방향의 차이를 계산한다. 배열은 [프레임, 뼈]이다."""
    data = mujoco.MjData(solver.model)
    angle_errors_deg = numpy.zeros((len(poses), len(LIMB_TARGETS)))
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(solver.model, data)
        robot_directions = data.xpos[solver.limb_end_body_ids] - data.xpos[solver.limb_start_body_ids]
        robot_directions /= numpy.linalg.norm(robot_directions, axis=1, keepdims=True)
        cosines = numpy.clip(numpy.sum(robot_directions * directions[frame], axis=1), -1.0, 1.0)
        angle_errors_deg[frame] = numpy.degrees(numpy.arccos(cosines))
    return angle_errors_deg


def measure_retargeted_motion(
    solver: G1RetargetingSolver,
    poses: numpy.ndarray,
    footsteps: Footsteps,
    directions: numpy.ndarray,
    frame_period_s: float,
) -> RetargetedMotionQuality:
    """G1의 동작으로 바꾼 결과 하나를 측정한다."""
    foot_positions_m = compute_foot_positions_m(solver, poses)
    foot_speeds_mps = numpy.linalg.norm(numpy.gradient(foot_positions_m, frame_period_s, axis=0)[:, :, :2], axis=2)
    sole_heights_m = G1SoleGeometry(solver).compute_min_heights_m(poses)
    joint_angles_rad = poses[:, BASE_POSE_SIZE:]
    joint_speeds_radps = numpy.abs(numpy.gradient(joint_angles_rad, frame_period_s, axis=0))
    return RetargetedMotionQuality(
        duration_s=len(poses) * frame_period_s,
        stance_slip_cmps=CENTIMETERS_PER_METER * float(numpy.median(foot_speeds_mps[footsteps.is_stance])),
        min_sole_height_cm=CENTIMETERS_PER_METER * float(numpy.min(sole_heights_m)),
        limb_angle_error_deg=float(numpy.mean(compute_limb_angle_errors_deg(solver, poses, directions))),
        max_joint_speed_radps=float(numpy.max(joint_speeds_radps)),
    )
