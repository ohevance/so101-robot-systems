"""사람의 동작을 휴머노이드 G1의 관절 각도로 바꾼다(모션 리타겟팅).

사람과 로봇은 뼈의 길이가 다르다. 그래서 사람의 관절 각도를 그대로 쓰지 않고, 프레임마다 아래의 목표를 가장 잘 맞추는
각도를 찾는다(역기구학, IK).
  - 두 발의 위치와 방향: 위치는 사람의 발 위치를 다리 길이의 비율로 줄인 것이다. 바닥을 딛고 있는 발은 미끄러지지
    않아야 한다.
  - 골반과 가슴의 방향.
  - 허벅지, 정강이, 위팔, 아래팔의 방향. 길이는 로봇의 것을 쓰고, 방향만 사람을 따른다.
  - 로봇의 몸끼리의 간격. 로봇은 사람보다 허벅지와 손이 커서, 방향만 따르면 내린 손이 허벅지와 겹친다.
가우스-뉴턴 방법으로 찾는다. 목표와의 차이를 줄이는 관절의 움직임을 야코비안으로 계산해서 조금씩 움직인다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from motion_capture_file import HumanMotion

AXIS_COUNT = 3
BASE_POSE_SIZE = 7
BASE_VELOCITY_SIZE = 6
SIDES = ("left", "right")


@dataclass(frozen=True)
class LimbTarget:
    """사람의 뼈 하나(두 관절 사이)와, 그 방향을 따를 로봇의 두 몸체."""

    human_start_joint: str
    human_end_joint: str
    robot_start_body: str
    robot_end_body: str
    weight: float


@dataclass(frozen=True)
class OrientationTarget:
    """방향을 그대로 따를 사람의 관절과 로봇의 몸체."""

    human_joint: str
    robot_body: str
    weight: float


LIMB_TARGETS = (
    LimbTarget("LeftUpLeg", "LeftLeg", "left_hip_roll_link", "left_knee_link", 1.0),
    LimbTarget("LeftLeg", "LeftFoot", "left_knee_link", "left_ankle_roll_link", 1.0),
    LimbTarget("RightUpLeg", "RightLeg", "right_hip_roll_link", "right_knee_link", 1.0),
    LimbTarget("RightLeg", "RightFoot", "right_knee_link", "right_ankle_roll_link", 1.0),
    LimbTarget("LeftArm", "LeftForeArm", "left_shoulder_roll_link", "left_elbow_link", 1.0),
    LimbTarget("LeftForeArm", "LeftHand", "left_elbow_link", "left_wrist_yaw_link", 1.0),
    LimbTarget("RightArm", "RightForeArm", "right_shoulder_roll_link", "right_elbow_link", 1.0),
    LimbTarget("RightForeArm", "RightHand", "right_elbow_link", "right_wrist_yaw_link", 1.0),
)
ORIENTATION_TARGETS = (
    OrientationTarget("Hips", "pelvis", 0.3),
    OrientationTarget("Spine1", "torso_link", 0.3),
    OrientationTarget("LeftFoot", "left_ankle_roll_link", 0.3),
    OrientationTarget("RightFoot", "right_ankle_roll_link", 0.3),
)
FOOT_POSITION_WEIGHT = 5.0
PELVIS_POSITION_WEIGHT = 0.5
GAP_WEIGHT = 5.0
MIN_GAP_M = 0.01
# 충돌 계산용 도형의 이름은 모두 이렇게 끝난다.
COLLISION_GEOM_SUFFIX = "_collision"
# 둘 다 약한 가중치다. 첫째는 손목처럼 사람의 동작이 정해 주지 않는 관절을 가운데에 두고, 둘째는 이전 프레임의
# 자세에서 크게 벗어나지 않게 한다.
REST_POSE_WEIGHT = 0.02
PREVIOUS_POSE_WEIGHT = 0.15
FIRST_FRAME_ITERATIONS = 200
ITERATIONS_PER_FRAME = 10
MAX_POSE_CHANGE_PER_ITERATION = 0.3
JOINT_LIMIT_MARGIN_RAD = 0.02


@dataclass(frozen=True)
class FrameTargets:
    """한 프레임에서 로봇이 맞출 목표. 방향은 회전 행렬이나 길이가 1인 벡터다."""

    pelvis_position_m: numpy.ndarray
    foot_positions_m: numpy.ndarray
    limb_directions: numpy.ndarray
    body_rotations: numpy.ndarray


def convert_rotation_to_vector(rotation: numpy.ndarray) -> numpy.ndarray:
    """회전 행렬을 '회전축 × 각도'의 벡터로 바꾼다."""
    quaternion = numpy.zeros(4)
    vector = numpy.zeros(AXIS_COUNT)
    mujoco.mju_mat2Quat(quaternion, rotation.ravel())
    mujoco.mju_quat2Vel(vector, quaternion, 1.0)
    return vector


class G1RetargetingSolver:
    """프레임의 목표를 하나씩 받아서, 이전 프레임의 자세에서 시작해 관절 각도를 찾는다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.enable_only_collision_geoms()
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = 0.0
        self.data.qpos[AXIS_COUNT] = 1.0
        mujoco.mj_kinematics(model, self.data)
        self.foot_body_ids = [model.body(f"{side}_ankle_roll_link").id for side in SIDES]
        self.pelvis_body_id = model.body("pelvis").id
        self.limb_start_body_ids = [model.body(limb.robot_start_body).id for limb in LIMB_TARGETS]
        self.limb_end_body_ids = [model.body(limb.robot_end_body).id for limb in LIMB_TARGETS]
        self.oriented_body_ids = [
            model.body(orientation_target.robot_body).id for orientation_target in ORIENTATION_TARGETS
        ]
        self.limb_lengths_m = numpy.linalg.norm(
            self.data.xpos[self.limb_end_body_ids] - self.data.xpos[self.limb_start_body_ids], axis=1
        )
        self.joint_lower_limits_rad = model.jnt_range[1:, 0] + JOINT_LIMIT_MARGIN_RAD
        self.joint_upper_limits_rad = model.jnt_range[1:, 1] - JOINT_LIMIT_MARGIN_RAD
        self.is_first_frame = True

    def enable_only_collision_geoms(self) -> None:
        """충돌 계산용 도형끼리의 간격이 MIN_GAP_M보다 좁아지면 MuJoCo의 접촉 목록에 나오게 한다."""
        for geom_id in range(self.model.ngeom):
            collides = int(self.model.geom(geom_id).name.endswith(COLLISION_GEOM_SUFFIX))
            self.model.geom_contype[geom_id] = collides
            self.model.geom_conaffinity[geom_id] = collides
            self.model.geom_margin[geom_id] = MIN_GAP_M

    def place_pelvis(self, position_m: numpy.ndarray, rotation: numpy.ndarray) -> None:
        """첫 프레임을 계산하기 전에, 골반을 주어진 위치와 방향에 놓는다."""
        self.data.qpos[:AXIS_COUNT] = position_m
        mujoco.mju_mat2Quat(self.data.qpos[AXIS_COUNT:BASE_POSE_SIZE], rotation.ravel())
        self.is_first_frame = True

    def solve_frame(self, targets: FrameTargets) -> numpy.ndarray:
        """목표에 가장 가까운 자세를 찾는다. 자세는 골반의 위치 3개, 골반의 방향 4개, 관절 각도 29개다."""
        if self.is_first_frame:
            self.solve_first_frame(targets)
        previous_joint_angles_rad = self.data.qpos[BASE_POSE_SIZE:].copy()
        for _ in range(ITERATIONS_PER_FRAME):
            self.run_gauss_newton_step(targets, previous_joint_angles_rad)
        return self.data.qpos.copy()

    def solve_first_frame(self, targets: FrameTargets) -> None:
        """첫 프레임에는 이전 프레임이 없다. 반복할 때마다 지금의 자세를 이전 자세로 써서, 처음에 선 자세 쪽으로
        끌리지 않게 한다."""
        for _ in range(FIRST_FRAME_ITERATIONS):
            self.run_gauss_newton_step(targets, self.data.qpos[BASE_POSE_SIZE:].copy())
        self.is_first_frame = False

    def run_gauss_newton_step(self, targets: FrameTargets, previous_joint_angles_rad: numpy.ndarray) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        errors, jacobians = self.compute_errors_and_jacobians(targets)
        joint_angles_rad = self.data.qpos[BASE_POSE_SIZE:]
        # 두 약한 가중치는 관절에만 쓴다. 골반의 위치와 방향은 발과 몸체의 목표가 정한다.
        regularization_gradient = numpy.zeros(self.model.nv)
        regularization_gradient[BASE_VELOCITY_SIZE:] = (
            PREVIOUS_POSE_WEIGHT**2 * (previous_joint_angles_rad - joint_angles_rad)
            - REST_POSE_WEIGHT**2 * joint_angles_rad
        )
        regularization = numpy.full(self.model.nv, PREVIOUS_POSE_WEIGHT**2 + REST_POSE_WEIGHT**2)
        pose_change = numpy.linalg.solve(
            jacobians.T @ jacobians + numpy.diag(regularization), jacobians.T @ errors + regularization_gradient
        )
        max_change = numpy.max(numpy.abs(pose_change))
        if max_change > MAX_POSE_CHANGE_PER_ITERATION:
            pose_change *= MAX_POSE_CHANGE_PER_ITERATION / max_change
        mujoco.mj_integratePos(self.model, self.data.qpos, pose_change, 1.0)
        joint_angles_rad = self.data.qpos[BASE_POSE_SIZE:]
        numpy.clip(joint_angles_rad, self.joint_lower_limits_rad, self.joint_upper_limits_rad, out=joint_angles_rad)

    def compute_errors_and_jacobians(self, targets: FrameTargets) -> tuple[numpy.ndarray, numpy.ndarray]:
        """목표와의 차이와, 관절을 움직이면 그 차이가 얼마나 변하는지(야코비안)를 가중치를 곱해서 모은다."""
        errors = []
        jacobians = []
        position_jacobian, _ = self.compute_body_jacobians(self.pelvis_body_id)
        errors.append(PELVIS_POSITION_WEIGHT * (targets.pelvis_position_m - self.data.xpos[self.pelvis_body_id]))
        jacobians.append(PELVIS_POSITION_WEIGHT * position_jacobian)
        for foot_body_id, foot_target_m in zip(self.foot_body_ids, targets.foot_positions_m, strict=True):
            position_jacobian, _ = self.compute_body_jacobians(foot_body_id)
            errors.append(FOOT_POSITION_WEIGHT * (foot_target_m - self.data.xpos[foot_body_id]))
            jacobians.append(FOOT_POSITION_WEIGHT * position_jacobian)
        for target_index, limb in enumerate(LIMB_TARGETS):
            start_body_id = self.limb_start_body_ids[target_index]
            end_body_id = self.limb_end_body_ids[target_index]
            target_vector_m = self.limb_lengths_m[target_index] * targets.limb_directions[target_index]
            start_jacobian, _ = self.compute_body_jacobians(start_body_id)
            end_jacobian, _ = self.compute_body_jacobians(end_body_id)
            errors.append(limb.weight * (target_vector_m - self.data.xpos[end_body_id] + self.data.xpos[start_body_id]))
            jacobians.append(limb.weight * (end_jacobian - start_jacobian))
        for target_index, orientation_target in enumerate(ORIENTATION_TARGETS):
            body_id = self.oriented_body_ids[target_index]
            _, rotation_jacobian = self.compute_body_jacobians(body_id)
            current_rotation = self.data.xmat[body_id].reshape(AXIS_COUNT, AXIS_COUNT)
            errors.append(
                orientation_target.weight
                * convert_rotation_to_vector(targets.body_rotations[target_index] @ current_rotation.T)
            )
            jacobians.append(orientation_target.weight * rotation_jacobian)
        for contact in self.data.contact:
            gap_error, gap_jacobian = self.compute_gap_error_and_jacobian(contact)
            errors.append(gap_error)
            jacobians.append(gap_jacobian)
        return numpy.concatenate(errors), numpy.concatenate(jacobians)

    def compute_gap_error_and_jacobian(self, contact: mujoco.MjContact) -> tuple[numpy.ndarray, numpy.ndarray]:
        """간격이 MIN_GAP_M보다 얼마나 모자라는지와, 관절을 움직이면 간격이 얼마나 변하는지를 계산한다."""
        position_jacobians = []
        for geom in (contact.geom1, contact.geom2):
            position_jacobian = numpy.zeros((AXIS_COUNT, self.model.nv))
            mujoco.mj_jac(self.model, self.data, position_jacobian, None, contact.pos, self.model.geom_bodyid[geom])
            position_jacobians.append(position_jacobian)
        separation_direction = contact.frame[:AXIS_COUNT]
        jacobian = separation_direction @ (position_jacobians[1] - position_jacobians[0])
        missing_frame_count = max(MIN_GAP_M - contact.dist, 0.0)
        return numpy.array([GAP_WEIGHT * missing_frame_count]), GAP_WEIGHT * jacobian[None]

    def compute_body_jacobians(self, body_id: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        """몸체의 위치와 방향의 야코비안을 계산한다."""
        position_jacobian = numpy.zeros((AXIS_COUNT, self.model.nv))
        rotation_jacobian = numpy.zeros((AXIS_COUNT, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, position_jacobian, rotation_jacobian, body_id)
        return position_jacobian, rotation_jacobian


def compute_limb_directions(motion: HumanMotion) -> numpy.ndarray:
    """프레임마다 뼈 8개의 방향(길이가 1인 벡터)을 계산한다."""
    directions = []
    for limb in LIMB_TARGETS:
        bone_vectors_m = motion.get_position_m(limb.human_end_joint) - motion.get_position_m(limb.human_start_joint)
        directions.append(bone_vectors_m / numpy.linalg.norm(bone_vectors_m, axis=1, keepdims=True))
    return numpy.stack(directions, axis=1)
