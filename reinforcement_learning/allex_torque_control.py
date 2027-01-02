"""ALLEX 모델의 오른팔을 토크로 움직인다: 중력 보상, 임피던스 제어, 힘 제어.

모델에서 오른팔의 관절 7개만 남기고, 나머지 관절(허리, 목, 왼팔, 손가락)은 처음 각도에 고정한다. 위치 구동기를 모두
지우고, 관절마다 받은 토크를 그대로 내는 모터를 단다. 토크의 한계는 모델 파일에 적힌 actuatorfrcrange다. 그래서 팔에
들어가는 힘은 여기에서 계산한 토크뿐이다.

사용하는 식(q 관절 각도, x 손의 위치, J 자코비안, M 관절 공간의 관성 행렬)
  중력 보상     g(q) = -Σ (몸체의 무게를, 그 몸체 무게중심의 자코비안으로 관절 토크로 바꾼 값)
  손의 관성     Λ = (J M⁻¹ Jᵀ)⁻¹
  임피던스 제어  τ = g + Jᵀ (K (목표 - 손) - D 손의 속도) + (남는 자유도의 감쇠)
  감쇠          D는 K와 Λ로 계산한다. 감쇠비 ζ가 1이면 목표를 지나치지 않고 돌아온다.
  힘 제어       τ = g + Jᵀ (미는 힘 + 힘의 차이를 적분한 값) + 나머지 방향의 임피던스

모델은 이 저장소에 없다. teleop_eval/fetch_allex_model.sh로 내려받는다(메시 파일은 다시 배포할 수 없다).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy

RIGHT_ARM_JOINT_NAMES = (
    "R_Shoulder_Pitch_Joint",
    "R_Shoulder_Roll_Joint",
    "R_Shoulder_Yaw_Joint",
    "R_Elbow_Joint",
    "R_Wrist_Yaw_Joint",
    "R_Wrist_Roll_Joint",
    "R_Wrist_Pitch_Joint",
)
HAND_BODY_NAME = "R_Palm_Link"
WALL_NAME = "wall"
EXCLUDED_COLLISION_PAIR = ("Waist_Upper_Pitch_Link", "R_Shoulder_Pitch_Link")
JOINT_COUNT = len(RIGHT_ARM_JOINT_NAMES)
POSITION_AXIS_COUNT = 3
POSE_AXIS_COUNT = 6

# 팔꿈치를 109도 굽혀서 손을 몸 앞에 둔 자세(라디안).
INITIAL_JOINT_POSITIONS_RAD = (0.3, -0.2, 0.0, -1.9, 0.0, 0.0, 0.0)

ROTATIONAL_STIFFNESS = 30.0
NULL_SPACE_DAMPING = 4.0
WALL_HALF_THICKNESS_M = 0.01
WALL_HALF_WIDTH_M = 0.25


@dataclass(frozen=True)
class ImpedanceSettings:
    """손에 연결한 가상 스프링의 강성(N/m)과 감쇠비. gravity_compensation_ratio는 중력을 보상하는 비율이다(1이면
    전부)."""

    stiffness: float
    damping_ratio: float = 1.0
    gravity_compensation_ratio: float = 1.0


class AllexRightArm:
    """토크로만 움직이는 ALLEX의 오른팔. 상태는 MuJoCo의 data에 있다."""

    def __init__(
        self,
        scene_file: Path,
        *,
        has_joint_friction: bool = True,
        wall_distance_m: float | None = None,
        hand_load_kg: float = 0.0,
        has_visual_geometry: bool = False,
    ) -> None:
        specification = mujoco.MjSpec.from_file(str(scene_file))
        keep_only_right_arm(specification)
        if not has_visual_geometry:
            remove_visual_only_geometry(specification)
        add_torque_motors(specification)
        model = specification.compile()
        data = mujoco.MjData(model)
        data.qpos[:] = INITIAL_JOINT_POSITIONS_RAD
        mujoco.mj_forward(model, data)
        self.initial_hand_position = data.body(HAND_BODY_NAME).xpos.copy()
        if wall_distance_m is not None:
            add_wall(specification, self.initial_hand_position, wall_distance_m)
            model = specification.compile()
        self.model = model
        self.data = mujoco.MjData(model)
        self.data_for_the_gravity = mujoco.MjData(model)
        self.hand_body_id = int(model.body(HAND_BODY_NAME).id)
        self.max_torques = model.actuator_ctrlrange[:, 1].copy()
        self.hand_load_force = numpy.array([0.0, 0.0, model.opt.gravity[2] * hand_load_kg])
        if not has_joint_friction:
            model.dof_frictionloss[:] = 0.0
        self.force_error_integral = 0.0
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = INITIAL_JOINT_POSITIONS_RAD
        mujoco.mj_forward(self.model, self.data)
        self.initial_hand_quaternion = self.data.xquat[self.hand_body_id].copy()
        self.force_error_integral = 0.0

    def get_hand_position(self) -> numpy.ndarray:
        return self.data.xpos[self.hand_body_id].copy()

    def compute_hand_jacobian(self) -> numpy.ndarray:
        """관절 속도를 손의 속도(위 3줄)와 손의 회전 속도(아래 3줄)로 바꾸는 행렬."""
        position_jacobian = numpy.zeros((POSITION_AXIS_COUNT, self.model.nv))
        rotation_jacobian = numpy.zeros((POSITION_AXIS_COUNT, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, position_jacobian, rotation_jacobian, self.hand_body_id)
        return numpy.vstack([position_jacobian, rotation_jacobian])

    def compute_hand_velocity(self) -> numpy.ndarray:
        return self.compute_hand_jacobian() @ self.data.qvel

    def compute_gravity_torques(self) -> numpy.ndarray:
        """몸체마다 무게를 관절 토크로 바꿔서 더한다. 부호를 반대로 하면 중력을 버티는 토크가 된다."""
        torques = numpy.zeros(self.model.nv)
        position_jacobian = numpy.zeros((POSITION_AXIS_COUNT, self.model.nv))
        for body_id in range(1, self.model.nbody):
            body_weight = self.model.body_mass[body_id] * self.model.opt.gravity
            mujoco.mj_jacBodyCom(self.model, self.data, position_jacobian, None, body_id)
            torques -= position_jacobian.T @ body_weight
        return torques

    def compute_joint_space_inertia(self) -> numpy.ndarray:
        inertia = numpy.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, inertia)
        return inertia

    def compute_impedance_torques(
        self,
        target: numpy.ndarray,
        settings: ImpedanceSettings,
        added_force: numpy.ndarray | None = None,
        spring_axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> numpy.ndarray:
        """손을 스프링과 감쇠기로 목표에 연결한 것처럼 움직이는 관절 토크를 계산한다.

        spring_axes가 0인 방향에는 스프링을 연결하지 않는다(그 방향은 힘 제어가 담당한다).
        """
        jacobian = self.compute_hand_jacobian()
        joint_space_inertia = self.compute_joint_space_inertia()
        joint_response_to_hand_force = numpy.linalg.solve(joint_space_inertia, jacobian.T)
        hand_inertia = numpy.linalg.inv(jacobian @ joint_response_to_hand_force)

        stiffness = numpy.full(POSE_AXIS_COUNT, ROTATIONAL_STIFFNESS)
        stiffness[:POSITION_AXIS_COUNT] = settings.stiffness
        damping_matrix = compute_damping_matrix(hand_inertia, stiffness, settings.damping_ratio)

        pose_error = numpy.zeros(POSE_AXIS_COUNT)
        pose_error[:POSITION_AXIS_COUNT] = target - self.get_hand_position()
        pose_error[POSITION_AXIS_COUNT:] = self.compute_rotation_to_start()
        stiffness[:POSITION_AXIS_COUNT] *= numpy.asarray(spring_axes)
        hand_force = stiffness * pose_error - damping_matrix @ (jacobian @ self.data.qvel)
        if added_force is not None:
            hand_force[:POSITION_AXIS_COUNT] += added_force

        # 관절은 7개이고 손의 위치와 방향은 6개다. 남는 자유도 1개에는 손이 움직이지 않는 방향으로만 감쇠를 준다.
        hand_jacobian_inverse_transpose = hand_inertia @ joint_response_to_hand_force.T
        null_space_projection = numpy.eye(self.model.nv) - jacobian.T @ hand_jacobian_inverse_transpose
        null_space_torques = null_space_projection @ (-NULL_SPACE_DAMPING * self.data.qvel)
        gravity = settings.gravity_compensation_ratio * self.compute_gravity_torques()
        return gravity + jacobian.T @ hand_force + null_space_torques

    def compute_force_control_torques(
        self, desired_force_n: float, target: numpy.ndarray, settings: ImpedanceSettings, integral_gain: float
    ) -> numpy.ndarray:
        """앞(x)으로는 정해 둔 힘으로 밀고, 나머지 방향은 임피던스로 버티는 관절 토크. 힘의 차이를 적분해서 더한다."""
        self.force_error_integral += (desired_force_n - self.compute_wall_force_n()) * self.model.opt.timestep
        push_force = numpy.array([desired_force_n + integral_gain * self.force_error_integral, 0.0, 0.0])
        return self.compute_impedance_torques(target, settings, push_force, spring_axes=(0.0, 1.0, 1.0))

    def compute_rotation_to_start(self) -> numpy.ndarray:
        """손을 처음 방향으로 되돌리는 회전(라디안, 월드 좌표계)."""
        rotation = numpy.zeros(POSITION_AXIS_COUNT)
        rotation_in_hand_frame = numpy.zeros(POSITION_AXIS_COUNT)
        current_quaternion = self.data.xquat[self.hand_body_id]
        mujoco.mju_subQuat(rotation_in_hand_frame, self.initial_hand_quaternion, current_quaternion)
        mujoco.mju_rotVecQuat(rotation, rotation_in_hand_frame, current_quaternion)
        return rotation

    def step(self, torques: numpy.ndarray, external_force: numpy.ndarray | None = None) -> None:
        """토크를 한계 안으로 제한하고, 밖에서 손을 미는 힘과 손에 든 짐의 무게를 더해서 한 스텝(2ms)을 계산한다."""
        self.data.ctrl[:] = numpy.clip(torques, -self.max_torques, self.max_torques)
        hand_force = self.hand_load_force.copy()
        if external_force is not None:
            hand_force += external_force
        self.data.qfrc_applied[:] = self.compute_hand_jacobian()[:POSITION_AXIS_COUNT].T @ hand_force
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def compute_wall_force_n(self) -> float:
        """팔이 벽을 앞(x)으로 미는 힘(N). 벽과 닿은 지점마다 접촉력을 더한다."""
        total_force_n = 0.0
        wall_id = self.model.geom(WALL_NAME).id
        contact_force_and_torque = numpy.zeros(POSE_AXIS_COUNT)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if wall_id not in (contact.geom1, contact.geom2):
                continue
            mujoco.mj_contactForce(self.model, self.data, index, contact_force_and_torque)
            force_on_second_geom = contact.frame.reshape(3, 3).T @ contact_force_and_torque[:POSITION_AXIS_COUNT]
            if contact.geom2 == wall_id:
                total_force_n += float(force_on_second_geom[0])
            else:
                total_force_n -= float(force_on_second_geom[0])
        return total_force_n


def compute_damping_matrix(
    hand_inertia: numpy.ndarray, stiffness: numpy.ndarray, damping_ratio: float
) -> numpy.ndarray:
    """감쇠비가 모든 방향에서 같은 감쇠 행렬을 계산한다. 관성과 강성을 동시에 대각화하는 좌표에서 계산한다.

    Λ = A Aᵀ(촐레스키 분해), A⁻¹ K A⁻ᵀ = U diag(w²) Uᵀ 이면 D = A U diag(2 ζ w) Uᵀ Aᵀ 이다.
    """
    lower_triangle = numpy.linalg.cholesky(hand_inertia)
    lower_triangle_inverse = numpy.linalg.inv(lower_triangle)
    squared_frequencies, eigenvectors = numpy.linalg.eigh(
        lower_triangle_inverse @ numpy.diag(stiffness) @ lower_triangle_inverse.T
    )
    normalized_damping = (
        eigenvectors @ numpy.diag(2.0 * damping_ratio * numpy.sqrt(squared_frequencies)) @ eigenvectors.T
    )
    return lower_triangle @ normalized_damping @ lower_triangle.T


def keep_only_right_arm(specification: mujoco.MjSpec) -> None:
    """구동기, 관절의 연동 조건, 센서를 지우고, 오른팔의 관절 7개를 뺀 나머지 관절을 지워서 그 부분을 고정한다."""
    for element in [*specification.actuators, *specification.equalities, *specification.sensors]:
        specification.delete(element)
    for joint in list(specification.joints):
        if joint.name not in RIGHT_ARM_JOINT_NAMES:
            specification.delete(joint)
    # MuJoCo는 서로 연결된 몸체끼리의 접촉을 계산하지 않는다. 그런데 허리를 고정하면 몸통이 월드에 붙은 것으로
    # 처리되어 이 규칙이 적용되지 않는다. 그러면 모델에서 겹쳐 있는 몸통과 어깨가 서로 밀어서 팔이 움직이지 못한다.
    # 그래서 이 둘의 접촉을 제외한다.
    excluded_pair = specification.add_exclude()
    excluded_pair.bodyname1, excluded_pair.bodyname2 = EXCLUDED_COLLISION_PAIR


def remove_visual_only_geometry(specification: mujoco.MjSpec) -> None:
    """충돌에는 쓰이지 않고 화면에만 보이는 모양을 지운다. 계산 결과는 같고, 메모리를 약 2GB 덜 쓴다.

    무게가 모델 파일에 적혀 있지 않은 몸체는 모양으로 무게를 계산하므로, 그런 몸체의 모양은 남긴다.
    """
    for geom in list(specification.geoms):
        is_visual_only = geom.contype == 0 and geom.conaffinity == 0
        if is_visual_only and geom.parent.explicitinertial:
            specification.delete(geom)
    used_mesh_names = {geom.meshname for geom in specification.geoms}
    for mesh in list(specification.meshes):
        if mesh.name not in used_mesh_names:
            specification.delete(mesh)


def add_torque_motors(specification: mujoco.MjSpec) -> None:
    """관절마다 받은 값을 토크로 그대로 내는 모터를 단다. 토크의 한계는 모델이 그 관절에 정해 둔 값이다."""
    for name in RIGHT_ARM_JOINT_NAMES:
        motor = specification.add_actuator()
        motor.name = name.replace("_Joint", "_Motor")
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.target = name
        motor.ctrllimited = True
        motor.ctrlrange = specification.joint(name).actfrcrange


def add_wall(specification: mujoco.MjSpec, hand_position: numpy.ndarray, distance_m: float) -> None:
    """손의 기준점에서 앞(x)으로 주어진 거리에 움직이지 않는 벽을 세운다."""
    wall = specification.worldbody.add_geom()
    wall.name = WALL_NAME
    wall.type = mujoco.mjtGeom.mjGEOM_BOX
    wall.size = (WALL_HALF_THICKNESS_M, WALL_HALF_WIDTH_M, WALL_HALF_WIDTH_M)
    wall.pos = hand_position + numpy.array([distance_m + WALL_HALF_THICKNESS_M, 0.0, 0.0])
    wall.rgba = (0.55, 0.65, 0.80, 0.5)
    wall.contype = 1
    wall.conaffinity = 1
