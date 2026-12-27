"""ALLEX 모델의 오른팔을 토크로 움직인다: 중력 보상, 임피던스 제어, 힘 제어.

모델에서 오른팔의 관절 7개만 남기고 나머지 관절(허리, 목, 왼팔, 손가락)은 처음 각도에 고정한다. 위치 구동기를 모두
지우고, 관절마다 토크를 그대로 거는 모터를 단다. 토크의 한계는 모델 파일의 actuatorfrcrange다.
그래서 팔에 들어가는 힘은 여기에서 계산한 토크뿐이다.

쓰는 식(q 관절 각도, x 손의 자리, J 자코비안, M 관절 공간의 관성 행렬)
  중력 보상     g(q) = -Σ (몸체의 무게를 그 몸체 무게중심의 자코비안으로 관절에 옮긴 토크)
  손의 관성     Λ = (J M⁻¹ Jᵀ)⁻¹
  임피던스 제어  τ = g + Jᵀ (K (목표 - 손) - D 손의 속도) + (남는 자유도의 감쇠)
  감쇠          D = K와 Λ에서 정한다. 감쇠비 ζ가 1이면 넘어가지 않고 돌아온다.
  힘 제어       τ = g + Jᵀ (미는 힘 + 쌓인 오차) + 나머지 방향의 임피던스

모델은 이 저장소에 없다. teleop_eval/fetch_allex_model.sh로 받는다(메시는 다시 나눠 줄 수 없다).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy

NAMES_OF_THE_JOINTS_OF_THE_RIGHT_ARM = (
    "R_Shoulder_Pitch_Joint",
    "R_Shoulder_Roll_Joint",
    "R_Shoulder_Yaw_Joint",
    "R_Elbow_Joint",
    "R_Wrist_Yaw_Joint",
    "R_Wrist_Roll_Joint",
    "R_Wrist_Pitch_Joint",
)
NAME_OF_THE_HAND = "R_Palm_Link"
NAME_OF_THE_WALL = "wall"
PAIR_THAT_DOES_NOT_COLLIDE = ("Waist_Upper_Pitch_Link", "R_Shoulder_Pitch_Link")
NUMBER_OF_JOINTS = len(NAMES_OF_THE_JOINTS_OF_THE_RIGHT_ARM)
NUMBER_OF_DIRECTIONS = 3
NUMBER_OF_DIRECTIONS_AND_TURNS = 6

# 팔꿈치를 109도 굽혀 손을 몸 앞에 둔 자세(라디안).
POSE_WITH_THE_HAND_IN_FRONT = (0.3, -0.2, 0.0, -1.9, 0.0, 0.0, 0.0)

STIFFNESS_AGAINST_TURNING = 30.0
DAMPING_OF_THE_SPARE_FREEDOM = 4.0
HALF_THICKNESS_OF_THE_WALL = 0.01
HALF_WIDTH_OF_THE_WALL = 0.25


@dataclass(frozen=True)
class SettingsOfTheImpedance:
    """손에 달린 가상의 용수철(강성, N/m)과 감쇠기(감쇠비). gravity_share는 보상하는 중력의 몫이다(1이면 전부)."""

    stiffness: float
    damping_ratio: float = 1.0
    gravity_share: float = 1.0


class RightArmOfAllex:
    """토크로만 움직이는 ALLEX의 오른팔 하나. 상태는 MuJoCo의 data에 있다."""

    def __init__(
        self,
        file_of_the_scene: Path,
        *,
        with_joint_friction: bool = True,
        distance_of_a_wall_in_front_of_the_hand: float | None = None,
        load_in_the_hand_in_kilograms: float = 0.0,
        with_the_looks: bool = False,
    ) -> None:
        specification = mujoco.MjSpec.from_file(str(file_of_the_scene))
        keep_only_the_right_arm(specification)
        if not with_the_looks:
            drop_what_is_only_to_see(specification)
        add_the_motors(specification)
        model = specification.compile()
        data = mujoco.MjData(model)
        data.qpos[:] = POSE_WITH_THE_HAND_IN_FRONT
        mujoco.mj_forward(model, data)
        self.place_of_the_hand_at_the_start = data.body(NAME_OF_THE_HAND).xpos.copy()
        if distance_of_a_wall_in_front_of_the_hand is not None:
            add_a_wall(specification, self.place_of_the_hand_at_the_start, distance_of_a_wall_in_front_of_the_hand)
            model = specification.compile()
        self.model = model
        self.data = mujoco.MjData(model)
        self.data_for_the_gravity = mujoco.MjData(model)
        self.number_of_the_hand = int(model.body(NAME_OF_THE_HAND).id)
        self.largest_torques = model.actuator_ctrlrange[:, 1].copy()
        self.weight_in_the_hand = numpy.array([0.0, 0.0, model.opt.gravity[2] * load_in_the_hand_in_kilograms])
        if not with_joint_friction:
            model.dof_frictionloss[:] = 0.0
        self.sum_of_the_force_error = 0.0
        self.restart()

    def restart(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = POSE_WITH_THE_HAND_IN_FRONT
        mujoco.mj_forward(self.model, self.data)
        self.turn_of_the_hand_at_the_start = self.data.xquat[self.number_of_the_hand].copy()
        self.sum_of_the_force_error = 0.0

    def place_of_the_hand(self) -> numpy.ndarray:
        return self.data.xpos[self.number_of_the_hand].copy()

    def jacobian_of_the_hand(self) -> numpy.ndarray:
        """손의 속도(위 3줄)와 손이 도는 속도(아래 3줄)를 관절 속도로 적는 행렬."""
        moving = numpy.zeros((NUMBER_OF_DIRECTIONS, self.model.nv))
        turning = numpy.zeros((NUMBER_OF_DIRECTIONS, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, moving, turning, self.number_of_the_hand)
        return numpy.vstack([moving, turning])

    def velocity_of_the_hand(self) -> numpy.ndarray:
        return self.jacobian_of_the_hand() @ self.data.qvel

    def torques_that_hold_the_gravity(self) -> numpy.ndarray:
        """몸체마다 무게를 관절로 옮겨 더한다. 부호를 바꾸면 중력을 버티는 토크다."""
        torques = numpy.zeros(self.model.nv)
        moving = numpy.zeros((NUMBER_OF_DIRECTIONS, self.model.nv))
        for number_of_the_body in range(1, self.model.nbody):
            weight = self.model.body_mass[number_of_the_body] * self.model.opt.gravity
            mujoco.mj_jacBodyCom(self.model, self.data, moving, None, number_of_the_body)
            torques -= moving.T @ weight
        return torques

    def inertia_of_the_joints(self) -> numpy.ndarray:
        inertia = numpy.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, inertia)
        return inertia

    def torques_of_the_impedance(
        self,
        target: numpy.ndarray,
        settings: SettingsOfTheImpedance,
        force_to_add: numpy.ndarray | None = None,
        directions_with_a_spring: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> numpy.ndarray:
        """손을 목표에 용수철과 감쇠기로 매단 것처럼 움직이는 관절 토크.

        directions_with_a_spring이 0인 방향에는 용수철을 달지 않는다(그 방향은 힘 제어가 맡는다).
        """
        jacobian = self.jacobian_of_the_hand()
        inertia_of_the_joints = self.inertia_of_the_joints()
        joints_from_the_hand = numpy.linalg.solve(inertia_of_the_joints, jacobian.T)
        inertia_of_the_hand = numpy.linalg.inv(jacobian @ joints_from_the_hand)

        stiffness = numpy.full(NUMBER_OF_DIRECTIONS_AND_TURNS, STIFFNESS_AGAINST_TURNING)
        stiffness[:NUMBER_OF_DIRECTIONS] = settings.stiffness
        damping = damping_for(inertia_of_the_hand, stiffness, settings.damping_ratio)

        error = numpy.zeros(NUMBER_OF_DIRECTIONS_AND_TURNS)
        error[:NUMBER_OF_DIRECTIONS] = target - self.place_of_the_hand()
        error[NUMBER_OF_DIRECTIONS:] = self.turn_back_to_the_start()
        stiffness[:NUMBER_OF_DIRECTIONS] *= numpy.asarray(directions_with_a_spring)
        force = stiffness * error - damping @ (jacobian @ self.data.qvel)
        if force_to_add is not None:
            force[:NUMBER_OF_DIRECTIONS] += force_to_add

        # 관절은 7개이고 손의 자리와 방향은 6개다. 남는 하나는 손을 건드리지 않는 쪽으로만 감쇠를 준다.
        hand_from_the_joints = inertia_of_the_hand @ joints_from_the_hand.T
        only_the_spare_freedom = numpy.eye(self.model.nv) - jacobian.T @ hand_from_the_joints
        spare = only_the_spare_freedom @ (-DAMPING_OF_THE_SPARE_FREEDOM * self.data.qvel)
        gravity = settings.gravity_share * self.torques_that_hold_the_gravity()
        return gravity + jacobian.T @ force + spare

    def torques_that_push_with(
        self, wanted_force: float, target: numpy.ndarray, settings: SettingsOfTheImpedance, gain_of_the_sum: float
    ) -> numpy.ndarray:
        """앞(x)으로는 정해 둔 힘으로 밀고, 나머지 방향은 임피던스로 버티는 관절 토크. 힘의 오차를 쌓아 더한다."""
        self.sum_of_the_force_error += (wanted_force - self.force_on_the_wall()) * self.model.opt.timestep
        push = numpy.array([wanted_force + gain_of_the_sum * self.sum_of_the_force_error, 0.0, 0.0])
        return self.torques_of_the_impedance(target, settings, push, directions_with_a_spring=(0.0, 1.0, 1.0))

    def turn_back_to_the_start(self) -> numpy.ndarray:
        """손을 처음 방향으로 되돌리는 회전(라디안, 세계 좌표)."""
        turn = numpy.zeros(NUMBER_OF_DIRECTIONS)
        turn_in_the_hand = numpy.zeros(NUMBER_OF_DIRECTIONS)
        quaternion_now = self.data.xquat[self.number_of_the_hand]
        mujoco.mju_subQuat(turn_in_the_hand, self.turn_of_the_hand_at_the_start, quaternion_now)
        mujoco.mju_rotVecQuat(turn, turn_in_the_hand, quaternion_now)
        return turn

    def step(self, torques: numpy.ndarray, push_from_outside: numpy.ndarray | None = None) -> None:
        """토크를 한계 안으로 자르고, 손을 밖에서 미는 힘과 손에 든 무게를 더해 한 스텝(2ms)을 계산한다."""
        self.data.ctrl[:] = numpy.clip(torques, -self.largest_torques, self.largest_torques)
        force = self.weight_in_the_hand.copy()
        if push_from_outside is not None:
            force += push_from_outside
        self.data.qfrc_applied[:] = self.jacobian_of_the_hand()[:NUMBER_OF_DIRECTIONS].T @ force
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def force_on_the_wall(self) -> float:
        """팔이 벽을 앞(x)으로 미는 힘(N). 벽에 닿은 곳마다의 접촉력을 더한다."""
        total = 0.0
        number_of_the_wall = self.model.geom(NAME_OF_THE_WALL).id
        force_and_torque = numpy.zeros(NUMBER_OF_DIRECTIONS_AND_TURNS)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if number_of_the_wall not in (contact.geom1, contact.geom2):
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force_and_torque)
            force_on_the_second = contact.frame.reshape(3, 3).T @ force_and_torque[:NUMBER_OF_DIRECTIONS]
            if contact.geom2 == number_of_the_wall:
                total += float(force_on_the_second[0])
            else:
                total -= float(force_on_the_second[0])
        return total


def damping_for(inertia_of_the_hand: numpy.ndarray, stiffness: numpy.ndarray, damping_ratio: float) -> numpy.ndarray:
    """감쇠비가 어느 방향에서나 같은 감쇠 행렬. 관성과 강성을 함께 대각으로 만드는 좌표에서 정한다.

    Λ = A Aᵀ(촐레스키), A⁻¹ K A⁻ᵀ = U diag(w²) Uᵀ 이면 D = A U diag(2 ζ w) Uᵀ Aᵀ 다.
    """
    lower = numpy.linalg.cholesky(inertia_of_the_hand)
    inverse = numpy.linalg.inv(lower)
    squares, directions = numpy.linalg.eigh(inverse @ numpy.diag(stiffness) @ inverse.T)
    middle = directions @ numpy.diag(2.0 * damping_ratio * numpy.sqrt(squares)) @ directions.T
    return lower @ middle @ lower.T


def keep_only_the_right_arm(specification: mujoco.MjSpec) -> None:
    """구동기, 관절의 짝, 센서를 지우고, 오른팔의 관절 7개가 아닌 관절을 지워 그 마디를 고정한다."""
    for element in [*specification.actuators, *specification.equalities, *specification.sensors]:
        specification.delete(element)
    for joint in list(specification.joints):
        if joint.name not in NAMES_OF_THE_JOINTS_OF_THE_RIGHT_ARM:
            specification.delete(joint)
    # MuJoCo는 이웃한 마디끼리의 접촉을 세지 않는데, 허리를 고정하면 몸통이 세계에 붙은 것이 되어 그 규칙에서 빠진다.
    # 그러면 겹쳐 그려진 몸통과 어깨가 서로 밀어 팔이 걸린다. 원래처럼 세지 않게 한다.
    pair = specification.add_exclude()
    pair.bodyname1, pair.bodyname2 = PAIR_THAT_DOES_NOT_COLLIDE


def drop_what_is_only_to_see(specification: mujoco.MjSpec) -> None:
    """부딪히지 않고 보이기만 하는 모양을 지운다. 계산은 같고, 메모리를 2GB쯤 덜 쓴다.

    무게가 파일에 적혀 있지 않은 마디는 모양에서 무게를 셈하므로, 그런 마디의 모양은 남긴다.
    """
    for geom in list(specification.geoms):
        only_to_see = geom.contype == 0 and geom.conaffinity == 0
        if only_to_see and geom.parent.explicitinertial:
            specification.delete(geom)
    names_in_use = {geom.meshname for geom in specification.geoms}
    for mesh in list(specification.meshes):
        if mesh.name not in names_in_use:
            specification.delete(mesh)


def add_the_motors(specification: mujoco.MjSpec) -> None:
    """관절마다 받은 값을 그대로 토크로 거는 모터를 단다. 한계는 모델이 그 관절에 적어 둔 값이다."""
    for name in NAMES_OF_THE_JOINTS_OF_THE_RIGHT_ARM:
        motor = specification.add_actuator()
        motor.name = name.replace("_Joint", "_Motor")
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.target = name
        motor.ctrllimited = True
        motor.ctrlrange = specification.joint(name).actfrcrange


def add_a_wall(specification: mujoco.MjSpec, place_of_the_hand: numpy.ndarray, distance: float) -> None:
    """손의 기준점에서 앞(x)으로 주어진 거리에 움직이지 않는 벽을 세운다."""
    wall = specification.worldbody.add_geom()
    wall.name = NAME_OF_THE_WALL
    wall.type = mujoco.mjtGeom.mjGEOM_BOX
    wall.size = (HALF_THICKNESS_OF_THE_WALL, HALF_WIDTH_OF_THE_WALL, HALF_WIDTH_OF_THE_WALL)
    wall.pos = place_of_the_hand + numpy.array([distance + HALF_THICKNESS_OF_THE_WALL, 0.0, 0.0])
    wall.rgba = (0.55, 0.65, 0.80, 0.5)
    wall.contype = 1
    wall.conaffinity = 1
