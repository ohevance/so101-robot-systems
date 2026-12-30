"""사람의 동작을 휴머노이드 G1의 관절 각도로 옮긴다(모션 리타겟팅).

사람과 로봇은 뼈의 길이가 다르다. 그래서 관절 각도를 베끼지 않고, 프레임마다 다음을 가장 잘 맞추는 각도를 찾는다
(역기구학, IK).
  - 두 발의 자리와 방향: 사람의 발자국을 다리 길이의 비로 줄인 자리. 디딘 발은 미끄러지지 않아야 한다.
  - 골반과 가슴의 방향.
  - 허벅지, 정강이, 위팔, 아래팔이 가리키는 방향. 길이는 로봇의 것이고 방향만 사람의 것이다.
  - 로봇의 두 부분 사이의 틈. 로봇은 사람보다 허벅지와 손이 커서, 방향만 베끼면 내린 손이 허벅지에 파묻힌다.
찾는 방법은 가우스-뉴턴이다. 어긋난 만큼을 줄이는 관절의 움직임을 야코비안으로 구해 조금씩 옮긴다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from motion_capture_file import MotionOfAPerson

NUMBER_OF_AXES = 3
NUMBER_OF_VALUES_OF_THE_BASE = 7
NUMBER_OF_SPEEDS_OF_THE_BASE = 6
SIDES = ("left", "right")


@dataclass(frozen=True)
class LimbToFollow:
    """사람의 뼈 하나(두 관절 사이)와, 그 방향을 따라 할 로봇의 두 몸체."""

    start_of_the_person: str
    end_of_the_person: str
    start_of_the_robot: str
    end_of_the_robot: str
    weight: float


@dataclass(frozen=True)
class PartToTurn:
    """방향을 그대로 따라 할 사람의 관절과 로봇의 몸체."""

    name_of_the_person: str
    name_of_the_robot: str
    weight: float


LIMBS = (
    LimbToFollow("LeftUpLeg", "LeftLeg", "left_hip_roll_link", "left_knee_link", 1.0),
    LimbToFollow("LeftLeg", "LeftFoot", "left_knee_link", "left_ankle_roll_link", 1.0),
    LimbToFollow("RightUpLeg", "RightLeg", "right_hip_roll_link", "right_knee_link", 1.0),
    LimbToFollow("RightLeg", "RightFoot", "right_knee_link", "right_ankle_roll_link", 1.0),
    LimbToFollow("LeftArm", "LeftForeArm", "left_shoulder_roll_link", "left_elbow_link", 1.0),
    LimbToFollow("LeftForeArm", "LeftHand", "left_elbow_link", "left_wrist_yaw_link", 1.0),
    LimbToFollow("RightArm", "RightForeArm", "right_shoulder_roll_link", "right_elbow_link", 1.0),
    LimbToFollow("RightForeArm", "RightHand", "right_elbow_link", "right_wrist_yaw_link", 1.0),
)
PARTS = (
    PartToTurn("Hips", "pelvis", 0.3),
    PartToTurn("Spine1", "torso_link", 0.3),
    PartToTurn("LeftFoot", "left_ankle_roll_link", 0.3),
    PartToTurn("RightFoot", "right_ankle_roll_link", 0.3),
)
WEIGHT_OF_THE_FEET = 5.0
WEIGHT_OF_THE_PELVIS = 0.5
WEIGHT_OF_THE_GAPS = 5.0
SMALLEST_GAP = 0.01
# 충돌용 도형의 이름은 모두 이렇게 끝난다.
ENDING_OF_THE_COLLISION_SHAPES = "_collision"
# 손목처럼 사람의 동작이 정하지 않는 관절을 가운데에 두는 약한 힘과, 앞 프레임에 머무르려는 약한 힘.
WEIGHT_OF_THE_REST_POSE = 0.02
WEIGHT_OF_STAYING = 0.15
STEPS_ON_THE_FIRST_FRAME = 200
STEPS_ON_A_FRAME = 10
LARGEST_CHANGE_IN_A_STEP = 0.3
ROOM_AT_THE_LIMITS = 0.02


@dataclass(frozen=True)
class GoalsOfAFrame:
    """한 프레임에서 로봇이 맞출 것. 자리는 m, 방향은 회전 행렬이나 길이 1인 화살표다."""

    place_of_the_pelvis: numpy.ndarray
    places_of_the_feet: numpy.ndarray
    directions_of_the_limbs: numpy.ndarray
    turns_of_the_parts: numpy.ndarray


def turn_as_a_vector(turn: numpy.ndarray) -> numpy.ndarray:
    """회전 행렬을 '축 × 각도'의 벡터로 바꾼다."""
    quaternion = numpy.zeros(4)
    vector = numpy.zeros(NUMBER_OF_AXES)
    mujoco.mju_mat2Quat(quaternion, turn.ravel())
    mujoco.mju_quat2Vel(vector, quaternion, 1.0)
    return vector


class G1ThatFollowsAPerson:
    """프레임의 목표를 하나씩 받아, 앞 프레임의 자세에서 시작해 관절 각도를 찾는다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.let_only_the_collision_shapes_touch()
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = 0.0
        self.data.qpos[NUMBER_OF_AXES] = 1.0
        mujoco.mj_kinematics(model, self.data)
        self.feet = [model.body(f"{side}_ankle_roll_link").id for side in SIDES]
        self.pelvis = model.body("pelvis").id
        self.starts = [model.body(limb.start_of_the_robot).id for limb in LIMBS]
        self.ends = [model.body(limb.end_of_the_robot).id for limb in LIMBS]
        self.parts = [model.body(part.name_of_the_robot).id for part in PARTS]
        self.lengths = numpy.linalg.norm(self.data.xpos[self.ends] - self.data.xpos[self.starts], axis=1)
        self.low = model.jnt_range[1:, 0] + ROOM_AT_THE_LIMITS
        self.high = model.jnt_range[1:, 1] - ROOM_AT_THE_LIMITS
        self.is_the_first = True

    def let_only_the_collision_shapes_touch(self) -> None:
        """충돌용 도형끼리의 틈이 SMALLEST_GAP보다 좁아지면 MuJoCo가 알려 주게 한다."""
        for number in range(self.model.ngeom):
            collides = int(self.model.geom(number).name.endswith(ENDING_OF_THE_COLLISION_SHAPES))
            self.model.geom_contype[number] = collides
            self.model.geom_conaffinity[number] = collides
            self.model.geom_margin[number] = SMALLEST_GAP

    def stand_at(self, place: numpy.ndarray, turn: numpy.ndarray) -> None:
        """첫 프레임을 풀기 전에, 골반의 자리와 방향에 선 자세로 둔다."""
        self.data.qpos[:NUMBER_OF_AXES] = place
        mujoco.mju_mat2Quat(self.data.qpos[NUMBER_OF_AXES:NUMBER_OF_VALUES_OF_THE_BASE], turn.ravel())
        self.is_the_first = True

    def follow(self, goals: GoalsOfAFrame) -> numpy.ndarray:
        """목표에 가장 가까운 자세(골반의 자리 3, 방향 4, 관절 29)."""
        if self.is_the_first:
            self.find_the_first_pose(goals)
        joints_before = self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:].copy()
        for _ in range(STEPS_ON_A_FRAME):
            self.take_a_step(goals, joints_before)
        return self.data.qpos.copy()

    def find_the_first_pose(self, goals: GoalsOfAFrame) -> None:
        """첫 프레임에는 머무를 앞 프레임이 없다. 걸음마다 지금 자세에서 다시 시작해, 선 자세에 끌리지 않게 한다."""
        for _ in range(STEPS_ON_THE_FIRST_FRAME):
            self.take_a_step(goals, self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:].copy())
        self.is_the_first = False

    def take_a_step(self, goals: GoalsOfAFrame, joints_before: numpy.ndarray) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        errors, slopes = self.errors_and_slopes(goals)
        joints = self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:]
        # 두 약한 힘은 관절에만 건다. 골반은 발과 방향이 정한다.
        pull = numpy.zeros(self.model.nv)
        pull[NUMBER_OF_SPEEDS_OF_THE_BASE:] = (
            WEIGHT_OF_STAYING**2 * (joints_before - joints) - WEIGHT_OF_THE_REST_POSE**2 * joints
        )
        firmness = numpy.full(self.model.nv, WEIGHT_OF_STAYING**2 + WEIGHT_OF_THE_REST_POSE**2)
        change = numpy.linalg.solve(slopes.T @ slopes + numpy.diag(firmness), slopes.T @ errors + pull)
        largest = numpy.max(numpy.abs(change))
        if largest > LARGEST_CHANGE_IN_A_STEP:
            change *= LARGEST_CHANGE_IN_A_STEP / largest
        mujoco.mj_integratePos(self.model, self.data.qpos, change, 1.0)
        joints = self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:]
        numpy.clip(joints, self.low, self.high, out=joints)

    def errors_and_slopes(self, goals: GoalsOfAFrame) -> tuple[numpy.ndarray, numpy.ndarray]:
        """(어긋난 만큼, 관절을 움직이면 그것이 줄어드는 만큼)을 무게를 곱해 쌓는다."""
        errors = []
        slopes = []
        move, _ = self.slopes_of(self.pelvis)
        errors.append(WEIGHT_OF_THE_PELVIS * (goals.place_of_the_pelvis - self.data.xpos[self.pelvis]))
        slopes.append(WEIGHT_OF_THE_PELVIS * move)
        for foot, place in zip(self.feet, goals.places_of_the_feet, strict=True):
            move, _ = self.slopes_of(foot)
            errors.append(WEIGHT_OF_THE_FEET * (place - self.data.xpos[foot]))
            slopes.append(WEIGHT_OF_THE_FEET * move)
        for number, limb in enumerate(LIMBS):
            start = self.starts[number]
            end = self.ends[number]
            arrow = self.lengths[number] * goals.directions_of_the_limbs[number]
            move_of_the_start, _ = self.slopes_of(start)
            move_of_the_end, _ = self.slopes_of(end)
            errors.append(limb.weight * (arrow - self.data.xpos[end] + self.data.xpos[start]))
            slopes.append(limb.weight * (move_of_the_end - move_of_the_start))
        for number, part in enumerate(PARTS):
            body = self.parts[number]
            _, turn = self.slopes_of(body)
            now = self.data.xmat[body].reshape(NUMBER_OF_AXES, NUMBER_OF_AXES)
            errors.append(part.weight * turn_as_a_vector(goals.turns_of_the_parts[number] @ now.T))
            slopes.append(part.weight * turn)
        for contact in self.data.contact:
            gap_error, gap_slope = self.error_and_slope_of_a_gap(contact)
            errors.append(gap_error)
            slopes.append(gap_slope)
        return numpy.concatenate(errors), numpy.concatenate(slopes)

    def error_and_slope_of_a_gap(self, contact: mujoco.MjContact) -> tuple[numpy.ndarray, numpy.ndarray]:
        """틈이 SMALLEST_GAP에 모자란 만큼과, 관절을 움직이면 틈이 벌어지는 만큼."""
        moves = []
        for geom in (contact.geom1, contact.geom2):
            move = numpy.zeros((NUMBER_OF_AXES, self.model.nv))
            mujoco.mj_jac(self.model, self.data, move, None, contact.pos, self.model.geom_bodyid[geom])
            moves.append(move)
        away_from_the_first = contact.frame[:NUMBER_OF_AXES]
        slope = away_from_the_first @ (moves[1] - moves[0])
        missing = max(SMALLEST_GAP - contact.dist, 0.0)
        return numpy.array([WEIGHT_OF_THE_GAPS * missing]), WEIGHT_OF_THE_GAPS * slope[None]

    def slopes_of(self, body: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        """몸체의 자리와 방향의 야코비안."""
        move = numpy.zeros((NUMBER_OF_AXES, self.model.nv))
        turn = numpy.zeros((NUMBER_OF_AXES, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, move, turn, body)
        return move, turn


def directions_of(motion: MotionOfAPerson) -> numpy.ndarray:
    """프레임마다 여덟 뼈가 가리키는 방향(길이 1)."""
    arrows = []
    for limb in LIMBS:
        arrow = motion.place_of(limb.end_of_the_person) - motion.place_of(limb.start_of_the_person)
        arrows.append(arrow / numpy.linalg.norm(arrow, axis=1, keepdims=True))
    return numpy.stack(arrows, axis=1)
