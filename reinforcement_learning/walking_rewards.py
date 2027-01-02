"""Isaac Lab에서 보행을 학습할 때 쓴 보상(reward)을 MuJoCo에서 똑같이 계산한다.

추가 학습을 하려면 보상이 처음 학습할 때와 같아야 한다. 보상이 다르면 이미 학습한 크리틱(critic)의 예측이 맞지 않게
되고, 걷는 모양도 달라진다.
보상 항목과 가중치(weight)는 학습할 때의 설정 파일(params/env.yaml)에서 가져왔고, 같은지는 테스트가 확인한다.
계산식은 Isaac Lab의 함수와 같고, 항목의 이름도 그 함수의 이름이다. 한 스텝의 보상은 모든 항목을 더한 값에 한 스텝의
시간(0.02초)을 곱한 것이다.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy
from mujoco_walking_simulation import CONTROL_TIMESTEP_S
from walking_robots import WalkingRobot

# 걸으라고 준 속도가 이 값(m/s)보다 느리면 발을 떼지 않아도 된다.
MIN_COMMAND_SPEED_FOR_STEPPING_MPS = 0.1
# 두 발이 공중에 떠 있던 시간이 비슷한지 비교할 때, 이 값(초)보다 긴 시간은 이 값으로 계산한다.
MAX_COMPARED_PHASE_TIME_S = 0.5
SOFT_JOINT_LIMIT_RATIO = 0.9
ALL_JOINTS = ".*"


@dataclass(frozen=True)
class RewardTerm:
    """보상 항목 하나. 그 항목이 쓰지 않는 값은 적지 않는다."""

    name: str
    weight: float
    joint_patterns: tuple[str, ...] = (ALL_JOINTS,)
    standard_deviation: float = 0.0  # 명령한 속도와 실제 속도의 차이가 이 값이면 보상이 1/e로 줄어든다(std)
    threshold: float = 0.0  # 발이 공중에 떠 있는 시간의 기준(초)
    target_height_m: float = 0.0  # 유지해야 할 몸통의 높이(m)


@dataclass(frozen=True)
class FootContactState:
    """발마다의 접촉 상태. 배열의 모양(shape)은 (로봇 수, 발 수)이다."""

    is_in_contact: numpy.ndarray
    has_just_landed: numpy.ndarray
    contact_time_s: numpy.ndarray
    air_time_s: numpy.ndarray
    last_contact_time_s: numpy.ndarray
    last_air_time_s: numpy.ndarray
    sliding_speeds_mps: numpy.ndarray


@dataclass(frozen=True)
class StepState:
    """한 스텝이 끝난 뒤의 로봇 상태. 배열의 첫 번째 축이 로봇(환경)의 번호다."""

    base_height_m: numpy.ndarray
    base_linear_velocity: numpy.ndarray  # 몸통의 속도(m/s). 몸통을 기준으로 한 좌표계
    velocity_in_heading_frame: numpy.ndarray  # 로봇이 향한 방향을 앞으로 했을 때의 앞뒤 속도와 좌우 속도
    base_angular_velocity: numpy.ndarray  # 몸통의 회전 속도(rad/s). 몸통을 기준으로 한 좌표계
    yaw_rate_in_world_frame: numpy.ndarray  # 바닥에 수직인 축을 중심으로 도는 속도(rad/s)
    projected_gravity: numpy.ndarray  # 몸통을 기준으로 본 중력 방향. 몸통이 기울어진 정도를 나타낸다
    target_velocity: numpy.ndarray
    joint_positions: numpy.ndarray
    relative_joint_positions: numpy.ndarray
    joint_accelerations: numpy.ndarray
    joint_torques: numpy.ndarray
    action: numpy.ndarray
    last_action: numpy.ndarray
    foot_contacts: FootContactState
    has_fallen: numpy.ndarray


@dataclass(frozen=True)
class TermJoints:
    """보상 항목 하나가 계산에 쓰는 관절의 번호와, 그 관절이 넘으면 안 되는 각도의 범위."""

    indices: numpy.ndarray
    lower_limits: numpy.ndarray
    upper_limits: numpy.ndarray


RewardFunction = Callable[[StepState, RewardTerm, TermJoints], numpy.ndarray]


def track_linear_velocity(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    squared_error = numpy.sum((state.target_velocity[:, :2] - state.base_linear_velocity[:, :2]) ** 2, axis=1)
    return numpy.exp(-squared_error / term.standard_deviation**2)


def track_linear_velocity_in_heading_frame(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    squared_error = numpy.sum((state.target_velocity[:, :2] - state.velocity_in_heading_frame) ** 2, axis=1)
    return numpy.exp(-squared_error / term.standard_deviation**2)


def track_yaw_rate(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.exp(
        -((state.target_velocity[:, 2] - state.base_angular_velocity[:, 2]) ** 2) / term.standard_deviation**2
    )


def track_yaw_rate_in_world_frame(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.exp(-((state.target_velocity[:, 2] - state.yaw_rate_in_world_frame) ** 2) / term.standard_deviation**2)


def compute_vertical_velocity_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return state.base_linear_velocity[:, 2] ** 2


def compute_roll_pitch_rate_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(state.base_angular_velocity[:, :2] ** 2, axis=1)


def compute_joint_torque_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(state.joint_torques[:, joints.indices] ** 2, axis=1)


def compute_joint_acceleration_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(state.joint_accelerations[:, joints.indices] ** 2, axis=1)


def compute_action_rate_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum((state.action - state.last_action) ** 2, axis=1)


def is_commanded_to_move(state: StepState) -> numpy.ndarray:
    return numpy.linalg.norm(state.target_velocity[:, :2], axis=1) > MIN_COMMAND_SPEED_FOR_STEPPING_MPS


def compute_biped_air_time_reward(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    """두 발 로봇용. 한 발로 서 있는 동안, 발을 디딘 시간과 공중에 떠 있던 시간 가운데 짧은 쪽을 보상으로 준다."""
    foot_contacts = state.foot_contacts
    phase_time = numpy.where(foot_contacts.is_in_contact, foot_contacts.contact_time_s, foot_contacts.air_time_s)
    is_single_support = numpy.sum(foot_contacts.is_in_contact, axis=1) == 1
    shortest_phase_time = numpy.minimum(numpy.min(phase_time, axis=1), term.threshold)
    return shortest_phase_time * is_single_support * is_commanded_to_move(state)


def compute_foot_air_time_reward(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    """네 발 로봇용. 발이 바닥에 닿는 순간, 공중에 떠 있던 시간이 기준보다 길수록 보상이 크다."""
    foot_contacts = state.foot_contacts
    excess_air_time = (foot_contacts.last_air_time_s - term.threshold) * foot_contacts.has_just_landed
    return numpy.sum(excess_air_time, axis=1) * is_commanded_to_move(state)


def compute_air_time_variance_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    """두 발이 공중에 떠 있던 시간과 바닥을 디딘 시간이 서로 얼마나 다른지(분산). 다를수록 벌점이 크다."""
    air_time = numpy.minimum(state.foot_contacts.last_air_time_s, MAX_COMPARED_PHASE_TIME_S)
    contact_time = numpy.minimum(state.foot_contacts.last_contact_time_s, MAX_COMPARED_PHASE_TIME_S)
    return numpy.var(air_time, axis=1, ddof=1) + numpy.var(contact_time, axis=1, ddof=1)


def compute_foot_slide_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(state.foot_contacts.sliding_speeds_mps * state.foot_contacts.is_in_contact, axis=1)


def compute_flat_orientation_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(state.projected_gravity[:, :2] ** 2, axis=1)


def compute_joint_limit_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    joint_positions = state.joint_positions[:, joints.indices]
    violation = numpy.maximum(joints.lower_limits - joint_positions, 0.0) + numpy.maximum(
        joint_positions - joints.upper_limits, 0.0
    )
    return numpy.sum(violation, axis=1)


def compute_joint_deviation_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return numpy.sum(numpy.abs(state.relative_joint_positions[:, joints.indices]), axis=1)


def compute_base_height_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return (state.base_height_m - term.target_height_m) ** 2


def compute_termination_penalty(state: StepState, term: RewardTerm, joints: TermJoints) -> numpy.ndarray:
    return state.has_fallen.astype(numpy.float64)


REWARD_FUNCTIONS: dict[str, RewardFunction] = {
    "track_lin_vel_xy_exp": track_linear_velocity,
    "track_lin_vel_xy_yaw_frame_exp": track_linear_velocity_in_heading_frame,
    "track_ang_vel_z_exp": track_yaw_rate,
    "track_ang_vel_z_world_exp": track_yaw_rate_in_world_frame,
    "lin_vel_z_l2": compute_vertical_velocity_penalty,
    "ang_vel_xy_l2": compute_roll_pitch_rate_penalty,
    "joint_torques_l2": compute_joint_torque_penalty,
    "joint_acc_l2": compute_joint_acceleration_penalty,
    "action_rate_l2": compute_action_rate_penalty,
    "feet_air_time_positive_biped": compute_biped_air_time_reward,
    "feet_air_time": compute_foot_air_time_reward,
    "feet_air_time_variance": compute_air_time_variance_penalty,
    "feet_slide": compute_foot_slide_penalty,
    "flat_orientation_l2": compute_flat_orientation_penalty,
    "joint_pos_limits": compute_joint_limit_penalty,
    "joint_deviation_l1": compute_joint_deviation_penalty,
    "base_height_l2": compute_base_height_penalty,
    "is_terminated": compute_termination_penalty,
}

G1_FINGER_JOINT_PATTERNS = tuple(
    f".*_{finger}_joint" for finger in ("five", "three", "six", "four", "zero", "one", "two")
)
G1_ARM_JOINT_PATTERNS = tuple(
    f".*_{part}_joint" for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll")
)
G1_LEG_JOINT_PATTERNS = (".*_hip_.*", ".*_knee_joint")
TRAINING_REWARD_TERMS: dict[str, tuple[RewardTerm, ...]] = {
    "h1": (
        RewardTerm("track_lin_vel_xy_yaw_frame_exp", 1.0, standard_deviation=0.5),
        RewardTerm("track_ang_vel_z_world_exp", 1.0, standard_deviation=0.5),
        RewardTerm("ang_vel_xy_l2", -0.05),
        RewardTerm("joint_acc_l2", -1.25e-07),
        RewardTerm("action_rate_l2", -0.005),
        RewardTerm("feet_air_time_positive_biped", 1.0, threshold=0.6),
        RewardTerm("flat_orientation_l2", -1.0),
        RewardTerm("joint_pos_limits", -1.0, joint_patterns=(".*_ankle",)),
        RewardTerm("is_terminated", -200.0),
        RewardTerm("feet_slide", -0.25),
        RewardTerm("joint_deviation_l1", -0.2, joint_patterns=(".*_hip_yaw", ".*_hip_roll")),
        RewardTerm("joint_deviation_l1", -0.2, joint_patterns=(".*_shoulder_.*", ".*_elbow")),
        RewardTerm("joint_deviation_l1", -0.1, joint_patterns=("torso",)),
        RewardTerm("feet_air_time_variance", -2.0),
    ),
    "g1": (
        RewardTerm("track_lin_vel_xy_yaw_frame_exp", 1.0, standard_deviation=0.5),
        RewardTerm("track_ang_vel_z_world_exp", 1.0, standard_deviation=0.5),
        RewardTerm("lin_vel_z_l2", -0.2),
        RewardTerm("ang_vel_xy_l2", -0.05),
        RewardTerm("joint_torques_l2", -2e-06, joint_patterns=G1_LEG_JOINT_PATTERNS),
        RewardTerm("joint_acc_l2", -1e-07, joint_patterns=G1_LEG_JOINT_PATTERNS),
        RewardTerm("action_rate_l2", -0.005),
        RewardTerm("feet_air_time_positive_biped", 0.75, threshold=0.4),
        RewardTerm("flat_orientation_l2", -1.0),
        RewardTerm("joint_pos_limits", -1.0, joint_patterns=(".*_ankle_pitch_joint", ".*_ankle_roll_joint")),
        RewardTerm("is_terminated", -200.0),
        RewardTerm("feet_slide", -0.1),
        RewardTerm("joint_deviation_l1", -0.1, joint_patterns=(".*_hip_yaw_joint", ".*_hip_roll_joint")),
        RewardTerm("joint_deviation_l1", -0.1, joint_patterns=G1_ARM_JOINT_PATTERNS),
        RewardTerm("joint_deviation_l1", -0.05, joint_patterns=G1_FINGER_JOINT_PATTERNS),
        RewardTerm("joint_deviation_l1", -0.1, joint_patterns=("torso_joint",)),
    ),
    "go2": (
        RewardTerm("track_lin_vel_xy_exp", 1.5, standard_deviation=0.5),
        RewardTerm("track_ang_vel_z_exp", 0.75, standard_deviation=0.5),
        RewardTerm("lin_vel_z_l2", -2.0),
        RewardTerm("ang_vel_xy_l2", -0.05),
        RewardTerm("joint_torques_l2", -0.0002),
        RewardTerm("joint_acc_l2", -2.5e-07),
        RewardTerm("action_rate_l2", -0.005),
        RewardTerm("feet_air_time", 0.25, threshold=0.5),
        RewardTerm("flat_orientation_l2", -2.5),
        RewardTerm("base_height_l2", -30.0, target_height_m=0.4),
    ),
}


class WalkingReward:
    """로봇 한 종류의 보상. 항목마다 계산에 쓸 관절의 번호를 미리 찾아 둔다."""

    def __init__(
        self, robot: WalkingRobot, joint_lower_limits: numpy.ndarray, joint_upper_limits: numpy.ndarray
    ) -> None:
        range_center = (joint_lower_limits + joint_upper_limits) / 2.0
        soft_half_range = SOFT_JOINT_LIMIT_RATIO * (joint_upper_limits - joint_lower_limits) / 2.0
        self.terms = TRAINING_REWARD_TERMS[robot.name]
        self.term_joints = []
        for term in self.terms:
            indices = find_matching_joint_indices(robot, term.joint_patterns)
            self.term_joints.append(
                TermJoints(
                    indices, (range_center - soft_half_range)[indices], (range_center + soft_half_range)[indices]
                )
            )

    def compute_total(self, state: StepState) -> numpy.ndarray:
        rewards = numpy.zeros(len(state.base_height_m))
        for term, joints in zip(self.terms, self.term_joints, strict=True):
            rewards += term.weight * REWARD_FUNCTIONS[term.name](state, term, joints)
        return rewards * CONTROL_TIMESTEP_S


def find_matching_joint_indices(robot: WalkingRobot, patterns: tuple[str, ...]) -> numpy.ndarray:
    indices = []
    for index, joint_name in enumerate(robot.joint_names):
        if any(re.fullmatch(pattern, joint_name) for pattern in patterns):
            indices.append(index)
    return numpy.array(indices)
