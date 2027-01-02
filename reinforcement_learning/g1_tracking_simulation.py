"""학습한 정책으로 G1이 기준 동작을 따라 하게 한다.

학습은 MuJoCo Warp(GPU)에서 하고, 여기서는 일반 MuJoCo(CPU)로 계산한다. 로봇의 모델과 관측의 순서는 학습한 과제(MuJoCo
Playground 1.1.1의 G1WholeBodyTracking)와 같다. 명령은 1초에 50번 정하고, 그 사이에 물리를 0.005초씩 4번 계산한다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from mujoco_playground.robots.g1.sim import device, scene

TORSO_BODY_NAME = "torso_link"
END_EFFECTOR_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    TORSO_BODY_NAME,
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
PHYSICS_STEPS_PER_ACTION = 4
CONTROL_PERIOD_S = 0.02
AXIS_COUNT = 3
BASE_POSE_SIZE = 7
BASE_VELOCITY_SIZE = 6
JOINT_COUNT = len(device.JOINT_NAMES)

# 학습하는 과제가 실패로 판단하고 에피소드를 끝내는 기준과 같다.
MAX_HEIGHT_ERROR_M = 0.25
MAX_TILT_ERROR = 0.8


@dataclass(frozen=True)
class ReferenceMotion:
    """기준 동작. body로 시작하는 배열의 둘째 축은 로봇 모델의 몸체 순서다(세계를 나타내는 몸체 0번은 뺀다)."""

    joint_angles_rad: numpy.ndarray
    joint_velocities_radps: numpy.ndarray
    body_positions_m: numpy.ndarray
    body_quaternions: numpy.ndarray
    body_linear_velocities_mps: numpy.ndarray
    body_angular_velocities_radps: numpy.ndarray

    @property
    def frame_count(self) -> int:
        return len(self.joint_angles_rad)


def load_reference_motion(path: Path) -> ReferenceMotion:
    """Playground의 csv_to_npz가 만든 파일을 읽는다."""
    with numpy.load(path) as arrays:
        return ReferenceMotion(
            joint_angles_rad=arrays["joint_pos"],
            joint_velocities_radps=arrays["joint_vel"],
            body_positions_m=arrays["body_pos_w"],
            body_quaternions=arrays["body_quat_w"],
            body_linear_velocities_mps=arrays["body_lin_vel_w"],
            body_angular_velocities_radps=arrays["body_ang_vel_w"],
        )


def convert_quaternion_to_matrix(quaternion: numpy.ndarray) -> numpy.ndarray:
    matrix = numpy.zeros(AXIS_COUNT * AXIS_COUNT)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(AXIS_COUNT, AXIS_COUNT)


class G1TrackingSimulation:
    """로봇 하나를 기준 동작의 한 프레임에 놓고, 명령을 받아서 한 스텝(0.02초)씩 진행한다."""

    def __init__(self, reference: ReferenceMotion, model: mujoco.MjModel | None = None) -> None:
        self.reference = reference
        self.model = model
        if model is None:
            self.model = scene.g1_scene_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.actuator_ids = [self.model.actuator(name).id for name in device.JOINT_NAMES]
        self.torso_body_id = self.model.body(TORSO_BODY_NAME).id
        self.end_effector_body_ids = [self.model.body(name).id for name in END_EFFECTOR_BODY_NAMES]
        self.tracked_body_ids = [self.model.body(name).id for name in TRACKED_BODY_NAMES]
        self.default_joint_angles_rad = numpy.array(device.KNEES_BENT_JOINT_POS)
        self.action_scale = numpy.array(device.ACTION_SCALE_VECTOR)
        self.linear_velocity_address = self.model.sensor(device.IMU_LIN_VEL_SENSOR).adr[0]
        self.angular_velocity_address = self.model.sensor(device.IMU_ANG_VEL_SENSOR).adr[0]
        self.frame = 0
        self.previous_action = numpy.zeros(JOINT_COUNT)

    def reset_to_frame(self, frame: int) -> None:
        """기준 동작의 이 프레임과 자세와 속도를 같게 놓는다."""
        mujoco.mj_resetData(self.model, self.data)
        self.frame = frame
        self.previous_action = numpy.zeros(JOINT_COUNT)
        quaternion = self.reference.body_quaternions[frame, 0]
        self.data.qpos[:AXIS_COUNT] = self.reference.body_positions_m[frame, 0]
        self.data.qpos[AXIS_COUNT:BASE_POSE_SIZE] = quaternion
        self.data.qpos[BASE_POSE_SIZE:] = self.reference.joint_angles_rad[frame]
        self.data.qvel[:AXIS_COUNT] = self.reference.body_linear_velocities_mps[frame, 0]
        angular_velocity_radps = (
            convert_quaternion_to_matrix(quaternion).T @ self.reference.body_angular_velocities_radps[frame, 0]
        )
        self.data.qvel[AXIS_COUNT:BASE_VELOCITY_SIZE] = angular_velocity_radps
        self.data.qvel[BASE_VELOCITY_SIZE:] = self.reference.joint_velocities_radps[frame]
        mujoco.mj_forward(self.model, self.data)

    def build_observation(self) -> numpy.ndarray:
        """정책의 입력 160개를 만든다. 순서는 학습한 과제와 같다."""
        frame = min(self.frame, self.reference.frame_count - 1)
        torso_rotation = self.data.xmat[self.torso_body_id].reshape(AXIS_COUNT, AXIS_COUNT)
        torso_offset_m = (
            self.reference.body_positions_m[frame, self.torso_body_id - 1] - self.data.xpos[self.torso_body_id]
        )
        rotation_to_reference = torso_rotation.T @ convert_quaternion_to_matrix(
            self.reference.body_quaternions[frame, self.torso_body_id - 1]
        )
        sensor_data = self.data.sensordata
        return numpy.concatenate(
            [
                self.reference.joint_angles_rad[frame],
                self.reference.joint_velocities_radps[frame],
                torso_rotation.T @ torso_offset_m,
                rotation_to_reference[:, :2].ravel(),
                sensor_data[self.linear_velocity_address : self.linear_velocity_address + AXIS_COUNT],
                sensor_data[self.angular_velocity_address : self.angular_velocity_address + AXIS_COUNT],
                self.data.qpos[BASE_POSE_SIZE:] - self.default_joint_angles_rad,
                self.data.qvel[BASE_VELOCITY_SIZE:],
                self.previous_action,
            ]
        )

    def apply_action(self, action: numpy.ndarray) -> None:
        """정책의 명령을 관절의 목표 각도로 바꿔서 0.02초를 진행한다."""
        self.previous_action = action.copy()
        self.apply_joint_targets(self.default_joint_angles_rad + self.action_scale * action)

    def apply_joint_targets(self, joint_targets_rad: numpy.ndarray) -> None:
        """관절의 목표 각도를 그대로 모터에 보내고 0.02초를 진행한다."""
        self.data.ctrl[self.actuator_ids] = joint_targets_rad
        for _ in range(PHYSICS_STEPS_PER_ACTION):
            mujoco.mj_step(self.model, self.data)
        self.frame += 1

    def has_failed(self) -> bool:
        """학습하는 과제가 실패로 판단하는 상태인가. 넘어졌거나, 손이나 발이 기준 동작에서 너무 벗어난 상태다."""
        return self.has_fallen() or self.has_limb_deviated()

    def has_fallen(self) -> bool:
        """몸통의 높이나 기울기가 기준 동작과 너무 다른가."""
        frame = min(self.frame, self.reference.frame_count - 1)
        reference_height_m = self.reference.body_positions_m[frame, self.torso_body_id - 1, 2]
        reference_up_component = convert_quaternion_to_matrix(
            self.reference.body_quaternions[frame, self.torso_body_id - 1]
        )[2, 2]
        robot_up_component = self.data.xmat[self.torso_body_id].reshape(AXIS_COUNT, AXIS_COUNT)[2, 2]
        height_error_m = abs(self.data.xpos[self.torso_body_id, 2] - reference_height_m)
        tilt_error = abs(robot_up_component - reference_up_component)
        return bool(height_error_m > MAX_HEIGHT_ERROR_M or tilt_error > MAX_TILT_ERROR)

    def has_limb_deviated(self) -> bool:
        """손이나 발의 높이가 기준 동작과 너무 다른가."""
        frame = min(self.frame, self.reference.frame_count - 1)
        body_indices = [body - 1 for body in self.end_effector_body_ids]
        reference_heights_m = self.reference.body_positions_m[frame, body_indices, 2]
        errors_m = numpy.abs(self.data.xpos[self.end_effector_body_ids, 2] - reference_heights_m)
        return bool(numpy.any(errors_m > MAX_HEIGHT_ERROR_M))

    def compute_joint_error_deg(self) -> float:
        """기준 동작과의 관절 각도의 차이(평균)를 계산한다."""
        frame = min(self.frame, self.reference.frame_count - 1)
        difference_rad = self.data.qpos[BASE_POSE_SIZE:] - self.reference.joint_angles_rad[frame]
        return float(numpy.degrees(numpy.mean(numpy.abs(difference_rad))))

    def compute_body_position_error_cm(self) -> float:
        """몸통에서 본 몸체 14개의 위치가 기준 동작과 얼마나 다른지(평균) 계산한다."""
        frame = min(self.frame, self.reference.frame_count - 1)
        body_positions_m = self.reference.body_positions_m[frame]
        reference_torso_rotation = convert_quaternion_to_matrix(
            self.reference.body_quaternions[frame, self.torso_body_id - 1]
        )
        robot_torso_rotation = self.data.xmat[self.torso_body_id].reshape(AXIS_COUNT, AXIS_COUNT)
        body_indices = [body - 1 for body in self.tracked_body_ids]
        reference_positions_m = (
            body_positions_m[body_indices] - body_positions_m[self.torso_body_id - 1]
        ) @ reference_torso_rotation
        robot_positions_m = (
            self.data.xpos[self.tracked_body_ids] - self.data.xpos[self.torso_body_id]
        ) @ robot_torso_rotation
        return float(100.0 * numpy.mean(numpy.linalg.norm(robot_positions_m - reference_positions_m, axis=1)))
