"""학습한 정책으로 G1을 기준 동작에 맞춰 움직인다.

학습은 MuJoCo Warp(GPU)에서 하고, 여기서는 보통의 MuJoCo(CPU)로 계산한다.
로봇의 모델과 관측의 차례는 학습한 과제(MuJoCo Playground 1.1.1의 G1WholeBodyTracking)와 같다. 1초에 50번 행동을 정하고,
그 사이에 물리를 0.005초씩 네 번 계산한다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from mujoco_playground.robots.g1.sim import device, scene

NAME_OF_THE_TORSO = "torso_link"
NAMES_OF_THE_ENDS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
NAMES_OF_THE_TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    NAME_OF_THE_TORSO,
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
PHYSICS_STEPS_FOR_ONE_ACTION = 4
SECONDS_OF_ONE_ACTION = 0.02
NUMBER_OF_AXES = 3
NUMBER_OF_VALUES_OF_THE_BASE = 7
NUMBER_OF_SPEEDS_OF_THE_BASE = 6
NUMBER_OF_JOINTS = len(device.JOINT_NAMES)

# 학습하는 과제가 '실패'로 보고 끝내는 한계와 같다.
LARGEST_ERROR_OF_A_HEIGHT = 0.25
LARGEST_ERROR_OF_THE_TILT = 0.8


@dataclass(frozen=True)
class ReferenceMotion:
    """기준 동작. bodies로 시작하는 배열의 둘째 축은 로봇 파일의 몸체 차례(세계를 뺌)다."""

    joints: numpy.ndarray
    speeds_of_the_joints: numpy.ndarray
    places_of_the_bodies: numpy.ndarray
    turns_of_the_bodies: numpy.ndarray
    speeds_of_the_bodies: numpy.ndarray
    spins_of_the_bodies: numpy.ndarray

    @property
    def number_of_frames(self) -> int:
        return len(self.joints)


def load_the_reference(path: Path) -> ReferenceMotion:
    """Playground의 csv_to_npz가 만든 파일을 읽는다."""
    with numpy.load(path) as arrays:
        return ReferenceMotion(
            joints=arrays["joint_pos"],
            speeds_of_the_joints=arrays["joint_vel"],
            places_of_the_bodies=arrays["body_pos_w"],
            turns_of_the_bodies=arrays["body_quat_w"],
            speeds_of_the_bodies=arrays["body_lin_vel_w"],
            spins_of_the_bodies=arrays["body_ang_vel_w"],
        )


def matrix_of(quaternion: numpy.ndarray) -> numpy.ndarray:
    matrix = numpy.zeros(NUMBER_OF_AXES * NUMBER_OF_AXES)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(NUMBER_OF_AXES, NUMBER_OF_AXES)


class G1ThatTracksAMotion:
    """로봇 하나를 기준 동작의 한 프레임에 세우고, 행동을 받아 한 걸음(0.02초)씩 나아간다."""

    def __init__(self, reference: ReferenceMotion, model: mujoco.MjModel | None = None) -> None:
        self.reference = reference
        self.model = model
        if model is None:
            self.model = scene.g1_scene_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.actuators = [self.model.actuator(name).id for name in device.JOINT_NAMES]
        self.torso = self.model.body(NAME_OF_THE_TORSO).id
        self.ends = [self.model.body(name).id for name in NAMES_OF_THE_ENDS]
        self.tracked = [self.model.body(name).id for name in NAMES_OF_THE_TRACKED_BODIES]
        self.middle_pose = numpy.array(device.KNEES_BENT_JOINT_POS)
        self.scale_of_an_action = numpy.array(device.ACTION_SCALE_VECTOR)
        self.speed_sensor = self.model.sensor(device.IMU_LIN_VEL_SENSOR).adr[0]
        self.spin_sensor = self.model.sensor(device.IMU_ANG_VEL_SENSOR).adr[0]
        self.frame = 0
        self.action_before = numpy.zeros(NUMBER_OF_JOINTS)

    def stand_at(self, frame: int) -> None:
        """기준 동작의 이 프레임과 같은 자세, 같은 빠르기로 놓는다."""
        mujoco.mj_resetData(self.model, self.data)
        self.frame = frame
        self.action_before = numpy.zeros(NUMBER_OF_JOINTS)
        quaternion = self.reference.turns_of_the_bodies[frame, 0]
        self.data.qpos[:NUMBER_OF_AXES] = self.reference.places_of_the_bodies[frame, 0]
        self.data.qpos[NUMBER_OF_AXES:NUMBER_OF_VALUES_OF_THE_BASE] = quaternion
        self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:] = self.reference.joints[frame]
        self.data.qvel[:NUMBER_OF_AXES] = self.reference.speeds_of_the_bodies[frame, 0]
        spin = matrix_of(quaternion).T @ self.reference.spins_of_the_bodies[frame, 0]
        self.data.qvel[NUMBER_OF_AXES:NUMBER_OF_SPEEDS_OF_THE_BASE] = spin
        self.data.qvel[NUMBER_OF_SPEEDS_OF_THE_BASE:] = self.reference.speeds_of_the_joints[frame]
        mujoco.mj_forward(self.model, self.data)

    def observation(self) -> numpy.ndarray:
        """정책이 받는 숫자 160개. 차례는 학습한 과제와 같다."""
        frame = min(self.frame, self.reference.number_of_frames - 1)
        turn = self.data.xmat[self.torso].reshape(NUMBER_OF_AXES, NUMBER_OF_AXES)
        place = self.reference.places_of_the_bodies[frame, self.torso - 1] - self.data.xpos[self.torso]
        turn_to_the_reference = turn.T @ matrix_of(self.reference.turns_of_the_bodies[frame, self.torso - 1])
        sensors = self.data.sensordata
        return numpy.concatenate(
            [
                self.reference.joints[frame],
                self.reference.speeds_of_the_joints[frame],
                turn.T @ place,
                turn_to_the_reference[:, :2].ravel(),
                sensors[self.speed_sensor : self.speed_sensor + NUMBER_OF_AXES],
                sensors[self.spin_sensor : self.spin_sensor + NUMBER_OF_AXES],
                self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:] - self.middle_pose,
                self.data.qvel[NUMBER_OF_SPEEDS_OF_THE_BASE:],
                self.action_before,
            ]
        )

    def act(self, action: numpy.ndarray) -> None:
        """정책의 행동을 관절의 목표로 바꿔 0.02초를 나아간다."""
        self.action_before = action.copy()
        self.go_to(self.middle_pose + self.scale_of_an_action * action)

    def go_to(self, targets: numpy.ndarray) -> None:
        """관절의 목표를 그대로 주고 0.02초를 나아간다."""
        self.data.ctrl[self.actuators] = targets
        for _ in range(PHYSICS_STEPS_FOR_ONE_ACTION):
            mujoco.mj_step(self.model, self.data)
        self.frame += 1

    def has_failed(self) -> bool:
        """학습하는 과제가 끝내는 때인가: 넘어졌거나, 손발이 기준에서 너무 벗어났다."""
        return self.has_fallen() or self.has_lost_a_hand_or_a_foot()

    def has_fallen(self) -> bool:
        """몸통의 높이나 기울기가 기준에서 너무 멀어졌는가."""
        frame = min(self.frame, self.reference.number_of_frames - 1)
        height_of_the_reference = self.reference.places_of_the_bodies[frame, self.torso - 1, 2]
        up_of_the_reference = matrix_of(self.reference.turns_of_the_bodies[frame, self.torso - 1])[2, 2]
        up_of_the_robot = self.data.xmat[self.torso].reshape(NUMBER_OF_AXES, NUMBER_OF_AXES)[2, 2]
        error_of_the_height = abs(self.data.xpos[self.torso, 2] - height_of_the_reference)
        error_of_the_tilt = abs(up_of_the_robot - up_of_the_reference)
        return bool(error_of_the_height > LARGEST_ERROR_OF_A_HEIGHT or error_of_the_tilt > LARGEST_ERROR_OF_THE_TILT)

    def has_lost_a_hand_or_a_foot(self) -> bool:
        """손이나 발의 높이가 기준에서 너무 멀어졌는가."""
        frame = min(self.frame, self.reference.number_of_frames - 1)
        numbers = [body - 1 for body in self.ends]
        heights_of_the_reference = self.reference.places_of_the_bodies[frame, numbers, 2]
        errors = numpy.abs(self.data.xpos[self.ends, 2] - heights_of_the_reference)
        return bool(numpy.any(errors > LARGEST_ERROR_OF_A_HEIGHT))

    def error_of_the_joints(self) -> float:
        """관절 각도의 어긋남(평균, 도)."""
        frame = min(self.frame, self.reference.number_of_frames - 1)
        difference = self.data.qpos[NUMBER_OF_VALUES_OF_THE_BASE:] - self.reference.joints[frame]
        return float(numpy.degrees(numpy.mean(numpy.abs(difference))))

    def error_of_the_places(self) -> float:
        """몸통에서 본 열네 몸체의 자리의 어긋남(평균, cm)."""
        frame = min(self.frame, self.reference.number_of_frames - 1)
        places = self.reference.places_of_the_bodies[frame]
        turn_of_the_reference = matrix_of(self.reference.turns_of_the_bodies[frame, self.torso - 1])
        turn_of_the_robot = self.data.xmat[self.torso].reshape(NUMBER_OF_AXES, NUMBER_OF_AXES)
        numbers = [body - 1 for body in self.tracked]
        seen_in_the_reference = (places[numbers] - places[self.torso - 1]) @ turn_of_the_reference
        seen_in_the_robot = (self.data.xpos[self.tracked] - self.data.xpos[self.torso]) @ turn_of_the_robot
        return float(100.0 * numpy.mean(numpy.linalg.norm(seen_in_the_robot - seen_in_the_reference, axis=1)))
