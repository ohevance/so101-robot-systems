"""실제 팔이 받은 명령을 시뮬레이션의 팔에 그대로 주고, 두 팔의 각도와 손끝의 위치가 얼마나 다른지 측정한다.

에피소드의 첫 각도에서 시작해 끝까지 명령만 준다. 중간에 실제 각도로 되돌리지 않으므로, 모터의 값이 틀리면 차이가
나타난다. 팔만 있는 모델로 한다. 책상과 블록은 없고, 접촉은 계산하지 않는다.
그래서 블록을 쥔 집게는 비교하지 않고, 팔의 관절 5개만 비교한다.
"""

import os

import mujoco
import numpy
from joint_records_of_the_follower import ARM_JOINT_COUNT, JointRecord
from motors_of_the_so101 import MotorValues, put_the_motors_into
from mujoco import rollout
from so101_table_environment import PHYSICS_STEPS_PER_CONTROL_STEP, SECONDS_OF_ONE_PHYSICS_STEP
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, SO101_MODEL_FILE

# 팔을 다 접으면 실제 팔꿈치는 93.1도에서 멈춘다(명령은 96도까지 간다). 로봇 모델의 한계는 96.8도다.
# 그대로 두면 쉬는 자세의 차이가 모터 값의 차이로 계산되므로, 비교하는 모든 시뮬레이션에서 실제 팔이 멈추는 각도를
# 쓴다.
ELBOW_NAME = "elbow_flex"
FOLDED_ELBOW_LIMIT_RAD = numpy.deg2rad(93.1)
CENTIMETERS_PER_METER = 100.0


def build_arm_model() -> mujoco.MjModel:
    specification = mujoco.MjSpec.from_file(str(SO101_MODEL_FILE))
    specification.compiler.discardvisual = True
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    model.jnt_range[model.joint(ELBOW_NAME).id, 1] = FOLDED_ELBOW_LIMIT_RAD
    return model


class RecordReplay:
    """기록들을 한꺼번에 재생한다. 기록마다 CPU 스레드 하나가 맡는다."""

    def __init__(self, records: list[JointRecord], thread_count: int | None = None) -> None:
        if thread_count is None:
            thread_count = len(os.sched_getaffinity(0))
        self.records = records
        self.model = build_arm_model()
        self.thread_data = [mujoco.MjData(self.model) for _ in range(thread_count)]
        self.state_kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.max_command_count = max(len(record.commands) for record in records)
        self.initial_states = numpy.stack([self.make_initial_state(record) for record in records])

    def make_initial_state(self, record: JointRecord) -> numpy.ndarray:
        data = self.thread_data[0]
        mujoco.mj_resetData(self.model, data)
        data.qpos[:] = record.measured[0]
        state = numpy.zeros(mujoco.mj_stateSize(self.model, self.state_kind))
        mujoco.mj_getState(self.model, data, state, self.state_kind)
        return state

    def make_controls(self, record: JointRecord, delay_physics_steps: int) -> numpy.ndarray:
        """물리 계산마다의 명령. 늦게 도착하는 만큼 뒤로 밀고, 짧은 기록은 마지막 명령으로 채운다."""
        commanded_steps = self.max_command_count - 1
        commands = numpy.concatenate(
            [record.commands, numpy.repeat(record.commands[-1:], self.max_command_count - len(record.commands), axis=0)]
        )[:commanded_steps]
        controls = numpy.repeat(commands, PHYSICS_STEPS_PER_CONTROL_STEP, axis=0)
        initial_commands = numpy.repeat(record.measured[:1], delay_physics_steps, axis=0)
        return numpy.concatenate([initial_commands, controls])[: len(controls)]

    def replay_with_motors(self, motors: MotorValues) -> list[numpy.ndarray]:
        """그 모터 값으로 재생한 각도. 기록마다 하나이고 형태(shape)는 기록의 measured와 같다."""
        put_the_motors_into(self.model, motors)
        controls = numpy.stack([self.make_controls(record, motors.delay_physics_steps) for record in self.records])
        states, _ = rollout.rollout(self.model, self.thread_data, self.initial_states, controls, persistent_pool=True)
        # 상태의 배열은 [시간, qpos, qvel, ...]의 순서다.
        positions_after_commands = states[:, PHYSICS_STEPS_PER_CONTROL_STEP - 1 :: PHYSICS_STEPS_PER_CONTROL_STEP]
        positions_after_commands = positions_after_commands[:, :, 1 : 1 + self.model.nq]
        angles = []
        for index, record in enumerate(self.records):
            is_after_first = positions_after_commands[index, : len(record.commands) - 1]
            angles.append(numpy.concatenate([record.measured[:1], is_after_first]))
        return angles

    def compute_errors_deg(self, angles: list[numpy.ndarray]) -> numpy.ndarray:
        """모든 기록의 모든 스텝에서, 팔 관절 5개의 (시뮬레이션 - 실제) 각도 차이."""
        errors_cm = []
        for simulated, record in zip(angles, self.records, strict=True):
            errors_cm.append((simulated - record.measured)[:, :ARM_JOINT_COUNT])
        return numpy.rad2deg(numpy.concatenate(errors_cm))

    def compute_hand_positions(self, angles: numpy.ndarray) -> numpy.ndarray:
        """각도에서 정기구학으로 구한 손끝의 위치(m)."""
        data = self.thread_data[0]
        positions = numpy.zeros((len(angles), 3))
        for step, step_positions in enumerate(angles):
            data.qpos[:] = step_positions
            mujoco.mj_kinematics(self.model, data)
            positions[step] = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        return positions

    def compute_hand_errors_cm(self, angles: list[numpy.ndarray]) -> numpy.ndarray:
        distances = []
        for simulated, record in zip(angles, self.records, strict=True):
            difference = self.compute_hand_positions(simulated) - self.compute_hand_positions(record.measured)
            distances.append(numpy.linalg.norm(difference, axis=1))
        return numpy.concatenate(distances) * CENTIMETERS_PER_METER


def compute_root_mean_square(values: numpy.ndarray) -> float:
    return float(numpy.sqrt(numpy.mean(values**2)))
