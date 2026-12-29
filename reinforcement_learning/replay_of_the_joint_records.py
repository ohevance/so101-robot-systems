"""실제 팔이 받은 명령을 시뮬레이션의 팔에 그대로 주고, 두 팔의 각도와 손끝의 자리가 얼마나 다른지 잰다.

에피소드의 첫 각도에서 시작해 끝까지 명령만 준다. 중간에 실제 각도로 되돌리지 않으므로, 모터의 값이 틀리면 드러난다.
팔만 있는 모델로 한다. 책상과 블록은 없고, 닿는 것은 계산하지 않는다.
그래서 블록을 쥔 집게는 견주지 않고, 팔의 관절 다섯만 견준다.
"""

import os

import mujoco
import numpy
from joint_records_of_the_follower import NUMBER_OF_ARM_JOINTS, JointRecord
from motors_of_the_so101 import MotorValues, put_the_motors_into
from mujoco import rollout
from so101_table_environment import PHYSICS_STEPS_PER_CONTROL_STEP, SECONDS_OF_ONE_PHYSICS_STEP
from so101_table_scene import FILE_OF_THE_SO101_MODEL, NAME_OF_THE_GRIPPER_SITE

# 팔을 다 접으면 실제 팔꿈치는 93.1도에서 멈춘다(명령은 96도까지 간다). 로봇 파일의 한계는 96.8도다.
# 그대로 두면 쉬는 자세의 차이가 모터의 차이로 잡히므로, 견주는 모든 시뮬레이션에서 실제 팔이 멈추는 곳을 쓴다.
NAME_OF_THE_ELBOW = "elbow_flex"
ANGLE_WHERE_THE_FOLDED_ELBOW_STOPS = numpy.deg2rad(93.1)
CENTIMETERS_PER_METER = 100.0


def model_of_the_arm_alone() -> mujoco.MjModel:
    specification = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
    specification.compiler.discardvisual = True
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    model.jnt_range[model.joint(NAME_OF_THE_ELBOW).id, 1] = ANGLE_WHERE_THE_FOLDED_ELBOW_STOPS
    return model


class ReplayOfTheRecords:
    """기록들을 한꺼번에 다시 돌린다. 기록마다 CPU 스레드 하나가 맡는다."""

    def __init__(self, records: list[JointRecord], number_of_threads: int | None = None) -> None:
        if number_of_threads is None:
            number_of_threads = len(os.sched_getaffinity(0))
        self.records = records
        self.model = model_of_the_arm_alone()
        self.scratch_of_the_threads = [mujoco.MjData(self.model) for _ in range(number_of_threads)]
        self.kind_of_the_state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.longest = max(len(record.commands) for record in records)
        self.states_at_the_start = numpy.stack([self.state_at_the_start_of(record) for record in records])

    def state_at_the_start_of(self, record: JointRecord) -> numpy.ndarray:
        data = self.scratch_of_the_threads[0]
        mujoco.mj_resetData(self.model, data)
        data.qpos[:] = record.measured[0]
        state = numpy.zeros(mujoco.mj_stateSize(self.model, self.kind_of_the_state))
        mujoco.mj_getState(self.model, data, state, self.kind_of_the_state)
        return state

    def controls_of(self, record: JointRecord, physics_steps_of_the_delay: int) -> numpy.ndarray:
        """물리 계산마다의 명령. 늦게 닿는 만큼 뒤로 밀고, 짧은 기록은 마지막 명령으로 채운다."""
        steps_with_a_command = self.longest - 1
        commands = numpy.concatenate(
            [record.commands, numpy.repeat(record.commands[-1:], self.longest - len(record.commands), axis=0)]
        )[:steps_with_a_command]
        controls = numpy.repeat(commands, PHYSICS_STEPS_PER_CONTROL_STEP, axis=0)
        before_the_first = numpy.repeat(record.measured[:1], physics_steps_of_the_delay, axis=0)
        return numpy.concatenate([before_the_first, controls])[: len(controls)]

    def angles_with(self, motors: MotorValues) -> list[numpy.ndarray]:
        """그 모터로 다시 돌린 각도. 기록마다 하나이고 모양은 기록의 measured와 같다."""
        put_the_motors_into(self.model, motors)
        controls = numpy.stack([self.controls_of(record, motors.physics_steps_of_the_delay) for record in self.records])
        states, _ = rollout.rollout(
            self.model, self.scratch_of_the_threads, self.states_at_the_start, controls, persistent_pool=True
        )
        # 상태의 배열은 [시간, qpos, qvel, ...]의 순서다.
        angles_after_each_command = states[:, PHYSICS_STEPS_PER_CONTROL_STEP - 1 :: PHYSICS_STEPS_PER_CONTROL_STEP]
        angles_after_each_command = angles_after_each_command[:, :, 1 : 1 + self.model.nq]
        angles = []
        for index, record in enumerate(self.records):
            after_the_first = angles_after_each_command[index, : len(record.commands) - 1]
            angles.append(numpy.concatenate([record.measured[:1], after_the_first]))
        return angles

    def errors_in_degrees(self, angles: list[numpy.ndarray]) -> numpy.ndarray:
        """모든 기록의 모든 스텝에서, 팔의 관절 다섯의 (시뮬레이션 - 실제)."""
        errors = []
        for simulated, record in zip(angles, self.records, strict=True):
            errors.append((simulated - record.measured)[:, :NUMBER_OF_ARM_JOINTS])
        return numpy.rad2deg(numpy.concatenate(errors))

    def places_of_the_hand(self, angles: numpy.ndarray) -> numpy.ndarray:
        """각도에서 정기구학으로 구한 손끝의 자리(m)."""
        data = self.scratch_of_the_threads[0]
        places = numpy.zeros((len(angles), 3))
        for step, angles_of_the_step in enumerate(angles):
            data.qpos[:] = angles_of_the_step
            mujoco.mj_kinematics(self.model, data)
            places[step] = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        return places

    def errors_of_the_hand_in_centimeters(self, angles: list[numpy.ndarray]) -> numpy.ndarray:
        distances = []
        for simulated, record in zip(angles, self.records, strict=True):
            difference = self.places_of_the_hand(simulated) - self.places_of_the_hand(record.measured)
            distances.append(numpy.linalg.norm(difference, axis=1))
        return numpy.concatenate(distances) * CENTIMETERS_PER_METER


def root_mean_square(values: numpy.ndarray) -> float:
    return float(numpy.sqrt(numpy.mean(values**2)))
