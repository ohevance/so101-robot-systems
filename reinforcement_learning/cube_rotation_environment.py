"""손으로 정육면체를 한 방향으로 계속 돌리는 과제의 시뮬레이션 환경. 환경 여러 개를 CPU의 스레드로 동시에 계산한다.

과제의 규칙은 MuJoCo Playground가 공개한 LEAP 손의 과제(LeapCubeRotateZAxis)와 같다.
- 보상: 한 스텝 동안 정육면체가 수직축을 중심으로 돌아간 각도(rad). 떨어뜨리면 벌점을 주고 에피소드를 끝낸다.
- 에피소드의 길이는 25초이고, 정책은 1초에 20번 명령을 낸다. 관절 각도에는 ±0.05rad의 잡음을 더한다. 공개된 과제의
  정책은 정육면체의 위치를 입력으로 받지 않는다. 여기서는 받지 않는 정책과, 카메라로 알 수 있는 만큼 받는 정책을 모두
  학습할 수 있다.
- 마찰, 무게, 모터의 값을 환경마다 다르게 바꾼다(도메인 랜덤화). 범위도 공개된 과제와 같다.
손마다 다른 것(모델, 처음 자세, 정육면체의 크기)은 rotation_hand.py에 모았다.

보상에서 바꾼 것이 하나 있다. 공개된 과제는 스텝이 끝날 때 센서로 읽은 회전 속도를 보상으로 쓴다. 이 보상은 실제로
돌리지 않고도 받을 수 있다. 모터의 힘이 센 ALLEX의 손은 정육면체를 빠르게 흔들어서, 센서를 읽는 순간에만 한쪽으로 돌게
했다. 읽은 속도로 계산하면 25초에 2.2바퀴였지만 실제로는 0.1바퀴였다. 그래서 스텝의 시작과 끝의 자세를 비교해서,
실제로 돌아간 각도를 보상으로 쓴다.

정책의 입력에 하나를 더했다. 1초마다 반복되는 주기 신호(phase)이고, 사인과 코사인 값 2개로 준다. 손가락을 떼었다가
다시 대는 일은 반복되는 동작이다. 그런데 정육면체를 올려놓았을 때 가장 많이 밀리는 관절도 LEAP 손은 0.007rad, ALLEX의
손은 0.001rad만 움직인다. 관절 각도의 잡음(±0.05rad)보다 작아서, 각도만으로는 지금이 손가락을 떼었을 때인지 댔을
때인지 알기 어렵다. 보행 학습에서 걸음의 주기 신호를 주는 것과 같다. 로봇이 스스로 만드는 값이어서 실제 손에서도 항상
알 수 있다.
"""

import copy
import os
from dataclasses import dataclass

import mujoco
import numpy
from mujoco import rollout
from rotation_hand import CUBE_NAME, TIP_FRICTION, RotationHand

CONTROL_PERIOD_S = 0.05
EPISODE_LENGTH_STEPS = 500
PHASE_PERIOD_STEPS = 20
PHASE_OBSERVATION_SIZE = 2
# 명령(action)의 값 1이 처음 자세에서 목표 각도를 얼마나 바꾸는가(rad).
ACTION_SCALE_RAD = 0.6
# 떨어뜨렸을 때의 벌점. 1초 동안 이 속도로 거꾸로 돌린 것과 같다(rad/s).
DROP_PENALTY_RADPS = 100.0
JOINT_ANGLE_NOISE_RAD = 0.05
# 카메라로 본 정육면체의 위치(m)와 기울기(rad)에 더하는 잡음.
CUBE_POSITION_NOISE_M = 0.005
CUBE_ORIENTATION_NOISE_RAD = 0.05
CUBE_OBSERVATION_SIZE = 7
QUARTER_TURNS_PER_REVOLUTION = 4
MIN_ROTATION_AXIS_LENGTH = 1e-12
INITIAL_POSE_NOISE_RAD = 0.1
MAX_INITIAL_CUBE_OFFSET_M = 0.01
# 1초에 한 바퀴보다 빠른 회전은 보상으로 주지 않는다. 힘이 센 손은 정육면체를 튕겨서 1초에 3바퀴 넘게 돌릴 수 있다.
# 그것을 그대로 보상으로 주면, 떨어뜨리기 직전의 빠른 회전으로 벌점의 대부분을 갚는다.
MAX_REWARDED_ROTATION_RAD = 2 * numpy.pi * CONTROL_PERIOD_S

# 값을 바꾼 손 모델의 수. 환경마다 모델을 하나씩 두면 메모리를 많이 쓰므로(ALLEX 손의 모델 하나가 7MB) 여러 환경이
# 나눠 쓴다.
RANDOMIZED_MODEL_COUNT = 64


@dataclass(frozen=True)
class RewardSettings:
    """보상을 계산하는 방법. 기본값이 이 저장소에서 쓰는 방법이다. 하나씩 바꿔서 학습하면 각각이 얼마나 도움이 됐는지
    알 수 있다."""

    # 참이면 스텝의 시작과 끝의 자세를 비교해서 실제로 돌아간 각도를 보상으로 쓴다. 거짓이면 공개된 과제처럼 스텝이
    # 끝날 때 센서로 읽은 회전 속도를 보상으로 쓴다.
    uses_actual_rotation: bool = True
    # 0이면 떨어뜨려도 벌점이 없고 에피소드만 끝난다.
    drop_penalty_radps: float = DROP_PENALTY_RADPS


DEFAULT_REWARD_SETTINGS = RewardSettings()


@dataclass(frozen=True)
class StepResult:
    """한 스텝의 결과. 배열의 원소 하나가 환경 하나다."""

    rewards: numpy.ndarray
    is_dropped: numpy.ndarray
    is_timed_out: numpy.ndarray
    revolutions: numpy.ndarray


def sample_random_quaternions(random_generator: numpy.random.Generator, count: int) -> numpy.ndarray:
    """모든 방향이 고르게 나오는 회전(쿼터니언)을 무작위로 만든다."""
    quaternions = random_generator.normal(size=(count, 4))
    return quaternions / numpy.linalg.norm(quaternions, axis=1, keepdims=True)


def compute_rotation_matrices(quaternions: numpy.ndarray) -> numpy.ndarray:
    """쿼터니언마다 회전 행렬을 계산한다. 행렬의 세 열이 정육면체의 세 축 방향이다."""
    real, first, second, third = quaternions.T
    return numpy.stack(
        [
            numpy.stack(
                [
                    1.0 - 2.0 * (second**2 + third**2),
                    2.0 * (first * second - third * real),
                    2.0 * (first * third + second * real),
                ],
                axis=1,
            ),
            numpy.stack(
                [
                    2.0 * (first * second + third * real),
                    1.0 - 2.0 * (first**2 + third**2),
                    2.0 * (second * third - first * real),
                ],
                axis=1,
            ),
            numpy.stack(
                [
                    2.0 * (first * third - second * real),
                    2.0 * (second * third + first * real),
                    1.0 - 2.0 * (first**2 + second**2),
                ],
                axis=1,
            ),
        ],
        axis=1,
    )


def compute_yaw_rotation_rad(quaternions_before: numpy.ndarray, quaternions_after: numpy.ndarray) -> numpy.ndarray:
    """두 자세(쿼터니언) 사이에 수직축을 중심으로 돌아간 각도(rad). 앞의 자세에서 뒤의 자세로 가는 가장 짧은 회전으로
    계산한다."""
    real_before, axis_before = quaternions_before[:, 0], quaternions_before[:, 1:]
    real_after, axis_after = quaternions_after[:, 0], quaternions_after[:, 1:]
    real = real_after * real_before + numpy.sum(axis_after * axis_before, axis=1)
    axis = real_before[:, None] * axis_after - real_after[:, None] * axis_before - numpy.cross(axis_after, axis_before)
    axis *= numpy.where(real < 0.0, -1.0, 1.0)[:, None]
    axis_length = numpy.linalg.norm(axis, axis=1)
    angle_rad = 2.0 * numpy.arctan2(axis_length, numpy.abs(real))
    return angle_rad * axis[:, 2] / numpy.maximum(axis_length, MIN_ROTATION_AXIS_LENGTH)


def compute_visible_cube_orientation(quaternions: numpy.ndarray, noise: numpy.ndarray) -> numpy.ndarray:
    """여섯 면이 모두 같은 정육면체를 보고 알 수 있는 방향만 계산한다.

    앞의 2개는 위를 향한 면이 기울어진 정도이고, 뒤의 2개는 위에서 볼 때 모서리가 향하는 방향이다. 정육면체는 90도를
    돌리면 똑같아 보이므로, 모서리의 각도를 4배 해서 코사인과 사인 값으로 나타낸다. noise는 정육면체마다 3개(rad)다.
    """
    axes = compute_rotation_matrices(quaternions)
    environment_indices = numpy.arange(len(axes))
    upward_axis_index = numpy.argmax(numpy.abs(axes[:, 2, :]), axis=1)
    upward_face_normals = (
        axes[environment_indices, :, upward_axis_index]
        * numpy.sign(axes[environment_indices, 2, upward_axis_index])[:, None]
    )
    side_axes = axes[environment_indices, :, (upward_axis_index + 1) % 3]
    side_angles_rad = numpy.arctan2(side_axes[:, 1], side_axes[:, 0]) + noise[:, 2]
    edge_phases_rad = QUARTER_TURNS_PER_REVOLUTION * side_angles_rad
    return numpy.stack(
        [
            upward_face_normals[:, 0] + noise[:, 0],
            upward_face_normals[:, 1] + noise[:, 1],
            numpy.cos(edge_phases_rad),
            numpy.sin(edge_phases_rad),
        ],
        axis=1,
    )


class HandModelRandomizer:
    """마찰, 무게, 모터의 값을 무작위로 바꾼 손 모델을 만든다. 범위는 LEAP 손의 공개된 과제와 같다."""

    def __init__(self, hand: RotationHand, model: mujoco.MjModel, random_generator: numpy.random.Generator) -> None:
        self.model = model
        self.random_generator = random_generator
        self.joint_count = hand.joint_count
        self.tip_geom_ids = list(hand.tip_geom_ids)
        self.cube_body_id = model.body(CUBE_NAME).id
        self.link_body_ids = [body for body in range(1, model.nbody) if body != self.cube_body_id]
        self.randomization_scale = 1.0
        self.scratch_data = mujoco.MjData(model)

    def sample_around(self, nominal: float, low: float, high: float, size: int | None = None) -> numpy.ndarray:
        """기준값 주변에서 값을 무작위로 고른다. randomization_scale이 1이면 low와 high 사이 전체에서 고르고, 0이면
        항상 기준값이다."""
        return nominal + self.randomization_scale * (self.random_generator.uniform(low, high, size) - nominal)

    def make_randomized_model(self) -> mujoco.MjModel:
        """움직임을 늦추는 힘(감쇠)이 LEAP 손의 모델에는 관절에, ALLEX의 모델에는 모터(kv)에 있다. 그래서 둘 다
        바꾼다.

        무게를 바꾸면 무게에서 나오는 상수도 다시 계산해야 한다(mj_setConst). 다시 계산하지 않으면 접촉의 세기가 이전
        무게를 기준으로 정해져서, 정육면체의 무게를 20%만 바꿔도 계산이 발산하고 가만히 있던 정육면체가 튕겨 나간다.
        """
        model = copy.copy(self.model)
        joint_count = self.joint_count
        joint_slice = slice(0, joint_count)
        model.geom_friction[self.tip_geom_ids, 0] = self.sample_around(TIP_FRICTION, 0.5, 1.0)
        cube_mass_scale = self.sample_around(1.0, 0.8, 1.2)
        model.body_mass[self.cube_body_id] *= cube_mass_scale
        model.body_inertia[self.cube_body_id] *= cube_mass_scale
        model.body_ipos[self.cube_body_id] += self.sample_around(0.0, -0.005, 0.005, 3)
        model.body_mass[self.link_body_ids] *= self.sample_around(1.0, 0.9, 1.1, len(self.link_body_ids))
        model.qpos0[joint_slice] += self.sample_around(0.0, -0.05, 0.05, joint_count)
        model.dof_frictionloss[joint_slice] *= self.sample_around(1.0, 0.5, 2.0, joint_count)
        model.dof_armature[joint_slice] *= self.sample_around(1.0, 1.0, 1.05, joint_count)
        model.dof_damping[joint_slice] *= self.sample_around(1.0, 0.8, 1.2, joint_count)
        stiffness_scale = self.sample_around(1.0, 0.8, 1.2, model.nu)
        model.actuator_gainprm[:, 0] *= stiffness_scale
        model.actuator_biasprm[:, 1] *= stiffness_scale
        model.actuator_biasprm[:, 2] *= self.sample_around(1.0, 0.8, 1.2, model.nu)
        mujoco.mj_setConst(model, self.scratch_data)
        return model


class ParallelCubeRotationEnvironment:
    """같은 과제를 하는 환경 여러 개. 에피소드가 끝난 환경은 이 클래스를 쓰는 쪽에서 reset으로 다시 시작시킨다."""

    def __init__(
        self,
        hand: RotationHand,
        environment_count: int,
        seed: int,
        *,
        randomization_scale: float = 1.0,
        thread_count: int | None = None,
        reward_settings: RewardSettings = DEFAULT_REWARD_SETTINGS,
    ) -> None:
        self.reward_settings = reward_settings
        self.hand = hand
        self.environment_count = environment_count
        self.home_targets_rad = numpy.array(hand.home_targets_rad)
        self.random_generator = numpy.random.default_rng(seed)
        self.model = copy.copy(hand.model)
        self.model.opt.timestep = hand.physics_timestep_s
        self.physics_steps_per_control_step = round(CONTROL_PERIOD_S / hand.physics_timestep_s)
        self.min_targets_rad, self.max_targets_rad = self.model.actuator_ctrlrange.T.copy()
        self.randomizer = HandModelRandomizer(hand, self.model, self.random_generator)
        self.models: list[mujoco.MjModel] = []
        self.randomize_models(randomization_scale)
        if thread_count is None:
            thread_count = len(os.sched_getaffinity(0))
        self.thread_scratch_data = [mujoco.MjData(self.model) for _ in range(thread_count)]

        # 상태 배열의 열은 [시간, qpos, qvel, ...]의 순서다.
        first_qpos_column = 1
        first_qvel_column = first_qpos_column + self.model.nq
        self.motor_position_columns = first_qpos_column + self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.qpos_columns = slice(first_qpos_column, first_qpos_column + self.model.nq)
        self.joint_velocity_columns = slice(first_qvel_column, first_qvel_column + hand.joint_count)
        self.first_cube_column = first_qpos_column + hand.joint_count
        state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.initial_cube_position = numpy.array(hand.initial_cube_position)
        self.states = numpy.zeros((environment_count, state_size))
        self.last_actions = numpy.zeros((environment_count, hand.motor_count))
        self.sensor_values = numpy.zeros((environment_count, self.model.nsensordata))
        self.episode_steps = numpy.zeros(environment_count, dtype=numpy.int64)
        self.phase_step = numpy.zeros(environment_count, dtype=numpy.int64)
        self.revolutions = numpy.zeros(environment_count)
        self.reset(numpy.arange(environment_count))

    def randomize_models(self, randomization_scale: float) -> None:
        """값을 바꾼 손 모델들을 새로 만들고, 환경마다 그 가운데 하나를 쓴다. randomization_scale이 0이면 모두 원래
        모델을 쓴다."""
        self.randomizer.randomization_scale = randomization_scale
        if randomization_scale == 0.0:
            self.models = [self.model] * self.environment_count
            return
        randomized_models = [
            self.randomizer.make_randomized_model() for _ in range(min(RANDOMIZED_MODEL_COUNT, self.environment_count))
        ]
        self.models = [randomized_models[index % len(randomized_models)] for index in range(self.environment_count)]

    def reset(self, indices: numpy.ndarray) -> None:
        """주어진 환경들을 처음 상태로 되돌린다. 손의 자세에는 잡음을 조금 더하고, 정육면체는 무작위 방향으로 손
        위에서 떨어뜨린다."""
        reset_count = len(indices)
        pose_noise_rad = INITIAL_POSE_NOISE_RAD * self.random_generator.normal(
            size=(reset_count, self.hand.motor_count)
        )
        initial_poses_rad = numpy.clip(
            self.home_targets_rad + pose_noise_rad, self.min_targets_rad, self.max_targets_rad
        )
        cube_offsets_m = self.random_generator.uniform(
            -MAX_INITIAL_CUBE_OFFSET_M, MAX_INITIAL_CUBE_OFFSET_M, (reset_count, 3)
        )
        states = numpy.zeros((reset_count, self.states.shape[1]))
        states[:, self.qpos_columns] = self.model.qpos0
        states[:, self.motor_position_columns] = initial_poses_rad
        first_cube_column = self.first_cube_column
        states[:, first_cube_column : first_cube_column + 3] = self.initial_cube_position + cube_offsets_m
        states[:, first_cube_column + 3 : first_cube_column + 7] = sample_random_quaternions(
            self.random_generator, reset_count
        )
        self.states[indices] = states
        self.last_actions[indices] = 0.0
        self.episode_steps[indices] = 0
        self.phase_step[indices] = self.random_generator.integers(0, PHASE_PERIOD_STEPS, reset_count)
        self.revolutions[indices] = 0.0

    def get_sensor_values(self, sensor_name: str) -> numpy.ndarray:
        sensor = self.model.sensor(sensor_name)
        first_column = int(sensor.adr[0])
        return self.sensor_values[:, first_column : first_column + int(sensor.dim[0])]

    def step(self, actions: numpy.ndarray) -> StepResult:
        """명령(-1~1)대로 한 스텝을 진행한다. 명령은 처음 자세의 목표 각도에 더할 변화량이다."""
        actions = numpy.clip(actions, -1.0, 1.0)
        joint_targets_rad = self.home_targets_rad + ACTION_SCALE_RAD * actions
        joint_targets_rad = numpy.clip(joint_targets_rad, self.min_targets_rad, self.max_targets_rad)
        states, sensor_values = rollout.rollout(
            self.models,
            self.thread_scratch_data,
            self.states,
            numpy.repeat(joint_targets_rad[:, None], self.physics_steps_per_control_step, axis=1),
            persistent_pool=True,
        )
        first_cube_column = self.first_cube_column
        rotation_rad = compute_yaw_rotation_rad(
            self.states[:, first_cube_column + 3 : first_cube_column + 7],
            states[:, -1, first_cube_column + 3 : first_cube_column + 7],
        )
        # 물리 계산이 발산하면(예: 손가락 사이에 끼인 정육면체가 튕겨 나갈 때) MuJoCo가 그 환경을 처음 상태로 되돌리고
        # 시간도 0이 된다.
        is_diverged = states[:, -1, 0] < self.states[:, 0]
        self.states = states[:, -1].copy()
        self.sensor_values = sensor_values[:, -1].copy()
        self.last_actions = actions
        self.episode_steps += 1
        self.phase_step = (self.phase_step + 1) % PHASE_PERIOD_STEPS
        rotation_rad = numpy.where(is_diverged, 0.0, rotation_rad)
        is_dropped = is_diverged | (self.states[:, first_cube_column + 2] < self.hand.drop_height_m)
        self.revolutions += rotation_rad / (2 * numpy.pi)
        return StepResult(
            rewards=self.compute_rewarded_rotation_rad(rotation_rad)
            - self.reward_settings.drop_penalty_radps * CONTROL_PERIOD_S * is_dropped,
            is_dropped=is_dropped,
            is_timed_out=self.episode_steps >= EPISODE_LENGTH_STEPS,
            revolutions=self.revolutions.copy(),
        )

    def compute_rewarded_rotation_rad(self, rotation_rad: numpy.ndarray) -> numpy.ndarray:
        """보상으로 줄 회전 각도(rad)를 계산한다. rotation_rad는 이 스텝에 실제로 돌아간 각도다."""
        rewarded_rotation_rad = rotation_rad
        if not self.reward_settings.uses_actual_rotation:
            rewarded_rotation_rad = self.get_sensor_values("cube_angvel")[:, 2] * CONTROL_PERIOD_S
        return numpy.clip(rewarded_rotation_rad, -MAX_REWARDED_ROTATION_RAD, MAX_REWARDED_ROTATION_RAD)

    def build_observations(self) -> numpy.ndarray:
        """정책의 입력을 만든다: 잡음을 더한 관절 각도, 직전에 보낸 명령, 주기 신호. 모두 실제 손에서도 알 수 있는
        값이다.

        마지막 7개는 카메라로 본 정육면체다. 정육면체를 보지 않고 학습하는 정책에는 이 7개를 빼고 준다.
        """
        joint_angles_rad = self.states[:, self.motor_position_columns]
        noise = self.random_generator.uniform(-JOINT_ANGLE_NOISE_RAD, JOINT_ANGLE_NOISE_RAD, joint_angles_rad.shape)
        phases_rad = 2 * numpy.pi * self.phase_step[:, None] / PHASE_PERIOD_STEPS
        phase_values = [numpy.sin(phases_rad), numpy.cos(phases_rad)]
        return numpy.concatenate(
            [joint_angles_rad + noise, self.last_actions, *phase_values, self.observe_cube()], axis=1
        )

    def observe_cube(self) -> numpy.ndarray:
        """카메라로 본 정육면체: 처음 위치에서 옮겨 간 거리(3개)와 방향(4개)."""
        first_cube_column = self.first_cube_column
        position_errors_m = self.random_generator.uniform(
            -CUBE_POSITION_NOISE_M, CUBE_POSITION_NOISE_M, (self.environment_count, 3)
        )
        orientation_errors_rad = self.random_generator.uniform(
            -CUBE_ORIENTATION_NOISE_RAD, CUBE_ORIENTATION_NOISE_RAD, (self.environment_count, 3)
        )
        positions_m = (
            self.states[:, first_cube_column : first_cube_column + 3] - self.initial_cube_position + position_errors_m
        )
        return numpy.concatenate(
            [
                positions_m,
                compute_visible_cube_orientation(
                    self.states[:, first_cube_column + 3 : first_cube_column + 7], orientation_errors_rad
                ),
            ],
            axis=1,
        )

    def build_privileged_observations(self) -> numpy.ndarray:
        """크리틱(critic)만 학습할 때 받는 값: 잡음이 없는 관절 각도와 속도, 정육면체의 위치와 방향과 속도, 손끝의
        위치."""
        first_cube_column = self.first_cube_column
        cube_poses = self.states[:, first_cube_column : first_cube_column + 7].copy()
        cube_poses[:, :3] -= self.initial_cube_position
        tip_positions = [
            self.get_sensor_values(name) - self.initial_cube_position for name in self.hand.tip_position_sensors
        ]
        return numpy.concatenate(
            [
                self.states[:, self.motor_position_columns],
                self.states[:, self.joint_velocity_columns],
                cube_poses,
                self.get_sensor_values("cube_linvel"),
                self.get_sensor_values("cube_angvel"),
                *tip_positions,
            ],
            axis=1,
        )
