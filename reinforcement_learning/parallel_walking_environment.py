"""같은 로봇 여러 대를 MuJoCo에서 동시에 시뮬레이션하는 환경(environment). 추가 학습에 쓴다.

물리 계산은 CPU 스레드들이 나눠서 한다. 로봇 한 대를 시뮬레이션하는 mujoco_walking_simulation.py와 같은 관측을 만들고,
넘어졌다고 판정하는 시점도 같다(테스트가 두 결과를 비교한다). 다른 점은 네 가지다.
  1. 학습할 때와 같은 보상(reward)을 계산한다.
  2. 몸통의 무게가 로봇마다 다르다.
  3. 명령(action)이 모터에 늦게 도착하는 스텝 수(지연)가 에피소드마다 다르다.
  4. 바닥이 울퉁불퉁한 정도가 에피소드마다 다르다.
정책은 지연이 몇 스텝인지, 바닥이 어떤 모양인지를 입력으로 받지 않는다. 직전에 보낸 명령들과 관절의 움직임을 보고
알아내야 한다.
"""

import copy
import math
import os
from dataclasses import dataclass, replace

import mujoco
import numpy
from convex_hull_meshes import replace_meshes_with_convex_hulls
from cube_rotation_environment import compute_rotation_matrices
from mujoco import rollout
from mujoco_walking_simulation import (
    BASE_DOF_COUNT,
    COMMAND_RESAMPLING_PERIOD_S,
    CONTROL_TIMESTEP_S,
    EPISODE_DURATION_S,
    FALL_HEIGHT_RATIO,
    HEADING_CONTROL_STIFFNESS,
    INITIAL_VELOCITY_RANGE,
    MAX_ACTION_DELAY_STEPS,
    MAX_PUSH_INTERVAL_S,
    MAX_YAW_RATE_RADPS,
    MIN_PUSH_INTERVAL_S,
    STANDING_COMMAND_PROBABILITY,
    SimulationSettings,
    add_training_noise,
    apply_settings,
    build_robot_spec,
)
from uneven_terrain import FLOOR_GEOM_NAME, MAX_SPAWN_OFFSET_M, find_max_terrain_height
from walking_rewards import FootContactState, StepState, WalkingReward
from walking_robots import WalkingRobot

EPISODE_STEPS = round(EPISODE_DURATION_S / CONTROL_TIMESTEP_S)
COMMAND_RESAMPLING_STEPS = round(COMMAND_RESAMPLING_PERIOD_S / CONTROL_TIMESTEP_S)
# 에피소드를 짧게 끝내는 로봇의 에피소드 길이(스텝). 2~4초에 해당한다. 로봇마다 무작위로 하나씩 고른다.
# 길이를 서로 다르게 하는 것은 로봇들이 한꺼번에 다시 출발하지 않게 하려는 것이다.
MIN_SHORT_EPISODE_STEPS, MAX_SHORT_EPISODE_STEPS = 100, 200
# Isaac Lab에서 학습할 때 몸통의 무게에 곱한 배율의 범위(로그 눈금에서 고르게 무작위). 여기서는 이 범위를 8단계로 나눠
# 로봇들에게 차례로 준다.
MIN_TRUNK_MASS_SCALE, MAX_TRUNK_MASS_SCALE = 0.8, 1.25
TRUNK_MASS_VARIANT_COUNT = 8
CONTACT_FORCE_THRESHOLD_N = 1.0  # 발에 걸린 힘이 이 값(N)보다 커야 발이 바닥을 디딘 것으로 본다
CONTACT_SAMPLING_PERIOD_S = 0.005
TRUNK_CONTACT_SENSOR_NAME = "trunk_floor_contact"
# 접촉 센서가 힘을 계산하는 방식을 정하는 번호(MuJoCo의 reduce="netforce"). 그 몸체에 걸린 접촉 힘을 모두 더한다.
CONTACT_REDUCE_NET_FORCE = 3


@dataclass(frozen=True)
class StepResult:
    """한 스텝의 결과. 배열의 첫 번째 축이 로봇(환경)의 번호다."""

    rewards: numpy.ndarray
    has_fallen: numpy.ndarray
    is_timed_out: numpy.ndarray
    velocity_error_mps: numpy.ndarray


def build_training_model(robot: WalkingRobot, settings: SimulationSettings) -> mujoco.MjModel:
    """학습에 쓸 모델을 만든다.

    화면에 보이기만 하는 모양은 빼고, 센서를 단다: 발에 걸리는 힘, 발의 속도, 몸통이 바닥에 닿았는지.
    """
    spec = build_robot_spec(robot, settings.terrain_height_m)
    spec.compiler.discardvisual = True
    replace_meshes_with_convex_hulls(spec)
    foot_object_type = mujoco.mjtObj.mjOBJ_BODY
    if spec.body(robot.foot_names[0]) is None:
        foot_object_type = mujoco.mjtObj.mjOBJ_GEOM
    net_force_parameters = [1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), CONTACT_REDUCE_NET_FORCE, 1]
    for foot_name in robot.foot_names:
        spec.add_sensor(
            name=f"{foot_name}_contact_force",
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=foot_object_type,
            objname=foot_name,
            intprm=net_force_parameters,
        )
        spec.add_sensor(
            name=f"{foot_name}_linear_velocity",
            type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
            objtype=foot_object_type,
            objname=foot_name,
        )
    spec.add_sensor(
        name=TRUNK_CONTACT_SENSOR_NAME,
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=robot.trunk_body_name,
        reftype=mujoco.mjtObj.mjOBJ_GEOM,
        refname=FLOOR_GEOM_NAME,
        intprm=[1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND), 0, 1],
    )
    model = spec.compile()
    apply_settings(model, robot, settings)
    return model


def build_trunk_mass_variants(robot: WalkingRobot, model: mujoco.MjModel) -> list[mujoco.MjModel]:
    variants = []
    for mass_scale in numpy.geomspace(MIN_TRUNK_MASS_SCALE, MAX_TRUNK_MASS_SCALE, TRUNK_MASS_VARIANT_COUNT):
        variant = copy.copy(model)
        apply_settings(variant, robot, SimulationSettings(trunk_mass_scale=float(mass_scale)))
        variants.append(variant)
    return variants


class FootContactTracker:
    """발마다 바닥을 디딘 시간과 공중에 떠 있던 시간을 측정한다. 학습할 때의 접촉 센서와 같은 간격(5ms)으로 확인한다."""

    def __init__(self, environment_count: int, foot_count: int) -> None:
        self.contact_time_s, self.air_time_s = (
            numpy.zeros((environment_count, foot_count)),
            numpy.zeros((environment_count, foot_count)),
        )
        self.last_contact_time_s, self.last_air_time_s = (
            numpy.zeros((environment_count, foot_count)),
            numpy.zeros((environment_count, foot_count)),
        )

    def reset(self, environment_ids: numpy.ndarray) -> None:
        for timers in (self.contact_time_s, self.air_time_s, self.last_contact_time_s, self.last_air_time_s):
            timers[environment_ids] = 0.0

    def update(self, is_in_contact: numpy.ndarray) -> None:
        """is_in_contact의 모양(shape)은 (로봇 수, 발 수)이다."""
        air_time_s = self.air_time_s + CONTACT_SAMPLING_PERIOD_S
        contact_time_s = self.contact_time_s + CONTACT_SAMPLING_PERIOD_S
        has_landed = is_in_contact & (self.air_time_s > 0.0)
        has_lifted = ~is_in_contact & (self.contact_time_s > 0.0)
        self.last_air_time_s = numpy.where(has_landed, air_time_s, self.last_air_time_s)
        self.last_contact_time_s = numpy.where(has_lifted, contact_time_s, self.last_contact_time_s)
        self.air_time_s = numpy.where(is_in_contact, 0.0, air_time_s)
        self.contact_time_s = numpy.where(is_in_contact, contact_time_s, 0.0)

    def make_contact_state(self, sliding_speeds_mps: numpy.ndarray) -> FootContactState:
        is_in_contact = self.contact_time_s > 0.0
        half_sampling_period = 0.5 * CONTACT_SAMPLING_PERIOD_S
        return FootContactState(
            is_in_contact=is_in_contact,
            has_just_landed=is_in_contact & (self.contact_time_s < CONTROL_TIMESTEP_S + half_sampling_period),
            contact_time_s=self.contact_time_s,
            air_time_s=self.air_time_s,
            last_contact_time_s=self.last_contact_time_s,
            last_air_time_s=self.last_air_time_s,
            sliding_speeds_mps=sliding_speeds_mps,
        )


class BatchedVelocityCommand:
    """로봇마다 걸으라고 주는 속도.

    mujoco_walking_simulation.py의 VelocityCommand와 같은 일을 로봇 여러 대에 한꺼번에 한다.
    """

    def __init__(self, robot: WalkingRobot, environment_count: int, random_generator: numpy.random.Generator) -> None:
        self.robot = robot
        self.random_generator = random_generator
        self.linear_velocity_mps = numpy.zeros((environment_count, 2))
        self.target_headings_rad = numpy.zeros(environment_count)
        self.is_standing = numpy.zeros(environment_count, dtype=bool)

    def resample(self, environment_ids: numpy.ndarray) -> None:
        count = len(environment_ids)
        self.linear_velocity_mps[environment_ids, 0] = self.random_generator.uniform(
            *self.robot.forward_velocity_range_mps, count
        )
        self.linear_velocity_mps[environment_ids, 1] = self.random_generator.uniform(
            *self.robot.lateral_velocity_range_mps, count
        )
        self.target_headings_rad[environment_ids] = self.random_generator.uniform(-math.pi, math.pi, count)
        self.is_standing[environment_ids] = self.random_generator.random(count) < STANDING_COMMAND_PROBABILITY

    def compute_target_velocity(self, current_headings_rad: numpy.ndarray) -> numpy.ndarray:
        heading_error_rad = (self.target_headings_rad - current_headings_rad + math.pi) % (2.0 * math.pi) - math.pi
        yaw_rates = numpy.clip(HEADING_CONTROL_STIFFNESS * heading_error_rad, -MAX_YAW_RATE_RADPS, MAX_YAW_RATE_RADPS)
        target_velocities = numpy.concatenate([self.linear_velocity_mps, yaw_rates[:, None]], axis=1)
        target_velocities[self.is_standing] = 0.0
        return target_velocities


class ParallelWalkingEnvironment:
    """동시에 시뮬레이션하는 로봇들. 에피소드가 끝난 로봇은 이 클래스를 쓰는 쪽에서 reset()으로 다시 출발시킨다."""

    def __init__(
        self,
        robot: WalkingRobot,
        environment_count: int,
        seed: int,
        settings: SimulationSettings,
        *,
        max_action_delay_steps: int = 0,
        terrain_heights_m: tuple[float, ...] = (0.0,),
        initial_velocity_range: float = INITIAL_VELOCITY_RANGE,
        short_episode_fraction: float = 0.0,
        thread_count: int | None = None,
    ) -> None:
        """terrain_heights_m: 바닥 종류마다의 높이 차이(m). 에피소드마다 0번부터 max_terrain_level번까지 가운데 하나를
        무작위로 고른다.

        initial_velocity_range: 출발할 때 몸통에 주는 초기 속도의 최댓값(m/s, rad/s). 여섯 방향마다 따로 무작위로
        정한다.
        short_episode_fraction: 전체 로봇 가운데 이 비율만큼은 2~4초마다 다시 출발시킨다. 출발 직후의 상황을 더 자주
        학습하게 하려는 것이다.
        """
        self.robot = robot
        self.environment_count = environment_count
        self.settings = settings
        self.max_action_delay_steps = max_action_delay_steps
        self.random_generator = numpy.random.default_rng(seed)
        self.terrain_heights_m = numpy.array(terrain_heights_m)
        self.initial_velocity_range = initial_velocity_range
        self.max_terrain_level = 0
        self.terrain_levels = numpy.zeros(environment_count, dtype=numpy.int64)
        models = [
            build_training_model(robot, replace(settings, terrain_height_m=terrain_height_m))
            for terrain_height_m in terrain_heights_m
        ]
        self.model = models[0]
        # 바닥 종류마다, 몸통의 무게마다 모델을 하나씩 만들어 둔다.
        self.models_by_terrain_level = [build_trunk_mass_variants(robot, model) for model in models]
        self.models = [
            self.models_by_terrain_level[0][environment_id % TRUNK_MASS_VARIANT_COUNT]
            for environment_id in range(environment_count)
        ]
        if thread_count is None:
            thread_count = len(os.sched_getaffinity(0))
        self.thread_data = [mujoco.MjData(self.model) for _ in range(thread_count)]
        self.physics_steps_per_control_step = round(CONTROL_TIMESTEP_S / self.model.opt.timestep)
        self.physics_steps_per_contact_sample = round(CONTACT_SAMPLING_PERIOD_S / self.model.opt.timestep)

        model_joints = [self.model.joint(name) for name in robot.joint_names]
        joint_qpos_addresses = numpy.array([joint.qposadr[0] for joint in model_joints])
        joint_dof_addresses = numpy.array([joint.dofadr[0] for joint in model_joints])
        # 상태 배열은 [시간, qpos, qvel] 순서다. qpos와 qvel의 맨 앞에 몸통의 위치와 속도가 있다.
        self.qpos_start, self.qvel_start = 1, 1 + self.model.nq
        self.joint_position_columns = self.qpos_start + joint_qpos_addresses
        self.joint_velocity_columns = self.qvel_start + joint_dof_addresses
        self.default_joint_positions = numpy.array(robot.default_joint_positions)
        joint_limits = self.model.jnt_range[[joint.id for joint in model_joints]]
        self.reward = WalkingReward(robot, joint_limits[:, 0], joint_limits[:, 1])
        self.base_center_of_mass = self.model.body(robot.base_body_name).ipos.copy()
        self.joint_stiffness, self.joint_damping = numpy.array(robot.joint_stiffness), numpy.array(robot.joint_damping)
        self.torque_limits = self.model.actuator_forcerange[:, 1].copy()

        state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.states = numpy.zeros((environment_count, state_size))
        # 최근에 보낸 명령들. 맨 앞(0번)이 직전에 보낸 명령이다.
        self.action_history = numpy.zeros((environment_count, MAX_ACTION_DELAY_STEPS + 1, len(model_joints)))
        self.action_delay_steps = numpy.zeros(environment_count, dtype=numpy.int64)
        self.episode_steps = numpy.zeros(environment_count, dtype=numpy.int64)
        self.episode_step_limits = numpy.full(environment_count, EPISODE_STEPS)
        short_episode_count = round(short_episode_fraction * environment_count)
        self.episode_step_limits[:short_episode_count] = self.random_generator.integers(
            MIN_SHORT_EPISODE_STEPS, MAX_SHORT_EPISODE_STEPS, short_episode_count, endpoint=True
        )
        self.next_push_step = numpy.zeros(environment_count, dtype=numpy.int64)
        self.foot_contact_tracker = FootContactTracker(environment_count, len(robot.foot_names))
        self.velocity_command = BatchedVelocityCommand(robot, environment_count, self.random_generator)
        self.reset(numpy.arange(environment_count))

    def reset(self, environment_ids: numpy.ndarray, terrain_levels: numpy.ndarray | None = None) -> None:
        """그 로봇들을 출발 상태로 되돌린다.

        방향은 무작위로 정하고, 몸통에 초기 속도를 무작위로 준다.
        terrain_levels(바닥 종류의 번호)를 주지 않으면 무작위로 고른다.
        """
        count = len(environment_ids)
        headings_rad = self.random_generator.uniform(-math.pi, math.pi, count)
        states = numpy.zeros((count, self.states.shape[1]))
        if len(self.terrain_heights_m) > 1:
            if terrain_levels is None:
                terrain_levels = self.random_generator.integers(0, self.max_terrain_level + 1, count)
            self.assign_terrain(environment_ids, terrain_levels)
        states[:, self.qpos_start + 2] = self.robot.initial_base_height_m
        states[:, self.qpos_start + 3] = numpy.cos(headings_rad / 2.0)
        states[:, self.qpos_start + 6] = numpy.sin(headings_rad / 2.0)
        states[:, self.joint_position_columns] = self.default_joint_positions
        states[:, self.qvel_start : self.qvel_start + BASE_DOF_COUNT] = self.random_generator.uniform(
            -self.initial_velocity_range, self.initial_velocity_range, (count, BASE_DOF_COUNT)
        )
        if len(self.terrain_heights_m) > 1:
            # 바닥의 모양이 위치마다 다르므로, 에피소드마다 다른 위치에서 출발한다.
            max_offset = MAX_SPAWN_OFFSET_M
            start = self.qpos_start
            positions_xy = self.random_generator.uniform(-max_offset, max_offset, (count, 2))
            states[:, start : start + 2] = positions_xy
            states[:, start + 2] += find_max_terrain_height(
                positions_xy, self.terrain_heights_m[self.terrain_levels[environment_ids]]
            )
        self.states[environment_ids] = states
        self.action_history[environment_ids] = 0.0
        self.episode_steps[environment_ids] = 0
        self.foot_contact_tracker.reset(environment_ids)
        self.velocity_command.resample(environment_ids)
        self.resample_action_delay(environment_ids)
        self.next_push_step[environment_ids] = self.sample_push_interval_steps(count)
        self.target_velocities = self.velocity_command.compute_target_velocity(self.compute_headings_rad())

    def assign_terrain(self, environment_ids: numpy.ndarray, terrain_levels: numpy.ndarray) -> None:
        """그 로봇들에게 바닥 종류를 정해 준다. 몸통의 무게는 바꾸지 않는다."""
        self.terrain_levels[environment_ids] = terrain_levels
        for environment_id, terrain_level in zip(environment_ids, terrain_levels, strict=True):
            self.models[environment_id] = self.models_by_terrain_level[terrain_level][
                environment_id % TRUNK_MASS_VARIANT_COUNT
            ]

    def resample_action_delay(self, environment_ids: numpy.ndarray) -> None:
        self.action_delay_steps[environment_ids] = self.random_generator.integers(
            0, self.max_action_delay_steps + 1, len(environment_ids)
        )

    def sample_push_interval_steps(self, count: int) -> numpy.ndarray:
        intervals_s = self.random_generator.uniform(MIN_PUSH_INTERVAL_S, MAX_PUSH_INTERVAL_S, count)
        return numpy.ceil(intervals_s / CONTROL_TIMESTEP_S).astype(numpy.int64)

    def get_base_rotations(self) -> numpy.ndarray:
        start = self.qpos_start + 3
        return compute_rotation_matrices(self.states[:, start : start + 4])

    def compute_headings_rad(self) -> numpy.ndarray:
        rotations = self.get_base_rotations()
        return numpy.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])

    def compute_base_velocities(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """몸통 무게중심의 속도와 몸통의 회전 속도. 둘 다 몸통을 기준으로 한 좌표계의 값이다."""
        start = self.qvel_start
        linear_velocity_in_world_frame = self.states[:, start : start + 3]
        angular_velocity = self.states[:, start + 3 : start + 6]
        linear_velocity = numpy.einsum("rij,ri->rj", self.get_base_rotations(), linear_velocity_in_world_frame)
        return linear_velocity + numpy.cross(angular_velocity, self.base_center_of_mass), angular_velocity

    def compute_relative_joint_positions(self) -> numpy.ndarray:
        return self.states[:, self.joint_position_columns] - self.default_joint_positions

    def make_observations(self, *, adds_noise: bool = True) -> numpy.ndarray:
        """정책에 넣을 관측을 만든다.

        로봇 한 대일 때(mujoco_walking_simulation.py)와 같은 순서이고, 끝에 그 이전에 보낸 명령들이 붙는다.
        """
        linear_velocity, angular_velocity = self.compute_base_velocities()
        projected_gravity = -self.get_base_rotations()[:, 2, :]
        last_action = self.action_history[:, 0]
        joint_velocities = self.states[:, self.joint_velocity_columns]
        observation_parts = [
            linear_velocity,
            angular_velocity,
            projected_gravity,
            self.target_velocities,
            self.compute_relative_joint_positions(),
            joint_velocities,
            last_action,
        ]
        if adds_noise:
            observation_parts = add_training_noise(observation_parts, self.random_generator)
        action_history = self.action_history[:, 1:MAX_ACTION_DELAY_STEPS].reshape(self.environment_count, -1)
        return numpy.concatenate([*observation_parts, action_history], axis=1)

    def step(self, actions: numpy.ndarray) -> StepResult:
        previous_actions = self.action_history[:, 0].copy()
        self.action_history = numpy.concatenate([actions[:, None], self.action_history[:, :-1]], axis=1)
        applied_actions = self.action_history[numpy.arange(self.environment_count), self.action_delay_steps]
        joint_targets = self.default_joint_positions + self.robot.action_scale * applied_actions
        states, sensor_data = rollout.rollout(
            self.models,
            self.thread_data,
            self.states,
            numpy.repeat(joint_targets[:, None], self.physics_steps_per_control_step, axis=1),
            persistent_pool=True,
        )
        # 물리 계산이 불안정해져 값이 망가지면 MuJoCo가 그 로봇을 처음 상태로 되돌린다. 이때 시간도 0으로 돌아가므로,
        # 시간이 줄어든 것을 보고 알아낸다.
        has_diverged = states[:, -1, 0] < self.states[:, 0]
        self.states = states[:, -1].copy()
        self.episode_steps += 1
        has_fallen = has_diverged | self.detect_falls(sensor_data[:, -1])
        state = self.compute_step_state(states, sensor_data, joint_targets, actions, previous_actions, has_fallen)
        rewards = numpy.where(has_diverged, 0.0, self.reward.compute_total(state))
        velocity_error = numpy.linalg.norm(self.target_velocities[:, :2] - state.base_linear_velocity[:, :2], axis=1)
        self.resample_commands_and_push()
        return StepResult(rewards, has_fallen, self.episode_steps >= self.episode_step_limits, velocity_error)

    def detect_falls(self, sensor_data: numpy.ndarray) -> numpy.ndarray:
        is_too_low = self.states[:, self.qpos_start + 2] < (FALL_HEIGHT_RATIO * self.robot.initial_base_height_m)
        return is_too_low | (sensor_data[:, self.model.sensor(TRUNK_CONTACT_SENSOR_NAME).adr[0]] > 0.0)

    def resample_commands_and_push(self) -> None:
        """10초마다 걸으라고 주는 속도와 지연을 무작위로 새로 고르고, 밀 때가 된 로봇을 민다.

        그다음, 로봇이 지금 향한 방향에 맞춰 로봇에게 줄 속도(target_velocities)를 다시 계산해 둔다.
        """
        resampled_ids = numpy.flatnonzero(self.episode_steps % COMMAND_RESAMPLING_STEPS == 0)
        self.velocity_command.resample(resampled_ids)
        self.resample_action_delay(resampled_ids)
        pushed_ids = numpy.flatnonzero(self.episode_steps >= self.next_push_step)
        max_push_velocity = self.settings.push_velocity_mps
        self.states[pushed_ids, self.qvel_start : self.qvel_start + 2] += self.random_generator.uniform(
            -max_push_velocity, max_push_velocity, (len(pushed_ids), 2)
        )
        self.next_push_step[pushed_ids] += self.sample_push_interval_steps(len(pushed_ids))
        self.target_velocities = self.velocity_command.compute_target_velocity(self.compute_headings_rad())

    def update_foot_contacts(self, sensor_data: numpy.ndarray) -> FootContactState:
        foot_speeds = []
        contact_flags = []
        for foot_name in self.robot.foot_names:
            start = self.model.sensor(f"{foot_name}_contact_force").adr[0]
            contact_flags.append(
                numpy.linalg.norm(sensor_data[:, :, start : start + 3], axis=2) > CONTACT_FORCE_THRESHOLD_N
            )
            start = self.model.sensor(f"{foot_name}_linear_velocity").adr[0]
            foot_speeds.append(numpy.linalg.norm(sensor_data[:, -1, start : start + 2], axis=1))
        foot_contacts = numpy.stack(contact_flags, axis=2)
        sample_interval = self.physics_steps_per_contact_sample
        for sample in range(sample_interval - 1, sensor_data.shape[1], sample_interval):
            self.foot_contact_tracker.update(foot_contacts[:, sample])
        return self.foot_contact_tracker.make_contact_state(numpy.stack(foot_speeds, axis=1))

    def compute_step_state(
        self,
        states: numpy.ndarray,
        sensor_data: numpy.ndarray,
        joint_targets: numpy.ndarray,
        actions: numpy.ndarray,
        previous_actions: numpy.ndarray,
        has_fallen: numpy.ndarray,
    ) -> StepState:
        """보상을 계산하는 데 필요한 값들을 모은다."""
        linear_velocity, angular_velocity = self.compute_base_velocities()
        rotations = self.get_base_rotations()
        velocity_in_world_frame = numpy.einsum("rij,rj->ri", rotations, linear_velocity)
        headings_rad = numpy.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
        forward_velocity = (
            numpy.cos(headings_rad) * velocity_in_world_frame[:, 0]
            + numpy.sin(headings_rad) * velocity_in_world_frame[:, 1]
        )
        lateral_velocity = (
            numpy.cos(headings_rad) * velocity_in_world_frame[:, 1]
            - numpy.sin(headings_rad) * velocity_in_world_frame[:, 0]
        )
        joint_positions = self.states[:, self.joint_position_columns]
        joint_velocities = self.states[:, self.joint_velocity_columns]
        previous_joint_velocities = states[:, -1 - self.physics_steps_per_contact_sample, self.joint_velocity_columns]
        joint_torques = self.joint_stiffness * (joint_targets - joint_positions) - self.joint_damping * joint_velocities
        return StepState(
            base_height_m=self.states[:, self.qpos_start + 2],
            base_linear_velocity=linear_velocity,
            velocity_in_heading_frame=numpy.stack([forward_velocity, lateral_velocity], axis=1),
            base_angular_velocity=angular_velocity,
            yaw_rate_in_world_frame=numpy.einsum("rj,rj->r", rotations[:, 2, :], angular_velocity),
            projected_gravity=-rotations[:, 2, :],
            target_velocity=self.target_velocities,
            joint_positions=joint_positions,
            relative_joint_positions=joint_positions - self.default_joint_positions,
            joint_accelerations=(joint_velocities - previous_joint_velocities) / CONTACT_SAMPLING_PERIOD_S,
            joint_torques=numpy.clip(joint_torques, -self.torque_limits, self.torque_limits),
            action=actions,
            last_action=previous_actions,
            foot_contacts=self.update_foot_contacts(sensor_data),
            has_fallen=has_fallen,
        )
