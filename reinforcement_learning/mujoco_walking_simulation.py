"""Isaac Lab에서 학습한 보행 정책을 MuJoCo(CPU)의 다른 로봇 모델에서 실행한다.

정책은 다시 학습시키지 않는다. 정책에는 학습할 때와 같은 관측(observation)을 같은 순서로 넣는다: 몸통의 속도와 기울기,
걸으라고 준 속도, 관절의 각도와 속도, 직전에 보낸 명령(action). 정책이 낸 명령은 학습할 때와 같은 모터 설정값으로
관절에 보낸다. 정책은 0.02초마다 실행하고, 물리 계산은 0.005초마다 한다(바닥을 단단하게 설정하면 0.0025초마다).

걸으라고 주는 속도도 학습할 때와 같다. 10초마다 앞뒤 속도와 좌우 속도를 무작위로 새로 고르고, 회전 속도는 목표 방향까지
남은 각도의 절반으로 한다. 50번에 한 번은 제자리에 서 있으라고 한다.
몸통이 바닥에 닿거나, 몸통의 높이가 출발할 때의 35%보다 낮아지면 넘어진 것으로 본다.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
import torch
from uneven_terrain import MAX_SPAWN_OFFSET_M, add_uneven_terrain, find_max_terrain_height
from walking_robots import WalkingRobot

CONTROL_TIMESTEP_S = 0.02
PHYSICS_TIMESTEP_S = 0.005
# MuJoCo의 기본 설정에서는 발이 바닥에 닿으면 바닥이 0.02초에 걸쳐 발을 밀어낸다. 그동안 발이 바닥에 조금 파고든다.
# 학습할 때의 바닥은 훨씬 단단했다. 버티는 힘(강성)이 160,000, 움직임을 늦추는 힘(감쇠)이 1,100이었고, 물리 계산은
# 2.5ms마다 했다(params/env.yaml). 그 값을 MuJoCo에 그대로 넣으면 계산이 불안정해져 로봇이 튀어 오른다.
# 그래서 바닥이 밀어내는 시간은 계산이 안정적인 0.005초로 하고, 물리 계산의 간격은 학습할 때와 같은 2.5ms로 한다.
STIFF_CONTACT_TIME_CONSTANT_S = 0.005
STIFF_CONTACT_PHYSICS_TIMESTEP_S = 0.0025
EPISODE_DURATION_S = 20.0
COMMAND_RESAMPLING_PERIOD_S = 10.0
STANDING_COMMAND_PROBABILITY = 0.02
HEADING_CONTROL_STIFFNESS = 0.5
MAX_YAW_RATE_RADPS = 1.0
INITIAL_VELOCITY_RANGE = 0.5
MIN_PUSH_INTERVAL_S, MAX_PUSH_INTERVAL_S = 10.0, 15.0
FALL_HEIGHT_RATIO = 0.35
BASE_DOF_COUNT = 6
# 평가할 지연(delay)의 최댓값(단위: 스텝). 지연을 넣어 학습한 정책은 직전에 보낸 명령을 이 개수만큼 입력으로 받는다.
# 그러면 아직 모터에 도착하지 않은 명령이 모두 입력에 들어간다.
MAX_ACTION_DELAY_STEPS = 3
FLOOR_BODY_ID = 0
GRAVITY_DIRECTION = numpy.array([0.0, 0.0, -1.0])

# 학습할 때 관측에 넣은 잡음의 크기(이 값 안에서 고르게 무작위). 순서대로 몸통의 속도, 몸통의 회전 속도, 기울기,
# 관절의 각도, 관절의 속도다.
LINEAR_VELOCITY_NOISE, ANGULAR_VELOCITY_NOISE, PROJECTED_GRAVITY_NOISE = 0.1, 0.2, 0.05
JOINT_POSITION_NOISE, JOINT_VELOCITY_NOISE = 0.01, 1.5


@dataclass(frozen=True)
class SimulationSettings:
    """시뮬레이션의 설정. 모델이나 평가 조건에서 바꿀 값을 적는다. 아무것도 적지 않으면 모델에 적힌 그대로다."""

    push_velocity_mps: float = 0.0  # 걷는 도중에 로봇을 밀 때 몸통에 더하는 속도의 최댓값(m/s). 앞뒤와 좌우로 민다
    floor_friction: float | None = None
    trunk_mass_scale: float = 1.0
    joint_damping: float | None = None  # N·m·s/rad
    uses_stiff_contact: bool = False
    action_delay_steps: int = 0  # 정책이 보낸 명령이 모터에 늦게 도착하는 스텝 수
    adds_sensor_noise: bool = False
    terrain_height_m: float = 0.0  # 바닥에서 가장 낮은 곳과 가장 높은 곳의 높이 차이(m). 0이면 평평한 바닥


DEFAULT_SETTINGS = SimulationSettings()


@dataclass(frozen=True)
class EpisodeResult:
    has_fallen: bool
    duration_s: float
    velocity_error_mps: float  # 명령한 속도와 실제 속도의 차이를 에피소드 동안 평균한 값(m/s)
    yaw_rate_error_radps: float


@dataclass(frozen=True)
class EpisodeFrame:
    """한 스텝의 기록. 영상을 만들 때 쓴다."""

    qpos: numpy.ndarray
    target_velocity: numpy.ndarray
    base_velocity: numpy.ndarray
    was_just_pushed: bool


def build_robot_spec(robot: WalkingRobot, terrain_height_m: float = 0.0) -> mujoco.MjSpec:
    """Menagerie의 로봇 모델에서 모터만 학습할 때의 모터로 바꾼다.

    모터의 최대 토크는 두 모델에 적힌 값 가운데 작은 쪽을 쓴다.
    """
    spec = mujoco.MjSpec.from_file(str(robot.scene_path))
    model_limits = read_model_torque_limits(spec.compile())
    for old_actuator in list(spec.actuators):
        spec.delete(old_actuator)
    actuator_values = zip(
        robot.joint_names, robot.joint_stiffness, robot.joint_damping, robot.torque_limits, strict=True
    )
    for joint_name, stiffness, damping, torque_limit in actuator_values:
        limit = min(torque_limit, model_limits[joint_name])
        actuator_spec = spec.add_actuator(name=joint_name, target=joint_name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator_spec.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator_spec.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator_spec.gainprm[0] = stiffness
        actuator_spec.biasprm[1] = -stiffness
        actuator_spec.biasprm[2] = -damping
        actuator_spec.forcelimited = True
        actuator_spec.forcerange = [-limit, limit]
    spec.option.timestep = PHYSICS_TIMESTEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if terrain_height_m > 0.0:
        add_uneven_terrain(spec, terrain_height_m)
    return spec


def build_model(robot: WalkingRobot, settings: SimulationSettings) -> mujoco.MjModel:
    model = build_robot_spec(robot, settings.terrain_height_m).compile()
    apply_settings(model, robot, settings)
    return model


def read_model_torque_limits(model: mujoco.MjModel) -> dict[str, float]:
    """모델에 적힌 모터마다의 최대 토크(N·m). 모터의 종류에 따라 값이 적힌 곳이 다르다."""
    torque_limits = {}
    for actuator_id in range(model.nu):
        joint_name = model.joint(model.actuator_trnid[actuator_id, 0]).name
        torque_limits[joint_name] = float(model.actuator_ctrlrange[actuator_id, 1])
        if model.actuator_forcelimited[actuator_id]:
            torque_limits[joint_name] = float(model.actuator_forcerange[actuator_id, 1])
    return torque_limits


def apply_settings(model: mujoco.MjModel, robot: WalkingRobot, settings: SimulationSettings) -> None:
    if settings.floor_friction is not None:
        # MuJoCo는 맞닿은 두 물체의 마찰 가운데 큰 값을 쓴다. 그래서 로봇과 바닥의 마찰을 함께 바꾼다.
        model.geom_friction[:, 0] = settings.floor_friction
    if settings.joint_damping is not None:
        model.dof_damping[BASE_DOF_COUNT:] = settings.joint_damping
    if settings.uses_stiff_contact:
        model.geom_solref[:, 0] = STIFF_CONTACT_TIME_CONSTANT_S
        model.opt.timestep = STIFF_CONTACT_PHYSICS_TIMESTEP_S
    if settings.trunk_mass_scale != 1.0:
        trunk_body_id = model.body(robot.trunk_body_name).id
        model.body_mass[trunk_body_id] *= settings.trunk_mass_scale
        model.body_inertia[trunk_body_id] *= settings.trunk_mass_scale
        # 무게를 바꿨으므로, MuJoCo가 무게로부터 미리 계산해 둔 값들을 다시 계산한다.
        mujoco.mj_setConst(model, mujoco.MjData(model))


class VelocityCommand:
    """로봇에게 걸으라고 주는 속도. Isaac Lab과 같은 방식이다.

    앞뒤 속도, 좌우 속도, 목표 방향을 무작위로 고르고, 가끔은 제자리에 서 있으라고 한다.
    """

    def __init__(self, robot: WalkingRobot, random_generator: numpy.random.Generator) -> None:
        self.robot = robot
        self.random_generator = random_generator
        self.resample()

    def resample(self) -> None:
        forward_velocity = self.random_generator.uniform(*self.robot.forward_velocity_range_mps)
        lateral_velocity = self.random_generator.uniform(*self.robot.lateral_velocity_range_mps)
        self.linear_velocity_mps = numpy.array([forward_velocity, lateral_velocity])
        self.target_heading_rad = float(self.random_generator.uniform(-math.pi, math.pi))
        self.is_standing = bool(self.random_generator.random() < STANDING_COMMAND_PROBABILITY)

    def compute_target_velocity(self, current_heading_rad: float) -> numpy.ndarray:
        """로봇이 지금 향한 방향(rad)에서 로봇에게 줄 속도 세 개: 앞뒤 속도, 좌우 속도, 회전 속도."""
        if self.is_standing:
            return numpy.zeros(3)
        heading_error_rad = (self.target_heading_rad - current_heading_rad + math.pi) % (2.0 * math.pi) - math.pi
        yaw_rate = numpy.clip(HEADING_CONTROL_STIFFNESS * heading_error_rad, -MAX_YAW_RATE_RADPS, MAX_YAW_RATE_RADPS)
        return numpy.array([*self.linear_velocity_mps, yaw_rate])


class WalkingSimulation:
    """MuJoCo에서 로봇 한 대를 시뮬레이션한다. 정책에 넣을 관측을 만들고, 정책이 낸 명령을 관절에 보낸다."""

    def __init__(self, robot: WalkingRobot, settings: SimulationSettings) -> None:
        self.robot = robot
        self.settings = settings
        self.model = build_model(robot, settings)
        self.data = mujoco.MjData(self.model)
        self.physics_steps_per_control_step = round(CONTROL_TIMESTEP_S / self.model.opt.timestep)
        self.default_joint_positions = numpy.array(robot.default_joint_positions)
        model_joints = [self.model.joint(name) for name in robot.joint_names]
        self.joint_qpos_addresses = numpy.array([model_joint.qposadr[0] for model_joint in model_joints])
        self.joint_dof_addresses = numpy.array([model_joint.dofadr[0] for model_joint in model_joints])
        self.base_body_id = self.model.body(robot.base_body_name).id
        self.trunk_body_id = self.model.body(robot.trunk_body_name).id

    def reset(self, random_generator: numpy.random.Generator) -> None:
        """로봇을 출발 상태로 되돌린다. 학습할 때처럼 방향은 무작위로 정하고, 몸통에 작은 초기 속도를 무작위로 준다."""
        mujoco.mj_resetData(self.model, self.data)
        heading_rad = random_generator.uniform(-math.pi, math.pi)
        self.data.qpos[2] = self.robot.initial_base_height_m
        if self.settings.terrain_height_m > 0.0:
            # 바닥의 모양이 위치마다 다르므로, 에피소드마다 다른 위치에서 출발한다.
            max_offset = MAX_SPAWN_OFFSET_M
            position_xy = random_generator.uniform(-max_offset, max_offset, 2)
            self.data.qpos[:2] = position_xy
            self.data.qpos[2] += find_max_terrain_height(
                position_xy[None], numpy.array([self.settings.terrain_height_m])
            )[0]
        self.data.qpos[3:7] = (math.cos(heading_rad / 2.0), 0.0, 0.0, math.sin(heading_rad / 2.0))
        self.data.qpos[self.joint_qpos_addresses] = self.default_joint_positions
        self.data.qvel[:BASE_DOF_COUNT] = random_generator.uniform(
            -INITIAL_VELOCITY_RANGE, INITIAL_VELOCITY_RANGE, BASE_DOF_COUNT
        )
        mujoco.mj_forward(self.model, self.data)

    def get_base_rotation(self) -> numpy.ndarray:
        return self.data.xmat[self.base_body_id].reshape(3, 3)

    def compute_heading_rad(self) -> float:
        rotation = self.get_base_rotation()
        return math.atan2(rotation[1, 0], rotation[0, 0])

    def compute_base_velocities(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """몸통의 속도와 회전 속도. 둘 다 몸통을 기준으로 한 좌표계의 값이다."""
        spatial_velocity = numpy.zeros(BASE_DOF_COUNT)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base_body_id, spatial_velocity, 0
        )
        rotation = self.get_base_rotation()
        return rotation.T @ spatial_velocity[3:], rotation.T @ spatial_velocity[:3]

    def make_observation_parts(self, target_velocity: numpy.ndarray, last_action: numpy.ndarray) -> list[numpy.ndarray]:
        linear_velocity, angular_velocity = self.compute_base_velocities()
        relative_joint_positions = self.data.qpos[self.joint_qpos_addresses] - self.default_joint_positions
        joint_velocities = self.data.qvel[self.joint_dof_addresses]
        projected_gravity = self.get_base_rotation().T @ GRAVITY_DIRECTION
        return [
            linear_velocity,
            angular_velocity,
            projected_gravity,
            target_velocity,
            relative_joint_positions,
            joint_velocities,
            last_action,
        ]

    def step(self, action: numpy.ndarray) -> None:
        self.data.ctrl[:] = self.default_joint_positions + self.robot.action_scale * action
        for _ in range(self.physics_steps_per_control_step):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def apply_push(self, random_generator: numpy.random.Generator) -> None:
        max_push_velocity = self.settings.push_velocity_mps
        self.data.qvel[:2] += random_generator.uniform(-max_push_velocity, max_push_velocity, 2)
        mujoco.mj_forward(self.model, self.data)

    def has_fallen(self) -> bool:
        if self.data.qpos[2] < FALL_HEIGHT_RATIO * self.robot.initial_base_height_m:
            return True
        for contact in self.data.contact:
            contact_body_ids = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            if self.trunk_body_id in contact_body_ids and FLOOR_BODY_ID in contact_body_ids:
                return True
        return False


def add_training_noise(
    observation_parts: list[numpy.ndarray], random_generator: numpy.random.Generator
) -> list[numpy.ndarray]:
    """관측에 학습할 때와 같은 잡음을 더한다. 걸으라고 준 속도와 직전에 보낸 명령에는 잡음을 더하지 않는다."""
    noise_ranges = (
        LINEAR_VELOCITY_NOISE,
        ANGULAR_VELOCITY_NOISE,
        PROJECTED_GRAVITY_NOISE,
        0.0,
        JOINT_POSITION_NOISE,
        JOINT_VELOCITY_NOISE,
        0.0,
    )
    noisy_parts = []
    for observation_part, noise_range in zip(observation_parts, noise_ranges, strict=True):
        noisy_parts.append(
            observation_part + random_generator.uniform(-noise_range, noise_range, observation_part.shape)
        )
    return noisy_parts


def run_episode(
    simulation: WalkingSimulation,
    policy: torch.jit.ScriptModule,
    seed: int,
    on_step: Callable[[EpisodeFrame], None] | None = None,
) -> EpisodeResult:
    """에피소드 하나를 실행한다. 로봇은 20초 동안 걸으라고 준 속도대로 걷고, 넘어지면 거기서 끝난다."""
    random_generator = numpy.random.default_rng(seed)
    simulation.reset(random_generator)
    velocity_command = VelocityCommand(simulation.robot, random_generator)
    settings = simulation.settings
    action = numpy.zeros(len(simulation.robot.joint_names), dtype=numpy.float32)
    delayed_actions = [action] * settings.action_delay_steps
    action_history = [action] * (MAX_ACTION_DELAY_STEPS - 1)
    observation_size = read_policy_observation_size(policy)
    next_push_time_s = random_generator.uniform(MIN_PUSH_INTERVAL_S, MAX_PUSH_INTERVAL_S)
    tracking_errors = []
    command_resampling_steps = round(COMMAND_RESAMPLING_PERIOD_S / CONTROL_TIMESTEP_S)
    has_fallen = False
    for step in range(round(EPISODE_DURATION_S / CONTROL_TIMESTEP_S)):
        if step > 0 and step % command_resampling_steps == 0:
            velocity_command.resample()
        is_pushed = settings.push_velocity_mps > 0.0 and step * CONTROL_TIMESTEP_S >= next_push_time_s
        if is_pushed:
            simulation.apply_push(random_generator)
            next_push_time_s += random_generator.uniform(MIN_PUSH_INTERVAL_S, MAX_PUSH_INTERVAL_S)
        target_velocity = velocity_command.compute_target_velocity(simulation.compute_heading_rad())
        observation_parts = simulation.make_observation_parts(target_velocity, action)
        linear_velocity, angular_velocity = observation_parts[0], observation_parts[1]
        tracking_errors.append(
            (
                float(numpy.linalg.norm(target_velocity[:2] - linear_velocity[:2])),
                abs(float(target_velocity[2] - angular_velocity[2])),
            )
        )
        if on_step is not None:
            on_step(EpisodeFrame(simulation.data.qpos.copy(), target_velocity, linear_velocity.copy(), is_pushed))
        if settings.adds_sensor_noise:
            observation_parts = add_training_noise(observation_parts, random_generator)
        observation = numpy.concatenate([*observation_parts, *action_history]).astype(numpy.float32)[:observation_size]
        action_history = [action, *action_history[:-1]]
        with torch.no_grad():
            action = policy(torch.from_numpy(observation[None]))[0].numpy()
        delayed_actions.append(action)
        simulation.step(delayed_actions.pop(0))
        has_fallen = simulation.has_fallen()
        if has_fallen:
            break
    velocity_error_mps, yaw_rate_error_radps = numpy.mean(tracking_errors, axis=0).tolist()
    duration_s = len(tracking_errors) * CONTROL_TIMESTEP_S
    return EpisodeResult(has_fallen, round(duration_s, 2), velocity_error_mps, yaw_rate_error_radps)


def load_policy(robot: WalkingRobot, policy_path: Path | None = None) -> torch.jit.ScriptModule:
    """Isaac Lab에서 학습한 정책을 읽는다. policy_path를 주면 그 파일의 정책(추가 학습한 정책)을 읽는다."""
    path = robot.policy_path
    if policy_path is not None:
        path = policy_path
    return torch.jit.load(str(path), map_location="cpu").eval()


def read_policy_observation_size(policy: torch.jit.ScriptModule) -> int:
    """정책이 입력으로 받는 값의 개수. 신경망 첫 층의 가중치 크기에서 알아낸다.

    추가 학습한 정책은 직전에 보낸 명령뿐 아니라 그 이전에 보낸 명령들도 입력으로 받는다.
    """
    return next(iter(policy.parameters())).shape[1]
