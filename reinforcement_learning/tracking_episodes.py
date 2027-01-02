"""기준 동작을 따라 하는 에피소드 하나를 실행한다. 아무것도 바꾸지 않는 에피소드와, 바닥과 몸의 값을 바꾸고 밀면서
하는 에피소드가 있다.

바꾸는 범위와 미는 세기는 학습할 때와 같다(MuJoCo Playground 1.1.1의 G1WholeBodyTracking).
  - 발바닥의 마찰 계수는 0.3~1.2. 몸통의 무게중심은 앞뒤로 2.5cm, 좌우와 위아래로 5cm까지 옮긴다.
  - 1~3초마다 한 번씩 골반의 속도를 갑자기 바꾼다. 앞뒤와 좌우는 0.5m/s, 위아래는 0.2m/s, 기울어지는 속도는 0.52rad/s,
    도는 속도는 0.78rad/s까지다.
  - 관측에 더하는 잡음도 학습할 때와 같다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from g1_tracking_policy import TrackingPolicy
from g1_tracking_simulation import (
    AXIS_COUNT,
    BASE_VELOCITY_SIZE,
    CONTROL_PERIOD_S,
    JOINT_COUNT,
    TORSO_BODY_NAME,
    G1TrackingSimulation,
    ReferenceMotion,
)

MIN_FLOOR_FRICTION = 0.3
MAX_FLOOR_FRICTION = 1.2
MAX_CENTER_OF_MASS_SHIFT_M = (0.025, 0.05, 0.05)
MIN_PUSH_INTERVAL_S = 1.0
MAX_PUSH_INTERVAL_S = 3.0
MAX_PUSH_VELOCITIES = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
# 관측의 순서대로 (값의 개수, 더하는 잡음의 최댓값).
OBSERVATION_NOISE_RANGES = (
    (2 * JOINT_COUNT, 0.0),
    (AXIS_COUNT, 0.25),
    (2 * AXIS_COUNT, 0.05),
    (AXIS_COUNT, 0.5),
    (AXIS_COUNT, 0.2),
    (JOINT_COUNT, 0.01),
    (JOINT_COUNT, 0.5),
    (JOINT_COUNT, 0.0),
)


@dataclass(frozen=True)
class EpisodeResult:
    """에피소드 하나의 결과. 끝까지 가지 못했으면 duration_s는 넘어지거나 손발이 벗어난 시각이다."""

    is_completed: bool
    has_fallen: bool
    duration_s: float
    joint_error_deg: float
    body_position_error_cm: float
    push_count: int


def make_max_observation_noise() -> numpy.ndarray:
    parts = []
    for value_count, max_noise in OBSERVATION_NOISE_RANGES:
        parts.append(numpy.full(value_count, max_noise))
    return numpy.concatenate(parts)


class EpisodeDisturbances:
    """에피소드 하나에서 바꾸는 것들. 시드(seed)가 같으면 똑같이 바꾼다."""

    def __init__(self, simulation: G1TrackingSimulation, seed: int) -> None:
        self.simulation = simulation
        self.random_generator = numpy.random.default_rng(seed)
        self.max_noise = make_max_observation_noise()
        self.push_count = 0
        self.next_push_time_s = self.sample_push_interval_s()
        self.randomize_body_and_floor()

    def sample_push_interval_s(self) -> float:
        return self.random_generator.uniform(MIN_PUSH_INTERVAL_S, MAX_PUSH_INTERVAL_S)

    def randomize_body_and_floor(self) -> None:
        model = self.simulation.model
        torso_body_id = model.body(TORSO_BODY_NAME).id
        max_shift_m = numpy.array(MAX_CENTER_OF_MASS_SHIFT_M)
        model.body_ipos[torso_body_id] += self.random_generator.uniform(-max_shift_m, max_shift_m)
        self.floor_friction = self.random_generator.uniform(MIN_FLOOR_FRICTION, MAX_FLOOR_FRICTION)
        for geom_id in range(model.ngeom):
            if "foot" in model.geom(geom_id).name:
                model.geom_friction[geom_id, 0] = self.floor_friction

    def add_observation_noise(self, observation: numpy.ndarray) -> numpy.ndarray:
        return observation + self.random_generator.uniform(-self.max_noise, self.max_noise)

    def push_if_due(self, time_s: float) -> None:
        if time_s < self.next_push_time_s:
            return
        max_velocities = numpy.array(MAX_PUSH_VELOCITIES)
        push_velocities = self.random_generator.uniform(-max_velocities, max_velocities)
        data = self.simulation.data
        rotation_matrix = numpy.zeros(AXIS_COUNT * AXIS_COUNT)
        mujoco.mju_quat2Mat(rotation_matrix, data.qpos[AXIS_COUNT : AXIS_COUNT + 4])
        angular_velocity_radps = rotation_matrix.reshape(AXIS_COUNT, AXIS_COUNT).T @ push_velocities[AXIS_COUNT:]
        data.qvel[:AXIS_COUNT] += push_velocities[:AXIS_COUNT]
        data.qvel[AXIS_COUNT:BASE_VELOCITY_SIZE] += angular_velocity_radps
        self.push_count += 1
        self.next_push_time_s = time_s + self.sample_push_interval_s()


def make_episode_result(
    simulation: G1TrackingSimulation, errors: list[tuple[float, float]], push_count: int
) -> EpisodeResult:
    mean_errors = numpy.mean(numpy.array(errors), axis=0)
    return EpisodeResult(
        is_completed=not simulation.has_failed(),
        has_fallen=simulation.has_fallen(),
        duration_s=simulation.frame * CONTROL_PERIOD_S,
        joint_error_deg=float(mean_errors[0]),
        body_position_error_cm=float(mean_errors[1]),
        push_count=push_count,
    )


def run_tracking_episode(simulation: G1TrackingSimulation, policy: TrackingPolicy) -> EpisodeResult:
    """처음부터 끝까지, 아무것도 바꾸지 않고 따라 한다."""
    simulation.reset_to_frame(0)
    errors = []
    while simulation.frame < simulation.reference.frame_count - 1:
        simulation.apply_action(policy.compute_action(simulation.build_observation()))
        errors.append((simulation.compute_joint_error_deg(), simulation.compute_body_position_error_cm()))
        if simulation.has_failed():
            break
    return make_episode_result(simulation, errors, 0)


def run_open_loop_episode(simulation: G1TrackingSimulation) -> EpisodeResult:
    """정책 없이, 기준 동작의 관절 각도를 모터에 그대로 보낸다. 넘어지면 끝낸다."""
    simulation.reset_to_frame(0)
    errors = []
    while simulation.frame < simulation.reference.frame_count - 1:
        simulation.apply_joint_targets(simulation.reference.joint_angles_rad[simulation.frame])
        errors.append((simulation.compute_joint_error_deg(), simulation.compute_body_position_error_cm()))
        if simulation.has_fallen():
            break
    return make_episode_result(simulation, errors, 0)


def run_disturbed_episode(reference: ReferenceMotion, policy: TrackingPolicy, seed: int) -> EpisodeResult:
    """바닥과 몸의 값을 바꾸고, 밀고, 관측에 잡음을 더하면서 따라 한다."""
    simulation = G1TrackingSimulation(reference)
    disturbances = EpisodeDisturbances(simulation, seed)
    simulation.reset_to_frame(0)
    errors = []
    while simulation.frame < reference.frame_count - 1:
        disturbances.push_if_due(simulation.frame * CONTROL_PERIOD_S)
        simulation.apply_action(
            policy.compute_action(disturbances.add_observation_noise(simulation.build_observation()))
        )
        errors.append((simulation.compute_joint_error_deg(), simulation.compute_body_position_error_cm()))
        if simulation.has_failed():
            break
    return make_episode_result(simulation, errors, disturbances.push_count)
