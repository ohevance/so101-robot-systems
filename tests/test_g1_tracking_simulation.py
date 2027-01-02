"""학습한 정책으로 G1을 움직이는 코드를 확인한다. MuJoCo Playground 1.1.1이 없으면 건너뛴다.

가장 중요한 것은 로봇과 관측이 학습한 과제와 같은지다. 그래서 과제의 환경(MuJoCo Warp, CPU)과 이 코드(일반 MuJoCo)에
같은 명령을 넣고, 관측 160개가 같은지 비교한다.
"""

from pathlib import Path

import mujoco
import numpy
import pytest

pytest.importorskip("mujoco_playground.tasks.whole_body.tracking")

import torch  # noqa: E402
from evaluate_g1_push_recovery import (  # noqa: E402
    DIRECTION_COUNT,
    PUSH_SPEEDS_MPS,
    PUSH_TIME_COUNT,
    make_push_tasks,
    push_pelvis,
    run_push_episode,
)
from g1_tracking_simulation import (  # noqa: E402
    JOINT_COUNT,
    G1TrackingSimulation,
    ReferenceMotion,
    load_reference_motion,
)
from mujoco_playground._src.rl import env_registry, rng  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from mujoco_playground.robots.g1.sim import device, scene  # noqa: E402
from tracking_episodes import EpisodeDisturbances, make_max_observation_noise, run_open_loop_episode  # noqa: E402

FRAME_COUNT = 60
STEPS_TO_COMPARE = 15


def write_standing_motion(path: Path, frame_count: int = FRAME_COUNT) -> Path:
    """무릎을 조금 굽히고 서서 팔을 천천히 드는 동작을, 과제가 읽는 형식으로 저장한다."""
    model = scene.g1_robot_spec().compile()
    data = mujoco.MjData(model)
    joint_angles_rad = numpy.tile(numpy.array(device.KNEES_BENT_JOINT_POS), (frame_count, 1))
    shoulder_index = device.JOINT_NAMES.index("left_shoulder_pitch_joint")
    joint_angles_rad[:, shoulder_index] -= numpy.linspace(0.0, 0.6, frame_count)
    joint_velocities_radps = numpy.gradient(joint_angles_rad, 0.02, axis=0)
    positions_m = numpy.zeros((frame_count, model.nbody - 1, 3))
    quaternions = numpy.zeros((frame_count, model.nbody - 1, 4))
    for frame in range(frame_count):
        data.qpos[:3] = device.KNEES_BENT_ROOT_POS
        data.qpos[3:7] = device.KNEES_BENT_ROOT_QUAT
        data.qpos[7:] = joint_angles_rad[frame]
        mujoco.mj_kinematics(model, data)
        positions_m[frame] = data.xpos[1:]
        quaternions[frame] = data.xquat[1:]
    numpy.savez(
        path,
        joint_pos=joint_angles_rad,
        joint_vel=joint_velocities_radps,
        body_pos_w=positions_m,
        body_quat_w=quaternions,
        body_lin_vel_w=numpy.gradient(positions_m, 0.02, axis=0),
        body_ang_vel_w=numpy.zeros_like(positions_m),
        fps=numpy.array([50.0]),
    )
    return path


@pytest.fixture(scope="module")
def motion_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_standing_motion(tmp_path_factory.mktemp("motion") / "stand.npz")


@pytest.fixture(scope="module")
def reference(motion_path: Path) -> ReferenceMotion:
    return load_reference_motion(motion_path)


def test_observation_matches_training_environment(motion_path: Path, reference: ReferenceMotion) -> None:
    # 과제가 무작위로 바꾸는 값(마찰, 무게중심)을 고정한다. 마찰이 작으면 발이 미끄러지기 시작하는 순간이 두 계산에서
    # 다르다.
    rng.seed(0)
    entry = env_registry.get("G1WholeBodyTracking")
    task = entry.env_builder(nworld=1, device="cpu", trajectory_path=str(motion_path), play=True)
    environment = vecenv_wrapper.RslRlVecEnvWrapper(task, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
    environment.reset()
    simulation = G1TrackingSimulation(reference)
    # 과제는 시작할 때 몸통의 무게중심과 발바닥의 마찰을 바꾼다. 두 로봇의 값을 같게 맞춘다.
    environment_model = environment.unwrapped.device_layer.sim.model
    for field_name in ("body_ipos", "geom_friction"):
        values = getattr(environment_model, field_name).cpu().numpy()
        getattr(simulation.model, field_name)[:] = values[0]
    simulation.reset_to_frame(0)
    random_generator = numpy.random.default_rng(1)
    observation = environment.get_observations()["policy"][0].double().numpy()
    for _ in range(STEPS_TO_COMPARE):
        assert simulation.build_observation() == pytest.approx(observation, abs=2e-3)
        action = random_generator.uniform(-0.5, 0.5, JOINT_COUNT)
        observations, *_ = environment.step(torch.tensor(action[None], dtype=torch.float32))
        observation = observations["policy"][0].double().numpy()
        simulation.apply_action(action)
    environment.close()


def test_robot_on_reference_has_no_error(reference: ReferenceMotion) -> None:
    simulation = G1TrackingSimulation(reference)
    simulation.reset_to_frame(10)
    assert simulation.compute_joint_error_deg() == pytest.approx(0.0, abs=1e-6)
    assert simulation.compute_body_position_error_cm() == pytest.approx(0.0, abs=1e-3)
    assert not simulation.has_failed()


def test_lowered_torso_counts_as_fall(reference: ReferenceMotion) -> None:
    simulation = G1TrackingSimulation(reference)
    simulation.reset_to_frame(0)
    simulation.data.qpos[2] -= 0.3
    mujoco.mj_forward(simulation.model, simulation.data)
    assert simulation.has_fallen()
    assert simulation.has_failed()


def test_deviated_arm_fails_without_fall(reference: ReferenceMotion) -> None:
    """어깨를 뒤로 크게 돌리면 손의 높이가 25cm 넘게 달라진다. 몸통은 그대로다."""
    simulation = G1TrackingSimulation(reference)
    simulation.reset_to_frame(0)
    shoulder_address = simulation.model.joint("left_shoulder_pitch_joint").qposadr[0]
    simulation.data.qpos[shoulder_address] -= 1.6
    mujoco.mj_forward(simulation.model, simulation.data)
    assert simulation.has_limb_deviated()
    assert not simulation.has_fallen()
    assert simulation.has_failed()


def test_open_loop_episode_has_no_pushes(reference: ReferenceMotion) -> None:
    result = run_open_loop_episode(G1TrackingSimulation(reference))
    assert result.push_count == 0
    assert result.has_fallen or result.duration_s == pytest.approx((FRAME_COUNT - 1) * 0.02)


def test_noise_covers_whole_observation(reference: ReferenceMotion) -> None:
    simulation = G1TrackingSimulation(reference)
    simulation.reset_to_frame(0)
    assert make_max_observation_noise().shape == simulation.build_observation().shape
    assert numpy.all(make_max_observation_noise()[: 2 * JOINT_COUNT] == 0.0)


def test_same_seed_gives_same_disturbances(reference: ReferenceMotion) -> None:
    velocities = []
    for _ in range(2):
        simulation = G1TrackingSimulation(reference)
        disturbances = EpisodeDisturbances(simulation, seed=5)
        simulation.reset_to_frame(0)
        disturbances.push_if_due(3.0)
        assert disturbances.push_count == 1
        velocities.append(simulation.data.qvel[:6].copy())
    assert velocities[0] == pytest.approx(velocities[1])
    assert numpy.any(numpy.abs(velocities[0]) > 0.0)


class StandingPolicy:
    """무릎을 조금 굽힌 자세를 그대로 유지하는 명령만 낸다."""

    def compute_action(self, _: numpy.ndarray) -> numpy.ndarray:
        return numpy.zeros(JOINT_COUNT)


def test_push_changes_velocity_in_push_direction(tmp_path: Path) -> None:
    simulation = G1TrackingSimulation(load_reference_motion(write_standing_motion(tmp_path / "standing.npz")))
    simulation.reset_to_frame(0)
    previous_velocities = simulation.data.qvel.copy()
    push_pelvis(simulation, speed_mps=2.0, direction_deg=90.0)
    velocity_change = simulation.data.qvel - previous_velocities
    assert velocity_change[:2] == pytest.approx([0.0, 2.0])
    assert not velocity_change[2:].any()


def test_hard_push_makes_unbalanced_robot_fall(tmp_path: Path) -> None:
    motion = write_standing_motion(tmp_path / "standing.npz", frame_count=230)
    tasks = make_push_tasks(motion, tmp_path / "policy.npz")
    assert len(tasks) == len(PUSH_SPEEDS_MPS) * DIRECTION_COUNT * PUSH_TIME_COUNT
    hardest_task = tasks[-1]
    assert hardest_task.speed_mps == max(PUSH_SPEEDS_MPS)
    result = run_push_episode(G1TrackingSimulation(load_reference_motion(motion)), StandingPolicy(), hardest_task)
    assert not result.is_standing
    assert result.time_to_fall_s < 3.0
