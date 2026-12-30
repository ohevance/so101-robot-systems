"""학습한 정책으로 G1을 돌리는 부분의 테스트. MuJoCo Playground 1.1.1이 없으면 건너뛴다.

가장 중요한 것은 학습하는 과제와 같은 로봇, 같은 관측인가다. 그래서 과제의 환경(MuJoCo Warp, CPU)과
이 코드(보통의 MuJoCo)에 같은 행동을 넣어, 관측 160개가 같은지 견준다.
"""

from pathlib import Path

import mujoco
import numpy
import pytest

pytest.importorskip("mujoco_playground.tasks.whole_body.tracking")

import torch  # noqa: E402
from g1_that_tracks_a_motion import (  # noqa: E402
    NUMBER_OF_JOINTS,
    G1ThatTracksAMotion,
    ReferenceMotion,
    load_the_reference,
)
from mujoco_playground._src.rl import env_registry, rng  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from mujoco_playground.robots.g1.sim import device, scene  # noqa: E402
from push_the_g1_harder import (  # noqa: E402
    NUMBER_OF_DIRECTIONS,
    NUMBER_OF_MOMENTS,
    SPEEDS_OF_THE_PUSHES,
    push_once,
    pushes_of_a_motion,
    result_of_the_push,
)
from trials_of_the_tracking import DisturbancesOfATrial, largest_noises, send_only_the_angles  # noqa: E402

NUMBER_OF_FRAMES = 60
STEPS_TO_COMPARE = 15


def standing_motion(path: Path, number_of_frames: int = NUMBER_OF_FRAMES) -> Path:
    """무릎을 조금 굽히고 서서 팔을 천천히 드는 동작을, 과제가 읽는 꼴로 쓴다."""
    model = scene.g1_robot_spec().compile()
    data = mujoco.MjData(model)
    joints = numpy.tile(numpy.array(device.KNEES_BENT_JOINT_POS), (number_of_frames, 1))
    lifted = device.JOINT_NAMES.index("left_shoulder_pitch_joint")
    joints[:, lifted] -= numpy.linspace(0.0, 0.6, number_of_frames)
    speeds = numpy.gradient(joints, 0.02, axis=0)
    places = numpy.zeros((number_of_frames, model.nbody - 1, 3))
    turns = numpy.zeros((number_of_frames, model.nbody - 1, 4))
    for frame in range(number_of_frames):
        data.qpos[:3] = device.KNEES_BENT_ROOT_POS
        data.qpos[3:7] = device.KNEES_BENT_ROOT_QUAT
        data.qpos[7:] = joints[frame]
        mujoco.mj_kinematics(model, data)
        places[frame] = data.xpos[1:]
        turns[frame] = data.xquat[1:]
    numpy.savez(
        path,
        joint_pos=joints,
        joint_vel=speeds,
        body_pos_w=places,
        body_quat_w=turns,
        body_lin_vel_w=numpy.gradient(places, 0.02, axis=0),
        body_ang_vel_w=numpy.zeros_like(places),
        fps=numpy.array([50.0]),
    )
    return path


@pytest.fixture(scope="module")
def file_of_the_motion(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return standing_motion(tmp_path_factory.mktemp("motion") / "stand.npz")


@pytest.fixture(scope="module")
def reference(file_of_the_motion: Path) -> ReferenceMotion:
    return load_the_reference(file_of_the_motion)


def test_the_observation_is_the_same_as_in_the_task_it_learned_in(
    file_of_the_motion: Path, reference: ReferenceMotion
) -> None:
    # 과제가 바꾸는 값(마찰, 무게중심)을 고정한다. 마찰이 낮으면 발이 미끄러지기 시작하는 순간이 두 계산에서 다르다.
    rng.seed(0)
    entry = env_registry.get("G1WholeBodyTracking")
    task = entry.env_builder(nworld=1, device="cpu", trajectory_path=str(file_of_the_motion), play=True)
    environment = vecenv_wrapper.RslRlVecEnvWrapper(task, clip_actions=None, cfg=entry.runner_cfg.vecenv_wrapper_cfg)
    environment.reset()
    robot = G1ThatTracksAMotion(reference)
    # 과제는 시작할 때 몸통의 무게중심과 발바닥의 마찰을 바꾼다. 같은 값으로 맞춘다.
    model_of_the_task = environment.unwrapped.device_layer.sim.model
    for field in ("body_ipos", "geom_friction"):
        values = getattr(model_of_the_task, field).cpu().numpy()
        getattr(robot.model, field)[:] = values[0]
    robot.stand_at(0)
    random = numpy.random.default_rng(1)
    observation = environment.get_observations()["policy"][0].double().numpy()
    for _ in range(STEPS_TO_COMPARE):
        assert robot.observation() == pytest.approx(observation, abs=2e-3)
        action = random.uniform(-0.5, 0.5, NUMBER_OF_JOINTS)
        observations, *_ = environment.step(torch.tensor(action[None], dtype=torch.float32))
        observation = observations["policy"][0].double().numpy()
        robot.act(action)
    environment.close()


def test_a_robot_on_the_reference_has_no_error(reference: ReferenceMotion) -> None:
    robot = G1ThatTracksAMotion(reference)
    robot.stand_at(10)
    assert robot.error_of_the_joints() == pytest.approx(0.0, abs=1e-6)
    assert robot.error_of_the_places() == pytest.approx(0.0, abs=1e-3)
    assert not robot.has_failed()


def test_a_robot_whose_body_drops_has_fallen(reference: ReferenceMotion) -> None:
    robot = G1ThatTracksAMotion(reference)
    robot.stand_at(0)
    robot.data.qpos[2] -= 0.3
    mujoco.mj_forward(robot.model, robot.data)
    assert robot.has_fallen()
    assert robot.has_failed()


def test_an_arm_that_hangs_elsewhere_fails_without_a_fall(reference: ReferenceMotion) -> None:
    """어깨를 뒤로 크게 돌리면 손의 높이가 25cm 넘게 달라진다. 몸통은 그대로다."""
    robot = G1ThatTracksAMotion(reference)
    robot.stand_at(0)
    shoulder = robot.model.joint("left_shoulder_pitch_joint").qposadr[0]
    robot.data.qpos[shoulder] -= 1.6
    mujoco.mj_forward(robot.model, robot.data)
    assert robot.has_lost_a_hand_or_a_foot()
    assert not robot.has_fallen()
    assert robot.has_failed()


def test_without_a_policy_only_the_angles_are_sent(reference: ReferenceMotion) -> None:
    result = send_only_the_angles(G1ThatTracksAMotion(reference))
    assert result.number_of_pushes == 0
    assert result.has_fallen or result.seconds == pytest.approx((NUMBER_OF_FRAMES - 1) * 0.02)


def test_the_noise_covers_every_number_of_the_observation(reference: ReferenceMotion) -> None:
    robot = G1ThatTracksAMotion(reference)
    robot.stand_at(0)
    assert largest_noises().shape == robot.observation().shape
    assert numpy.all(largest_noises()[: 2 * NUMBER_OF_JOINTS] == 0.0)


def test_the_same_seed_disturbs_in_the_same_way(reference: ReferenceMotion) -> None:
    pushes = []
    for _ in range(2):
        robot = G1ThatTracksAMotion(reference)
        disturbances = DisturbancesOfATrial(robot, seed=5)
        robot.stand_at(0)
        disturbances.push_when_it_is_time(3.0)
        assert disturbances.number_of_pushes == 1
        pushes.append(robot.data.qvel[:6].copy())
    assert pushes[0] == pytest.approx(pushes[1])
    assert numpy.any(numpy.abs(pushes[0]) > 0.0)


class PolicyThatStands:
    """무릎을 조금 굽힌 자세를 그대로 지키는 행동만 낸다."""

    def action_for(self, _: numpy.ndarray) -> numpy.ndarray:
        return numpy.zeros(NUMBER_OF_JOINTS)


def test_a_push_changes_the_speed_in_its_direction(tmp_path: Path) -> None:
    robot = G1ThatTracksAMotion(load_the_reference(standing_motion(tmp_path / "standing.npz")))
    robot.stand_at(0)
    before = robot.data.qvel.copy()
    push_once(robot, speed=2.0, direction_in_degrees=90.0)
    change = robot.data.qvel - before
    assert change[:2] == pytest.approx([0.0, 2.0])
    assert not change[2:].any()


def test_a_hard_push_makes_a_robot_without_a_balance_fall(tmp_path: Path) -> None:
    motion = standing_motion(tmp_path / "standing.npz", number_of_frames=230)
    pushes = pushes_of_a_motion(motion, tmp_path / "policy.npz")
    assert len(pushes) == len(SPEEDS_OF_THE_PUSHES) * NUMBER_OF_DIRECTIONS * NUMBER_OF_MOMENTS
    hardest = pushes[-1]
    assert hardest.speed == max(SPEEDS_OF_THE_PUSHES)
    result = result_of_the_push(G1ThatTracksAMotion(load_the_reference(motion)), PolicyThatStands(), hardest)
    assert not result.stayed_up
    assert result.seconds_until_the_fall < 3.0
