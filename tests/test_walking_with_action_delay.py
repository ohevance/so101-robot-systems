"""보행 정책을 추가 학습시키는 부분의 테스트.

보상이 처음 학습할 때와 같은가, 여러 대를 동시에 시뮬레이션한 결과가 한 대일 때와 같은가,
명령이 정한 만큼 늦게 도착하는가.
"""

import re
import zipfile
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from convex_hull_meshes import replace_meshes_with_convex_hulls  # noqa: E402  위와 같은 이유다.
from mujoco_walking_simulation import (  # noqa: E402  위와 같은 이유다.
    CONTROL_TIMESTEP_S,
    MAX_ACTION_DELAY_STEPS,
    SimulationSettings,
    WalkingSimulation,
    build_robot_spec,
    load_policy,
    read_policy_observation_size,
)
from parallel_walking_environment import FootContactTracker, ParallelWalkingEnvironment  # noqa: E402  위와 같은 이유다.
from train_walking_with_action_delay import (  # noqa: E402  위와 같은 이유다.
    METHOD_DELAY,
    METHOD_NO_DELAY,
    TrainingConfig,
)
from walking_actor_critic import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    DEBUG_RECORD_SUFFIX,
    ActorCritic,
    ObservationLayout,
    load_checkpoint,
    save_checkpoint,
)
from walking_rewards import TRAINING_REWARD_TERMS, RewardTerm  # noqa: E402  위와 같은 이유다.
from walking_robots import (  # noqa: E402  위와 같은 이유다.
    UNITREE_G1,
    UNITREE_GO2,
    UNITREE_H1,
    WALKING_ROBOTS,
)

BASE_OBSERVATION_SIZE = 12
STIFF_CONTACT = SimulationSettings(uses_stiff_contact=True)

needs_robot_models = pytest.mark.skipif(
    not UNITREE_GO2.scene_path.is_file(), reason="보행 로봇의 모델 파일을 내려받지 않은 PC"
)


def load_training_config(directory: Path) -> dict:
    """학습할 때의 설정 파일(params/env.yaml)을 읽는다.

    파이썬 튜플을 나타내는 표시(!!python/tuple)는 보통의 리스트로 읽는다.
    """
    yaml = pytest.importorskip("yaml")

    class TrainingConfigLoader(yaml.SafeLoader):
        pass

    def construct_list(loader: yaml.SafeLoader, _: str, node: yaml.Node) -> list:
        return loader.construct_sequence(node, deep=True)

    TrainingConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/", construct_list)
    text = (directory / "params" / "env.yaml").read_text(encoding="utf-8")
    return yaml.load(text, TrainingConfigLoader)


def read_reward_term(config: dict) -> RewardTerm:
    parameters = config["params"]
    joint_patterns = parameters.get("asset_cfg", {}).get("joint_names")
    if joint_patterns is None:
        joint_patterns = ".*"
    if isinstance(joint_patterns, str):
        joint_patterns = [joint_patterns]
    return RewardTerm(
        name=config["func"].split(":")[1],
        weight=config["weight"],
        joint_patterns=tuple(joint_patterns),
        standard_deviation=parameters.get("std", 0.0),
        threshold=parameters.get("threshold", 0.0),
        target_height_m=parameters.get("target_height", 0.0),
    )


@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_reward_terms_match_training(name: str) -> None:
    config = load_training_config(WALKING_ROBOTS[name].training_directory)
    expected = []
    for term_config in config["rewards"].values():
        if term_config is not None and term_config["weight"] != 0.0:
            expected.append(read_reward_term(term_config))
    assert TRAINING_REWARD_TERMS[name] == tuple(expected)


@needs_robot_models
@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_parallel_environment_matches_single_simulation(name: str) -> None:
    """같은 자세에서 같은 정책으로 0.5초를 걸으면, 관측도 로봇의 움직임도 같아야 한다."""
    robot = WALKING_ROBOTS[name]
    policy = load_policy(robot)
    single = WalkingSimulation(robot, STIFF_CONTACT)
    single.reset(numpy.random.default_rng(5))
    parallel = ParallelWalkingEnvironment(robot, 3, 0, STIFF_CONTACT, thread_count=1)
    parallel.models = [parallel.model] * parallel.environment_count
    state = numpy.zeros(parallel.states.shape[1])
    mujoco.mj_getState(single.model, single.data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    parallel.states[:] = state
    parallel.target_velocities = parallel.velocity_command.compute_target_velocity(parallel.compute_headings_rad())
    action = numpy.zeros(len(robot.joint_names))
    for _ in range(round(0.5 / CONTROL_TIMESTEP_S)):
        observation_parts = single.make_observation_parts(parallel.target_velocities[0], action)
        observation = numpy.concatenate(observation_parts)
        parallel_observation = parallel.make_observations(adds_noise=False)[:, : len(observation)]
        assert parallel_observation[0] == pytest.approx(observation, abs=1e-5)
        with torch.no_grad():
            action = policy(torch.from_numpy(observation.astype(numpy.float32)[None]))[0].numpy().astype(numpy.float64)
        single.step(action)
        parallel.step(numpy.tile(action, (parallel.environment_count, 1)))
    assert parallel.states[0, 1 : 1 + single.model.nq] == pytest.approx(single.data.qpos, abs=1e-5)


def compute_lowest_mesh_heights(model: "mujoco.MjModel", qpos: "numpy.ndarray") -> "numpy.ndarray":
    """로봇을 주어진 자세(qpos)로 놓았을 때, 메시로 된 모양(geom)마다 가장 낮은 점의 높이(m).

    바닥에 가장 먼저 닿는 곳이다.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    lowest_heights = []
    for geom in numpy.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = model.geom_dataid[geom]
        vertex_start = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[vertex_start : vertex_start + model.mesh_vertnum[mesh_id]]
        vertical_axis = data.geom_xmat[geom].reshape(3, 3)[2]
        lowest_heights.append(float((vertices @ vertical_axis).min()) + data.geom_xpos[geom][2])
    return numpy.array(lowest_heights)


@needs_robot_models
def test_convex_hulls_keep_contact_height() -> None:
    """G1의 메시를 볼록 껍질의 꼭짓점만 남긴 메시로 바꿔도, 어떤 자세로 놓든 바닥에 닿는 높이의 차이가 3mm 안이다."""
    spec = build_robot_spec(UNITREE_G1)
    spec.compiler.discardvisual = True
    full_model = spec.compile()
    replace_meshes_with_convex_hulls(spec)
    hull_model = spec.compile()
    assert hull_model.nbuffer < 0.1 * full_model.nbuffer
    random_generator = numpy.random.default_rng(3)
    for _ in range(20):
        qpos = full_model.qpos0.copy()
        random_quaternion = random_generator.normal(size=4)
        qpos[3:7] = random_quaternion / numpy.linalg.norm(random_quaternion)
        qpos[7:] = random_generator.uniform(full_model.jnt_range[1:, 0], full_model.jnt_range[1:, 1])
        expected = compute_lowest_mesh_heights(full_model, qpos)
        assert compute_lowest_mesh_heights(hull_model, qpos) == pytest.approx(expected, abs=0.003)


@needs_robot_models
def test_action_is_applied_after_configured_delay() -> None:
    """지연이 0, 1, 2스텝인 로봇에게 첫 스텝에만 큰 명령을 보낸다.

    관절은 각각 그 스텝 수만큼 늦게 움직이기 시작해야 한다.
    """
    parallel = ParallelWalkingEnvironment(UNITREE_GO2, 3, 0, STIFF_CONTACT, thread_count=1)
    parallel.models = [parallel.model] * parallel.environment_count
    parallel.states[:] = parallel.states[0]
    parallel.action_delay_steps = numpy.array([0, 1, 2])
    zero_actions = numpy.zeros((3, len(UNITREE_GO2.joint_names)))
    idle_environment = ParallelWalkingEnvironment(UNITREE_GO2, 3, 0, STIFF_CONTACT, thread_count=1)
    idle_environment.models = [parallel.model] * parallel.environment_count
    idle_environment.states[:] = parallel.states
    first_differing_steps = numpy.full(3, -1)
    for step in range(3):
        action = zero_actions
        if step == 0:
            action = zero_actions + 1.0
        parallel.step(action)
        idle_environment.step(zero_actions)
        differs = numpy.abs(parallel.states - idle_environment.states).max(axis=1) > 1e-6
        first_differing_steps[(first_differing_steps < 0) & differs] = step
    assert first_differing_steps.tolist() == [0, 1, 2]


@needs_robot_models
def test_action_history_is_appended_to_observation() -> None:
    parallel = ParallelWalkingEnvironment(UNITREE_GO2, 2, 0, STIFF_CONTACT, thread_count=1)
    joint_count = len(UNITREE_GO2.joint_names)
    for value in (0.1, 0.2, 0.3):
        parallel.step(numpy.full((2, joint_count), value))
    observation = parallel.make_observations(adds_noise=False)
    latest, older, oldest = (
        observation[0, -3 * joint_count : -2 * joint_count],
        observation[0, -2 * joint_count : -joint_count],
        observation[0, -joint_count:],
    )
    assert latest == pytest.approx(0.3)
    assert older == pytest.approx(0.2)
    assert oldest == pytest.approx(0.1)
    assert observation.shape[1] == BASE_OBSERVATION_SIZE + (2 + MAX_ACTION_DELAY_STEPS) * joint_count


def test_foot_air_time_is_tracked() -> None:
    """발을 10번의 확인 동안(50ms) 떼고 있다가 디디면, 디딘 순간에 공중에 떠 있던 시간이 기록된다."""
    tracker = FootContactTracker(1, 2)
    for _ in range(10):
        tracker.update(numpy.array([[False, True]]))
    tracker.update(numpy.array([[True, True]]))
    contact_state = tracker.make_contact_state(numpy.zeros((1, 2)))
    assert contact_state.last_air_time_s[0, 0] == pytest.approx(0.055)
    assert contact_state.has_just_landed.tolist() == [[True, False]]
    assert contact_state.contact_time_s[0] == pytest.approx([0.005, 0.055])


@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_extended_networks_reproduce_pretrained_policy(name: str, tmp_path: Path) -> None:
    """늘린 입력에 어떤 값이 들어와도, 추가 학습 전에는 Isaac Lab에서 학습한 정책과 같은 값을 낸다.

    저장한 파일도 그렇다.
    """
    robot = WALKING_ROBOTS[name]
    joint_count = len(robot.joint_names)
    layout = ObservationLayout(BASE_OBSERVATION_SIZE + 3 * joint_count, 2 * joint_count, 4)
    (pretrained_path,) = robot.training_directory.glob("model_*.pt")
    actor_critic = ActorCritic(pretrained_path, layout)
    observations = torch.randn(5, layout.original_size + layout.action_history_size + layout.privileged_size)
    pretrained_policy = load_policy(robot)
    expected = pretrained_policy(observations[:, : layout.original_size])
    assert torch.allclose(actor_critic.make_action_distribution(observations).mean, expected, atol=1e-5)
    save_checkpoint(actor_critic, tmp_path)
    saved_policy = load_policy(robot, tmp_path / "policy.pt")
    assert read_policy_observation_size(saved_policy) == layout.original_size + layout.action_history_size
    assert torch.allclose(
        saved_policy(observations[:, : read_policy_observation_size(saved_policy)]), expected, atol=1e-5
    )


def test_training_resumes_from_checkpoint(tmp_path: Path) -> None:
    joint_count = len(UNITREE_GO2.joint_names)
    layout = ObservationLayout(BASE_OBSERVATION_SIZE + 3 * joint_count, 2 * joint_count, 4)
    (pretrained_path,) = UNITREE_GO2.training_directory.glob("model_*.pt")
    trained = ActorCritic(pretrained_path, layout)
    with torch.no_grad():
        trained.critic[0].weight += 0.1
        trained.log_action_standard_deviation -= 0.3
    save_checkpoint(trained, tmp_path)
    restored = ActorCritic(pretrained_path, layout)
    load_checkpoint(restored, tmp_path)
    observations = torch.randn(5, layout.original_size + layout.action_history_size + layout.privileged_size)
    assert torch.equal(restored.predict_value(observations), trained.predict_value(observations))
    assert torch.equal(
        restored.make_action_distribution(observations).stddev,
        trained.make_action_distribution(observations).stddev,
    )


def test_saved_policy_contains_no_local_paths(tmp_path: Path) -> None:
    """저장한 정책 파일은 저장소에 올린다. 그 안에 학습한 PC의 폴더 이름이 남아 있으면 안 된다."""
    joint_count = len(UNITREE_GO2.joint_names)
    layout = ObservationLayout(BASE_OBSERVATION_SIZE + 3 * joint_count, 2 * joint_count, 4)
    (pretrained_path,) = UNITREE_GO2.training_directory.glob("model_*.pt")
    save_checkpoint(ActorCritic(pretrained_path, layout), tmp_path)
    torch_directory = Path(torch.__file__).parent
    local_directories = {Path(__file__).resolve().parents[1], torch_directory, torch_directory.resolve()}
    with zipfile.ZipFile(tmp_path / "policy.pt") as archive:
        for name in archive.namelist():
            record = archive.read(name)
            for local_directory in local_directories:
                assert str(local_directory).encode() not in record, f"{name}에 {local_directory}가 남아 있다"


def test_published_policies_contain_no_source_paths() -> None:
    """저장소에 올린 정책 파일(results/ 아래의 TorchScript)에는 소스 파일의 경로 기록이 남아 있으면 안 된다."""
    results_directory = Path(__file__).resolve().parents[1] / "results"
    policy_paths = [path for path in sorted(results_directory.rglob("*.pt")) if zipfile.is_zipfile(path)]
    assert policy_paths
    for policy_path in policy_paths:
        with zipfile.ZipFile(policy_path) as archive:
            debug_records = [name for name in archive.namelist() if name.endswith(DEBUG_RECORD_SUFFIX)]
        assert debug_records == [], f"{policy_path}에 소스 파일의 경로 기록이 남아 있다"


def test_delay_curriculum_increases_gradually() -> None:
    config = TrainingConfig(UNITREE_H1, METHOD_DELAY, 1, 100, None, "cpu")
    assert [config.compute_max_action_delay_steps(progress) for progress in (0.0, 0.1, 0.2, 0.3, 0.4, 1.0)] == [
        0,
        1,
        2,
        3,
        3,
        3,
    ]
    no_delay_config = TrainingConfig(UNITREE_H1, METHOD_NO_DELAY, 1, 100, None, "cpu")
    assert no_delay_config.compute_max_action_delay_steps(1.0) == 0


def test_each_robot_has_one_pretrained_checkpoint() -> None:
    """추가 학습의 출발점이 되는 Isaac Lab의 체크포인트 파일은 로봇마다 하나뿐이어야 한다."""
    for robot in WALKING_ROBOTS.values():
        checkpoint_names = [path.name for path in robot.training_directory.glob("model_*.pt")]
        assert len(checkpoint_names) == 1
        assert re.fullmatch(r"model_\d+\.pt", checkpoint_names[0])
