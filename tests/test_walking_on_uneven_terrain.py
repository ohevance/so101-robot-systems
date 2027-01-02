"""울퉁불퉁한 바닥에서의 보행 테스트.

바닥의 높이가 설정한 대로인가, 로봇마다 정해 준 바닥 종류에 놓이는가, 바닥이 조금씩 더 울퉁불퉁해지는가.
"""

import itertools

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from evaluate_walking_in_mujoco import make_evaluation_conditions  # noqa: E402  위와 같은 이유다.
from mujoco_walking_simulation import (  # noqa: E402  위와 같은 이유다.
    BASE_DOF_COUNT,
    EPISODE_DURATION_S,
    INITIAL_VELOCITY_RANGE,
    SimulationSettings,
    WalkingSimulation,
    build_model,
)
from parallel_walking_environment import (  # noqa: E402  위와 같은 이유다.
    EPISODE_STEPS,
    MAX_SHORT_EPISODE_STEPS,
    MIN_SHORT_EPISODE_STEPS,
    TRUNK_MASS_VARIANT_COUNT,
    ParallelWalkingEnvironment,
)
from train_walking_on_uneven_terrain import (  # noqa: E402  위와 같은 이유다.
    EVALUATION_EPISODES_PER_TERRAIN,
    EVALUATION_GROUP_COUNT,
    SHORT_EPISODE_FRACTION,
    TERRAIN_HEIGHTS_M,
    TRAINING_INITIAL_VELOCITY_RANGE,
    compute_max_terrain_level,
)
from uneven_terrain import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    FLOOR_GEOM_NAME,
    FOOTPRINT_HALF_SIZE_M,
    MAX_SPAWN_OFFSET_M,
    TERRAIN_HALF_SIZE_M,
    find_max_terrain_height,
    make_normalized_height_grid,
)
from walking_robots import UNITREE_G1, UNITREE_GO2, UNITREE_H1  # noqa: E402  위와 같은 이유다.

TERRAIN_HEIGHT_M = 0.06
MAX_WALKING_SPEED_MPS = 1.0  # m/s
UNEVEN_TERRAIN = SimulationSettings(uses_stiff_contact=True, terrain_height_m=TERRAIN_HEIGHT_M)

needs_robot_models = pytest.mark.skipif(
    not UNITREE_GO2.scene_path.is_file(), reason="보행 로봇의 모델 파일을 내려받지 않은 PC"
)


def read_terrain_height(model: mujoco.MjModel, x_position: float, y_position: float) -> float:
    """(x, y) 위치에서 위에서 아래로 광선을 쏘아, 광선이 바닥에 닿는 높이를 구한다."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start = numpy.array([x_position, y_position, 5.0])
    distance = mujoco.mj_ray(
        model, data, start, numpy.array([0.0, 0.0, -1.0]), None, 1, -1, numpy.zeros(1, numpy.int32)
    )
    return float(start[2] - distance)


def test_height_grid_is_normalized() -> None:
    heights = make_normalized_height_grid()
    assert heights.min() == pytest.approx(0.0, abs=1e-4)
    assert heights.max() == pytest.approx(1.0, abs=1e-4)
    assert numpy.array_equal(heights, make_normalized_height_grid())


def test_straight_walk_stays_on_terrain() -> None:
    assert MAX_SPAWN_OFFSET_M + MAX_WALKING_SPEED_MPS * EPISODE_DURATION_S < TERRAIN_HALF_SIZE_M


@needs_robot_models
def test_terrain_height_range_matches_setting() -> None:
    model = build_model(UNITREE_GO2, UNEVEN_TERRAIN)
    assert model.geom(FLOOR_GEOM_NAME).type[0] == mujoco.mjtGeom.mjGEOM_HFIELD
    heights = []
    for x_position in numpy.arange(4.0, 12.0, 0.4):
        heights += [read_terrain_height(model, float(x_position), y_position) for y_position in (-6.0, -4.0, 4.0, 6.0)]
    assert min(heights) >= -0.5 * TERRAIN_HEIGHT_M - 1e-6
    assert max(heights) <= 0.5 * TERRAIN_HEIGHT_M + 1e-6
    assert max(heights) - min(heights) > 0.7 * TERRAIN_HEIGHT_M


@needs_robot_models
def test_flat_floor_is_unchanged() -> None:
    model = build_model(UNITREE_GO2, SimulationSettings(uses_stiff_contact=True))
    assert model.geom(FLOOR_GEOM_NAME).type[0] == mujoco.mjtGeom.mjGEOM_PLANE


@needs_robot_models
def test_max_terrain_height_matches_ray_cast() -> None:
    model = build_model(UNITREE_GO2, UNEVEN_TERRAIN)
    offsets = numpy.linspace(-FOOTPRINT_HALF_SIZE_M, FOOTPRINT_HALF_SIZE_M, 7)
    for x_position, y_position in numpy.random.default_rng(5).uniform(4.0, 12.0, (6, 2)):
        footprint = [
            (x_position + offset_x, y_position + offset_y) for offset_x, offset_y in itertools.product(offsets, offsets)
        ]
        ray_cast_height = max(read_terrain_height(model, *position_xy) for position_xy in footprint)
        (max_height,) = find_max_terrain_height(
            numpy.array([[x_position, y_position]]), numpy.array([TERRAIN_HEIGHT_M])
        )
        # 시뮬레이터는 네 점 사이의 면을 삼각형 두 개로 나눠서 계산한다. 그만큼의 차이는 허용한다.
        assert max_height == pytest.approx(ray_cast_height, abs=0.2 * TERRAIN_HEIGHT_M)


@needs_robot_models
@pytest.mark.parametrize("robot", [UNITREE_H1, UNITREE_G1, UNITREE_GO2])
def test_robot_spawns_on_terrain_surface(robot: object) -> None:
    simulation = WalkingSimulation(robot, UNEVEN_TERRAIN)
    spawn_positions = []
    for seed in range(8):
        simulation.reset(numpy.random.default_rng(seed))
        position_xy = simulation.data.qpos[:2].copy()
        (terrain_height,) = find_max_terrain_height(position_xy[None], numpy.array([TERRAIN_HEIGHT_M]))
        assert -0.5 * TERRAIN_HEIGHT_M <= terrain_height <= 0.5 * TERRAIN_HEIGHT_M
        assert simulation.data.qpos[2] == pytest.approx(robot.initial_base_height_m + terrain_height)
        deepest_penetration = min((contact.dist for contact in simulation.data.contact), default=0.0)
        assert deepest_penetration > -0.01
        spawn_positions.append(tuple(position_xy))
    assert len(set(spawn_positions)) == len(spawn_positions)


@pytest.mark.parametrize("robot", [UNITREE_H1, UNITREE_G1, UNITREE_GO2])
def test_terrain_conditions_differ_only_in_height(robot: object) -> None:
    conditions = make_evaluation_conditions(robot.name)
    flat_settings = conditions["firm_floor"]
    for height_cm in (2, 4, 6, 8):
        terrain_settings = conditions[f"bumps_{height_cm}cm"]
        assert terrain_settings.terrain_height_m == pytest.approx(height_cm / 100.0)
        assert terrain_settings.uses_stiff_contact == flat_settings.uses_stiff_contact
        assert terrain_settings.joint_damping == flat_settings.joint_damping


@needs_robot_models
def test_each_environment_uses_its_terrain_level() -> None:
    environment = ParallelWalkingEnvironment(
        UNITREE_GO2, 20, 1, UNEVEN_TERRAIN, terrain_heights_m=(0.0, 0.04, 0.08), thread_count=1
    )
    assert environment.terrain_levels.tolist() == [0] * 20
    terrain_levels = numpy.arange(20) % 3
    environment.reset(numpy.arange(20), terrain_levels)
    assert environment.terrain_levels.tolist() == terrain_levels.tolist()
    trunk_body_name = UNITREE_GO2.trunk_body_name
    for environment_id in range(20):
        model = environment.models[environment_id]
        same_mass_model = environment.models_by_terrain_level[0][environment_id % TRUNK_MASS_VARIANT_COUNT]
        assert model.body(trunk_body_name).mass[0] == same_mass_model.body(trunk_body_name).mass[0]
        start = environment.qpos_start
        position_xy = environment.states[environment_id : environment_id + 1, start : start + 2]
        terrain_height = find_max_terrain_height(
            position_xy, numpy.array([(0.0, 0.04, 0.08)[terrain_levels[environment_id]]])
        )[0]
        assert environment.states[environment_id, start + 2] == pytest.approx(
            UNITREE_GO2.initial_base_height_m + terrain_height
        )
    environment.max_terrain_level = 1
    environment.reset(numpy.arange(20))
    assert set(environment.terrain_levels.tolist()) <= {0, 1}
    step_result = environment.step(numpy.zeros((20, len(UNITREE_GO2.joint_names))))
    assert not step_result.has_fallen.any()


@needs_robot_models
def test_training_uses_larger_initial_velocity() -> None:
    """출발할 때 몸통에 주는 초기 속도의 최댓값은 평가할 때 0.5, 학습할 때 0.75다."""
    max_initial_velocities = []
    for options in ({}, {"initial_velocity_range": TRAINING_INITIAL_VELOCITY_RANGE}):
        environment = ParallelWalkingEnvironment(UNITREE_GO2, 200, 1, UNEVEN_TERRAIN, thread_count=1, **options)
        start = environment.qvel_start
        max_initial_velocities.append(float(numpy.abs(environment.states[:, start : start + BASE_DOF_COUNT]).max()))
    assert max_initial_velocities[0] == pytest.approx(INITIAL_VELOCITY_RANGE, abs=0.01)
    assert max_initial_velocities[1] == pytest.approx(TRAINING_INITIAL_VELOCITY_RANGE, abs=0.01)


@needs_robot_models
def test_short_episodes_time_out_early() -> None:
    environment = ParallelWalkingEnvironment(
        UNITREE_GO2, 9, 1, UNEVEN_TERRAIN, short_episode_fraction=SHORT_EPISODE_FRACTION, thread_count=1
    )
    short_limits, full_limits = environment.episode_step_limits[:3], environment.episode_step_limits[3:]
    assert all(MIN_SHORT_EPISODE_STEPS <= step_limit <= MAX_SHORT_EPISODE_STEPS for step_limit in short_limits)
    assert full_limits.tolist() == [EPISODE_STEPS] * 6
    environment.episode_steps = environment.episode_step_limits - 1
    environment.episode_steps[4] = MAX_SHORT_EPISODE_STEPS
    step_result = environment.step(numpy.zeros((environment.environment_count, len(UNITREE_GO2.joint_names))))
    assert step_result.is_timed_out.tolist() == [True] * 4 + [False] + [True] * 4


def test_terrain_curriculum_increases_gradually() -> None:
    assert [compute_max_terrain_level(progress) for progress in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 1.0)] == [
        0,
        1,
        2,
        2,
        3,
        4,
        5,
        5,
    ]
    assert TERRAIN_HEIGHTS_M == pytest.approx((0.0, 0.02, 0.04, 0.06, 0.08, 0.1))
    assert EVALUATION_EPISODES_PER_TERRAIN * EVALUATION_GROUP_COUNT == 224
