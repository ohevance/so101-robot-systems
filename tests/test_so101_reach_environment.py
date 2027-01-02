"""팔 뻗기 환경(reinforcement_learning/so101_reach_environment.py)의 테스트.

MuJoCo나 Gymnasium이 설치돼 있지 않거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
모델은 reinforcement_learning/fetch_so101_model.sh로 받는다.
"""

from collections.abc import Iterator

import pytest

mujoco = pytest.importorskip("mujoco")
numpy = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

import so101_reach_environment as reach  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
import so101_table_environment as table  # noqa: E402  위와 같은 이유다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
from gymnasium.utils.env_checker import check_env  # noqa: E402  위와 같은 이유다.

ONE_MILLIMETER = 0.001
ONE_HUNDREDTH = 0.01
MIN_DIFFERENCE = 1e-9
TWO_SECOND_CONTROL_STEPS = 2 * table.CONTROL_STEPS_PER_SECOND
CHECKED_RESET_COUNT = 50
TEST_SEED = 7
TARGET_ERROR_START = 2 * reach.REACHING_JOINT_COUNT
TARGET_START = 3 * reach.REACHING_JOINT_COUNT
TARGET_END = TARGET_START + scene.NUMBER_OF_POSITION_VALUES
TARGET_VECTOR_END = TARGET_END + scene.NUMBER_OF_POSITION_VALUES
CONTROL_STEPS_TO_REACH_RANGE_LIMIT = 200
ACTION_ABOVE_MAX = 2.0
THREE_TARGETS = numpy.array([[0.20, 0.00, 0.10], [0.25, 0.10, 0.05], [0.18, -0.10, 0.15]])
ROBOT_FILE_PHYSICS_STEP = 0.005

pytestmark = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


@pytest.fixture(scope="module")
def table_model() -> mujoco.MjModel:
    return reach.build_the_model_of_the_reach_environment()


@pytest.fixture
def environment(table_model: mujoco.MjModel) -> Iterator[reach.So101ReachEnvironment]:
    environment = reach.So101ReachEnvironment(table_model)
    yield environment
    environment.close()


def test_model_has_target_ball_and_environment_physics_step(
    table_model: mujoco.MjModel,
) -> None:
    assert table_model.body(reach.NAME_OF_THE_TARGET).mocapid[0] >= 0
    assert table_model.opt.timestep == pytest.approx(table.SECONDS_OF_ONE_PHYSICS_STEP)


def test_target_ball_has_no_contacts(table_model: mujoco.MjModel) -> None:
    ball = table_model.geom(reach.NAME_OF_THE_TARGET)
    assert int(ball.contype[0]) == 0
    assert int(ball.conaffinity[0]) == 0


def test_model_has_no_block_and_no_box(table_model: mujoco.MjModel) -> None:
    body_names = [table_model.body(index).name for index in range(table_model.nbody)]
    assert scene.NAME_OF_THE_BLOCK not in body_names
    assert scene.NAME_OF_THE_BOX not in body_names


def test_model_with_other_physics_step_is_rejected() -> None:
    model = reach.build_the_model_of_the_reach_environment()
    model.opt.timestep = ROBOT_FILE_PHYSICS_STEP
    with pytest.raises(ValueError, match="계산 간격"):
        reach.So101ReachEnvironment(model)


@pytest.mark.filterwarnings("ignore:.*Box observation space.*")
def test_environment_passes_gymnasium_check(environment: reach.So101ReachEnvironment) -> None:
    check_env(environment, skip_render_check=True)


def test_action_and_observation_shapes(environment: reach.So101ReachEnvironment) -> None:
    observation, _ = environment.reset(seed=TEST_SEED)
    assert environment.action_space.shape == (reach.REACHING_JOINT_COUNT,)
    assert observation.shape == (reach.OBSERVATION_SIZE,)
    assert observation.dtype == numpy.float32


def test_random_targets_are_within_range(environment: reach.So101ReachEnvironment) -> None:
    for reset_index in range(CHECKED_RESET_COUNT):
        environment.reset(seed=TEST_SEED + reset_index)
        targets = environment.target_positions
        assert targets.shape == (reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE, scene.NUMBER_OF_POSITION_VALUES)
        assert numpy.all(targets >= numpy.array(reach.MIN_TARGET_POSITION))
        assert numpy.all(targets <= numpy.array(reach.MAX_TARGET_POSITION))


def test_same_seed_gives_same_targets(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=TEST_SEED)
    first_targets = environment.target_positions.copy()
    environment.reset(seed=TEST_SEED)
    assert numpy.array_equal(environment.target_positions, first_targets)


def test_targets_can_be_given_in_options(environment: reach.So101ReachEnvironment) -> None:
    observation, information = environment.reset(options={reach.TARGETS_OPTION_KEY: THREE_TARGETS})
    assert numpy.allclose(observation[TARGET_START:TARGET_END], THREE_TARGETS[0])
    assert information["target_position"] == pytest.approx(tuple(THREE_TARGETS[0]))


def test_targets_of_wrong_shape_are_rejected(environment: reach.So101ReachEnvironment) -> None:
    with pytest.raises(ValueError, match="목표는"):
        environment.reset(options={reach.TARGETS_OPTION_KEY: THREE_TARGETS[:2]})


def test_action_of_wrong_shape_is_rejected(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=TEST_SEED)
    with pytest.raises(ValueError, match="명령은"):
        environment.step(numpy.zeros(table.NUMBER_OF_JOINTS, dtype=numpy.float32))


def test_episode_is_twelve_seconds_with_new_target_every_four_seconds(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(options={reach.TARGETS_OPTION_KEY: THREE_TARGETS})
    action = environment.make_hold_action
    target_end_steps = []
    for step in range(1, reach.CONTROL_STEPS_PER_EPISODE + 1):
        observation, _, terminated, truncated, information = environment.step(action)
        assert not terminated
        assert truncated == (step == reach.CONTROL_STEPS_PER_EPISODE)
        current_target = (step - 1) // reach.CONTROL_STEPS_PER_TARGET
        assert information["target_index"] == current_target
        if information["time_for_this_target_is_over"]:
            target_end_steps.append(step)
        next_step_target = min(step // reach.CONTROL_STEPS_PER_TARGET, reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE - 1)
        observed_target = observation[TARGET_START:TARGET_END]
        assert numpy.allclose(observed_target, THREE_TARGETS[next_step_target])
    assert target_end_steps == [
        reach.CONTROL_STEPS_PER_TARGET,
        2 * reach.CONTROL_STEPS_PER_TARGET,
        3 * reach.CONTROL_STEPS_PER_TARGET,
    ]


def test_hold_action_keeps_gripper_in_place(environment: reach.So101ReachEnvironment) -> None:
    _, information = environment.reset(seed=TEST_SEED)
    initial_position = numpy.array(information["gripper_position"])
    for _ in range(TWO_SECOND_CONTROL_STEPS):
        _, _, _, _, information = environment.step(environment.make_hold_action)
    movement = numpy.linalg.norm(numpy.array(information["gripper_position"]) - initial_position)
    assert movement < ONE_MILLIMETER


def test_gripper_joint_is_held_at_start_pose(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=TEST_SEED)
    random_generator = numpy.random.default_rng(TEST_SEED)
    gripper_index = scene.NAMES_OF_THE_ARM_JOINTS.index(reach.GRIPPER_JOINT_NAME)
    gripper_actuator = environment.all_actuator_indices[gripper_index]
    for _ in range(table.CONTROL_STEPS_PER_SECOND):
        action = random_generator.uniform(-1.0, 1.0, size=reach.REACHING_JOINT_COUNT)
        environment.step(action)
        gripper_target = environment.data.ctrl[gripper_actuator]
        assert gripper_target == pytest.approx(table.START_POSE_OF_THE_ARM_IN_RADIANS[gripper_index])


def test_target_at_gripper_is_a_success_with_max_reward(
    environment: reach.So101ReachEnvironment,
) -> None:
    _, information = environment.reset(seed=TEST_SEED)
    gripper_targets = numpy.tile(information["gripper_position"], (3, 1))
    environment.reset(options={reach.TARGETS_OPTION_KEY: gripper_targets})
    _, reward, _, _, information = environment.step(environment.make_hold_action)
    assert information["is_success"]
    assert information["distance_m"] < ONE_MILLIMETER
    assert reward == pytest.approx(reach.NEARNESS_WEIGHT, abs=ONE_HUNDREDTH)


def test_far_target_is_not_a_success(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(options={reach.TARGETS_OPTION_KEY: THREE_TARGETS})
    _, reward, _, _, information = environment.step(environment.make_hold_action)
    zero_action = numpy.zeros(reach.REACHING_JOINT_COUNT)
    assert not information["is_success"]
    assert information["distance_m"] > reach.SUCCESS_THRESHOLD_M
    distance_alone_reward = reach.compute_step_reward(information["distance_m"], zero_action, zero_action)
    assert reward == pytest.approx(distance_alone_reward, abs=ONE_MILLIMETER)


def test_observation_contains_vector_to_target(environment: reach.So101ReachEnvironment) -> None:
    observation, information = environment.reset(options={reach.TARGETS_OPTION_KEY: THREE_TARGETS})
    expected_vector = THREE_TARGETS[0] - numpy.array(information["gripper_position"])
    observed_vector = observation[TARGET_END:TARGET_VECTOR_END]
    assert numpy.allclose(observed_vector, expected_vector, atol=ONE_MILLIMETER / 10)


def test_success_threshold_is_half_the_block_side() -> None:
    assert reach.SUCCESS_THRESHOLD_M == pytest.approx(scene.SIDE_OF_THE_BLOCK / 2)


def test_reward_at_target_without_motion_is_nearness_weight() -> None:
    zero_action = numpy.zeros(reach.REACHING_JOINT_COUNT)
    assert reach.compute_step_reward(0.0, zero_action, zero_action) == pytest.approx(reach.NEARNESS_WEIGHT)


def test_reward_grows_as_gripper_approaches() -> None:
    zero_action = numpy.zeros(reach.REACHING_JOINT_COUNT)
    rewards = [
        reach.compute_step_reward(distance, zero_action, zero_action)
        for distance in (0.20, 0.10, 0.05, 0.02, 0.01, 0.0)
    ]
    assert rewards == sorted(rewards)


def test_reward_adds_four_terms() -> None:
    distance = 0.1
    action = numpy.array([0.1, 0.0, 0.0, 0.0, 0.2])
    speeds = numpy.array([1.0, 2.0, 0.0, 0.0, 0.0])
    nearness = 1.0 - numpy.tanh(distance / reach.NEARNESS_SCALE_M)
    expected = reach.NEARNESS_WEIGHT * nearness - (
        reach.DISTANCE_WEIGHT * distance
        + reach.ACTION_SIZE_WEIGHT * (0.1**2 + 0.2**2)
        + reach.JOINT_SPEED_WEIGHT * (1.0**2 + 2.0**2)
    )
    assert reach.compute_step_reward(distance, action, speeds) == pytest.approx(expected)


def test_action_beyond_one_costs_more() -> None:
    zero_action = numpy.zeros(reach.REACHING_JOINT_COUNT)
    action_of_one = numpy.ones(reach.REACHING_JOINT_COUNT)
    action_beyond_one = numpy.full(reach.REACHING_JOINT_COUNT, ACTION_ABOVE_MAX)
    reward_of_one = reach.compute_step_reward(0.0, action_of_one, zero_action)
    reward_beyond_one = reach.compute_step_reward(0.0, action_beyond_one, zero_action)
    assert reward_beyond_one < reward_of_one < reach.compute_step_reward(0.0, zero_action, zero_action)


def test_action_of_one_moves_joint_target_by_max_change(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=TEST_SEED)
    initial_targets = environment.joint_targets.copy()
    action = numpy.array([1.0, 0.0, -1.0, 0.0, 0.5], dtype=numpy.float32)
    environment.step(action)
    movement = environment.joint_targets - initial_targets
    assert movement == pytest.approx(action * reach.MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD)


def test_action_beyond_one_moves_target_like_one(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=TEST_SEED)
    initial_targets = environment.joint_targets.copy()
    action = numpy.full(reach.REACHING_JOINT_COUNT, ACTION_ABOVE_MAX, dtype=numpy.float32)
    environment.step(action)
    movement = environment.joint_targets - initial_targets
    max_change = numpy.full(reach.REACHING_JOINT_COUNT, reach.MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD)
    assert movement == pytest.approx(max_change)


def test_joint_targets_stay_within_joint_ranges(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=TEST_SEED)
    action = numpy.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=numpy.float32)
    for _ in range(CONTROL_STEPS_TO_REACH_RANGE_LIMIT):
        environment.step(action)
    assert numpy.all(environment.joint_targets <= environment.highest_targets)
    assert numpy.all(environment.joint_targets >= environment.lowest_targets)
    assert environment.joint_targets[0] == pytest.approx(environment.highest_targets[0])
    assert environment.joint_targets[1] == pytest.approx(environment.lowest_targets[1])


def test_non_finite_action_is_rejected(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=TEST_SEED)
    action = numpy.zeros(reach.REACHING_JOINT_COUNT, dtype=numpy.float32)
    action[2] = numpy.nan
    with pytest.raises(ValueError, match="유한"):
        environment.step(action)


def test_observation_contains_joint_target_errors(
    environment: reach.So101ReachEnvironment,
) -> None:
    observation, _ = environment.reset(seed=TEST_SEED)
    initial_difference = observation[TARGET_ERROR_START:TARGET_START]
    assert numpy.allclose(initial_difference, 0.0, atol=MIN_DIFFERENCE)
    action = numpy.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=numpy.float32)
    observation, _, _, _, _ = environment.step(action)
    angles = observation[: reach.REACHING_JOINT_COUNT]
    difference = observation[TARGET_ERROR_START:TARGET_START]
    assert numpy.allclose(angles + difference, environment.joint_targets, atol=ONE_MILLIMETER / 10)
    assert difference[0] > 0.0
