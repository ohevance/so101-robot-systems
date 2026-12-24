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
SMALLEST_DIFFERENCE = 1e-9
CONTROL_STEPS_OF_TWO_SECONDS = 2 * table.CONTROL_STEPS_PER_SECOND
NUMBER_OF_RESETS_TO_LOOK_AT = 50
SEED_OF_THE_TEST = 7
FIRST_VALUE_OF_THE_DIFFERENCE_OF_THE_TARGETS = 2 * reach.NUMBER_OF_REACHING_JOINTS
FIRST_VALUE_OF_THE_TARGET = 3 * reach.NUMBER_OF_REACHING_JOINTS
VALUE_AFTER_THE_TARGET = FIRST_VALUE_OF_THE_TARGET + scene.NUMBER_OF_POSITION_VALUES
VALUE_AFTER_THE_VECTOR_TO_THE_TARGET = VALUE_AFTER_THE_TARGET + scene.NUMBER_OF_POSITION_VALUES
CONTROL_STEPS_THAT_REACH_THE_END_OF_ANY_RANGE = 200
ACTION_LARGER_THAN_THE_LARGEST = 2.0
THREE_TARGETS = numpy.array([[0.20, 0.00, 0.10], [0.25, 0.10, 0.05], [0.18, -0.10, 0.15]])
PHYSICS_STEP_OF_THE_ROBOT_FILE = 0.005

pytestmark = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


@pytest.fixture(scope="module")
def model_of_the_environment() -> mujoco.MjModel:
    return reach.build_the_model_of_the_reach_environment()


@pytest.fixture
def environment(model_of_the_environment: mujoco.MjModel) -> Iterator[reach.So101ReachEnvironment]:
    environment = reach.So101ReachEnvironment(model_of_the_environment)
    yield environment
    environment.close()


def test_the_model_has_the_target_ball_and_the_physics_step_of_the_environment(
    model_of_the_environment: mujoco.MjModel,
) -> None:
    assert model_of_the_environment.body(reach.NAME_OF_THE_TARGET).mocapid[0] >= 0
    assert model_of_the_environment.opt.timestep == pytest.approx(table.SECONDS_OF_ONE_PHYSICS_STEP)


def test_the_target_ball_touches_nothing(model_of_the_environment: mujoco.MjModel) -> None:
    ball = model_of_the_environment.geom(reach.NAME_OF_THE_TARGET)
    assert int(ball.contype[0]) == 0
    assert int(ball.conaffinity[0]) == 0


def test_the_model_has_no_block_and_no_box(model_of_the_environment: mujoco.MjModel) -> None:
    names_of_the_bodies = [model_of_the_environment.body(index).name for index in range(model_of_the_environment.nbody)]
    assert scene.NAME_OF_THE_BLOCK not in names_of_the_bodies
    assert scene.NAME_OF_THE_BOX not in names_of_the_bodies


def test_a_model_with_another_physics_step_is_refused() -> None:
    model = reach.build_the_model_of_the_reach_environment()
    model.opt.timestep = PHYSICS_STEP_OF_THE_ROBOT_FILE
    with pytest.raises(ValueError, match="계산 간격"):
        reach.So101ReachEnvironment(model)


@pytest.mark.filterwarnings("ignore:.*Box observation space.*")
def test_the_environment_passes_the_check_of_gymnasium(environment: reach.So101ReachEnvironment) -> None:
    check_env(environment, skip_render_check=True)


def test_the_shapes_of_the_action_and_the_observation(environment: reach.So101ReachEnvironment) -> None:
    observation, _ = environment.reset(seed=SEED_OF_THE_TEST)
    assert environment.action_space.shape == (reach.NUMBER_OF_REACHING_JOINTS,)
    assert observation.shape == (reach.NUMBER_OF_OBSERVED_VALUES,)
    assert observation.dtype == numpy.float32


def test_random_targets_are_inside_the_range(environment: reach.So101ReachEnvironment) -> None:
    for number_of_the_reset in range(NUMBER_OF_RESETS_TO_LOOK_AT):
        environment.reset(seed=SEED_OF_THE_TEST + number_of_the_reset)
        targets = environment.positions_of_the_targets
        assert targets.shape == (reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE, scene.NUMBER_OF_POSITION_VALUES)
        assert numpy.all(targets >= numpy.array(reach.LOWEST_POSITION_OF_A_TARGET))
        assert numpy.all(targets <= numpy.array(reach.HIGHEST_POSITION_OF_A_TARGET))


def test_the_same_seed_gives_the_same_targets(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    first_targets = environment.positions_of_the_targets.copy()
    environment.reset(seed=SEED_OF_THE_TEST)
    assert numpy.array_equal(environment.positions_of_the_targets, first_targets)


def test_the_targets_can_be_given_in_the_options(environment: reach.So101ReachEnvironment) -> None:
    observation, information = environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: THREE_TARGETS})
    assert numpy.allclose(observation[FIRST_VALUE_OF_THE_TARGET:VALUE_AFTER_THE_TARGET], THREE_TARGETS[0])
    assert information["position_of_the_target"] == pytest.approx(tuple(THREE_TARGETS[0]))


def test_targets_of_a_wrong_shape_are_refused(environment: reach.So101ReachEnvironment) -> None:
    with pytest.raises(ValueError, match="목표는"):
        environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: THREE_TARGETS[:2]})


def test_an_action_of_a_wrong_shape_is_refused(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    with pytest.raises(ValueError, match="행동은"):
        environment.step(numpy.zeros(table.NUMBER_OF_JOINTS, dtype=numpy.float32))


def test_an_episode_is_twelve_seconds_and_the_target_changes_every_four_seconds(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: THREE_TARGETS})
    action = environment.action_that_keeps_the_targets
    steps_when_the_time_of_a_target_was_over = []
    for step in range(1, reach.CONTROL_STEPS_OF_ONE_EPISODE + 1):
        observation, _, terminated, truncated, information = environment.step(action)
        assert not terminated
        assert truncated == (step == reach.CONTROL_STEPS_OF_ONE_EPISODE)
        target_of_this_step = (step - 1) // reach.CONTROL_STEPS_FOR_ONE_TARGET
        assert information["number_of_the_target"] == target_of_this_step
        if information["time_for_this_target_is_over"]:
            steps_when_the_time_of_a_target_was_over.append(step)
        target_of_the_next_step = min(
            step // reach.CONTROL_STEPS_FOR_ONE_TARGET, reach.NUMBER_OF_TARGETS_IN_ONE_EPISODE - 1
        )
        target_in_the_observation = observation[FIRST_VALUE_OF_THE_TARGET:VALUE_AFTER_THE_TARGET]
        assert numpy.allclose(target_in_the_observation, THREE_TARGETS[target_of_the_next_step])
    assert steps_when_the_time_of_a_target_was_over == [
        reach.CONTROL_STEPS_FOR_ONE_TARGET,
        2 * reach.CONTROL_STEPS_FOR_ONE_TARGET,
        3 * reach.CONTROL_STEPS_FOR_ONE_TARGET,
    ]


def test_keeping_the_start_pose_keeps_the_gripper_where_it_was(environment: reach.So101ReachEnvironment) -> None:
    _, information = environment.reset(seed=SEED_OF_THE_TEST)
    position_at_the_start = numpy.array(information["position_of_the_gripper"])
    for _ in range(CONTROL_STEPS_OF_TWO_SECONDS):
        _, _, _, _, information = environment.step(environment.action_that_keeps_the_targets)
    moved = numpy.linalg.norm(numpy.array(information["position_of_the_gripper"]) - position_at_the_start)
    assert moved < ONE_MILLIMETER


def test_the_gripper_joint_is_held_at_the_start_pose(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    index_of_the_gripper = scene.NAMES_OF_THE_ARM_JOINTS.index(reach.NAME_OF_THE_GRIPPER_JOINT)
    actuator_of_the_gripper = environment.indices_of_all_actuators[index_of_the_gripper]
    for _ in range(table.CONTROL_STEPS_PER_SECOND):
        action = random_numbers.uniform(-1.0, 1.0, size=reach.NUMBER_OF_REACHING_JOINTS)
        environment.step(action)
        target_of_the_gripper = environment.data.ctrl[actuator_of_the_gripper]
        assert target_of_the_gripper == pytest.approx(table.START_POSE_OF_THE_ARM_IN_RADIANS[index_of_the_gripper])


def test_a_target_at_the_gripper_is_a_success_and_the_reward_is_the_largest(
    environment: reach.So101ReachEnvironment,
) -> None:
    _, information = environment.reset(seed=SEED_OF_THE_TEST)
    targets_at_the_gripper = numpy.tile(information["position_of_the_gripper"], (3, 1))
    environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets_at_the_gripper})
    _, reward, _, _, information = environment.step(environment.action_that_keeps_the_targets)
    assert information["is_success"]
    assert information["distance_in_meters"] < ONE_MILLIMETER
    assert reward == pytest.approx(reach.WEIGHT_OF_BEING_NEAR, abs=ONE_HUNDREDTH)


def test_a_far_target_is_not_a_success_and_the_reward_is_what_the_distance_gives(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: THREE_TARGETS})
    _, reward, _, _, information = environment.step(environment.action_that_keeps_the_targets)
    nothing = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS)
    assert not information["is_success"]
    assert information["distance_in_meters"] > reach.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
    reward_of_the_distance_alone = reach.reward_of_a_step(information["distance_in_meters"], nothing, nothing)
    assert reward == pytest.approx(reward_of_the_distance_alone, abs=ONE_MILLIMETER)


def test_the_vector_to_the_target_is_in_the_observation(environment: reach.So101ReachEnvironment) -> None:
    observation, information = environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: THREE_TARGETS})
    expected_vector = THREE_TARGETS[0] - numpy.array(information["position_of_the_gripper"])
    vector_in_the_observation = observation[VALUE_AFTER_THE_TARGET:VALUE_AFTER_THE_VECTOR_TO_THE_TARGET]
    assert numpy.allclose(vector_in_the_observation, expected_vector, atol=ONE_MILLIMETER / 10)


def test_the_largest_error_of_a_success_is_half_the_side_of_the_block() -> None:
    assert reach.LARGEST_ERROR_OF_A_SUCCESS_IN_METERS == pytest.approx(scene.SIDE_OF_THE_BLOCK / 2)


def test_the_reward_at_the_target_without_any_motion_is_the_weight_of_being_near() -> None:
    nothing = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS)
    assert reach.reward_of_a_step(0.0, nothing, nothing) == pytest.approx(reach.WEIGHT_OF_BEING_NEAR)


def test_the_reward_grows_as_the_gripper_comes_nearer() -> None:
    nothing = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS)
    rewards = [reach.reward_of_a_step(distance, nothing, nothing) for distance in (0.20, 0.10, 0.05, 0.02, 0.01, 0.0)]
    assert rewards == sorted(rewards)


def test_the_reward_adds_the_four_terms() -> None:
    distance = 0.1
    action = numpy.array([0.1, 0.0, 0.0, 0.0, 0.2])
    speeds = numpy.array([1.0, 2.0, 0.0, 0.0, 0.0])
    nearness = 1.0 - numpy.tanh(distance / reach.DISTANCE_WHERE_BEING_NEAR_STARTS_TO_COUNT)
    expected = reach.WEIGHT_OF_BEING_NEAR * nearness - (
        reach.WEIGHT_OF_THE_DISTANCE * distance
        + reach.WEIGHT_OF_THE_SIZE_OF_THE_ACTION * (0.1**2 + 0.2**2)
        + reach.WEIGHT_OF_THE_JOINT_SPEED * (1.0**2 + 2.0**2)
    )
    assert reach.reward_of_a_step(distance, action, speeds) == pytest.approx(expected)


def test_an_action_beyond_one_costs_more_than_an_action_of_one() -> None:
    nothing = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS)
    action_of_one = numpy.ones(reach.NUMBER_OF_REACHING_JOINTS)
    action_beyond_one = numpy.full(reach.NUMBER_OF_REACHING_JOINTS, ACTION_LARGER_THAN_THE_LARGEST)
    reward_of_one = reach.reward_of_a_step(0.0, action_of_one, nothing)
    reward_beyond_one = reach.reward_of_a_step(0.0, action_beyond_one, nothing)
    assert reward_beyond_one < reward_of_one < reach.reward_of_a_step(0.0, nothing, nothing)


def test_an_action_of_one_moves_the_target_of_a_joint_by_the_largest_change(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    targets_at_the_start = environment.targets_of_the_joints.copy()
    action = numpy.array([1.0, 0.0, -1.0, 0.0, 0.5], dtype=numpy.float32)
    environment.step(action)
    moved = environment.targets_of_the_joints - targets_at_the_start
    assert moved == pytest.approx(action * reach.LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP)


def test_an_action_beyond_one_moves_the_target_no_farther_than_one_does(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    targets_at_the_start = environment.targets_of_the_joints.copy()
    action = numpy.full(reach.NUMBER_OF_REACHING_JOINTS, ACTION_LARGER_THAN_THE_LARGEST, dtype=numpy.float32)
    environment.step(action)
    moved = environment.targets_of_the_joints - targets_at_the_start
    largest_change = numpy.full(reach.NUMBER_OF_REACHING_JOINTS, reach.LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP)
    assert moved == pytest.approx(largest_change)


def test_the_targets_of_the_joints_never_leave_the_range_of_the_joints(
    environment: reach.So101ReachEnvironment,
) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    action = numpy.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=numpy.float32)
    for _ in range(CONTROL_STEPS_THAT_REACH_THE_END_OF_ANY_RANGE):
        environment.step(action)
    assert numpy.all(environment.targets_of_the_joints <= environment.highest_targets)
    assert numpy.all(environment.targets_of_the_joints >= environment.lowest_targets)
    assert environment.targets_of_the_joints[0] == pytest.approx(environment.highest_targets[0])
    assert environment.targets_of_the_joints[1] == pytest.approx(environment.lowest_targets[1])


def test_an_action_that_is_not_finite_is_refused(environment: reach.So101ReachEnvironment) -> None:
    environment.reset(seed=SEED_OF_THE_TEST)
    action = numpy.zeros(reach.NUMBER_OF_REACHING_JOINTS, dtype=numpy.float32)
    action[2] = numpy.nan
    with pytest.raises(ValueError, match="유한"):
        environment.step(action)


def test_the_difference_between_the_targets_and_the_angles_of_the_joints_is_in_the_observation(
    environment: reach.So101ReachEnvironment,
) -> None:
    observation, _ = environment.reset(seed=SEED_OF_THE_TEST)
    difference_at_the_start = observation[FIRST_VALUE_OF_THE_DIFFERENCE_OF_THE_TARGETS:FIRST_VALUE_OF_THE_TARGET]
    assert numpy.allclose(difference_at_the_start, 0.0, atol=SMALLEST_DIFFERENCE)
    action = numpy.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=numpy.float32)
    observation, _, _, _, _ = environment.step(action)
    angles = observation[: reach.NUMBER_OF_REACHING_JOINTS]
    difference = observation[FIRST_VALUE_OF_THE_DIFFERENCE_OF_THE_TARGETS:FIRST_VALUE_OF_THE_TARGET]
    assert numpy.allclose(angles + difference, environment.targets_of_the_joints, atol=ONE_MILLIMETER / 10)
    assert difference[0] > 0.0
