"""과제 환경(reinforcement_learning/so101_table_environment.py)의 테스트.

MuJoCo나 Gymnasium이 설치돼 있지 않거나 SO-101 모델을 아직 받지 않은 곳에서는 건너뛴다.
모델은 reinforcement_learning/fetch_so101_model.sh로 받는다.
"""

from collections.abc import Iterator

import pytest

mujoco = pytest.importorskip("mujoco")
numpy = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

import so101_table_environment as table  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
from gymnasium.utils.env_checker import check_env  # noqa: E402  위와 같은 이유다.

ONE_MILLIMETER = 0.001
TENTH_DEGREE_RAD = 0.1 * numpy.pi / 180.0
DROP_HEIGHT_ABOVE_RIM_M = 0.05
TWO_SECOND_CONTROL_STEPS = 2 * table.CONTROL_STEPS_PER_SECOND
CONTROL_STEPS_LEFT_WHEN_BLOCK_IS_DROPPED_LATE = 15
BLOCK_POSITION_START = 15
BLOCK_POSITION_END = 18

requires_so101_model = pytest.mark.skipif(
    not scene.SO101_MODEL_FILE.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


@pytest.fixture(scope="module")
def table_model() -> mujoco.MjModel:
    return table.build_the_model_of_the_environment()


@pytest.fixture
def environment(table_model: mujoco.MjModel) -> Iterator[table.So101TableEnvironment]:
    environment = table.So101TableEnvironment(table_model)
    yield environment
    environment.close()


def place_block_above_box(environment: table.So101TableEnvironment) -> None:
    box_x, box_y = scene.CENTER_OF_THE_BOX
    height = scene.BOX_FLOOR_THICKNESS_M + scene.BOX_INNER_HEIGHT_M + DROP_HEIGHT_ABOVE_RIM_M
    scene.place_block_at(environment.model, environment.data, (box_x, box_y, height))


def test_control_step_is_one_thirtieth_of_a_second() -> None:
    control_step_s = table.SECONDS_OF_ONE_PHYSICS_STEP * table.PHYSICS_STEPS_PER_CONTROL_STEP

    assert control_step_s == pytest.approx(1.0 / 30.0)
    assert table.CONTROL_STEPS_OF_ONE_TRIAL == 1200
    assert table.CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX == 30


def test_extreme_actions_give_joint_range_limits() -> None:
    min_targets = numpy.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    max_targets = numpy.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0])

    targets_at_lower_limit = table.compute_joint_targets(numpy.full(6, -1.0), min_targets, max_targets)
    targets_at_upper_limit = table.compute_joint_targets(numpy.full(6, 1.0), min_targets, max_targets)
    middle_targets = table.compute_joint_targets(numpy.zeros(6), min_targets, max_targets)

    assert targets_at_lower_limit == pytest.approx(min_targets)
    assert targets_at_upper_limit == pytest.approx(max_targets)
    assert middle_targets == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])


def test_action_beyond_limits_is_clipped() -> None:
    min_targets = numpy.full(6, -2.0)
    max_targets = numpy.full(6, 2.0)

    targets_at_one = table.compute_joint_targets(numpy.full(6, 1.0), min_targets, max_targets)
    targets_beyond_one = table.compute_joint_targets(numpy.full(6, 1.5), min_targets, max_targets)
    targets_at_minus_one = table.compute_joint_targets(numpy.full(6, -1.0), min_targets, max_targets)
    targets_beyond_minus_one = table.compute_joint_targets(numpy.full(6, -3.0), min_targets, max_targets)

    assert targets_beyond_one == pytest.approx(targets_at_one)
    assert targets_beyond_minus_one == pytest.approx(targets_at_minus_one)


@pytest.mark.parametrize("non_finite_value", [numpy.nan, numpy.inf, -numpy.inf])
def test_non_finite_action_is_rejected(non_finite_value: float) -> None:
    action = numpy.zeros(6)
    action[2] = non_finite_value

    with pytest.raises(ValueError, match="유한하지 않은"):
        table.compute_joint_targets(action, numpy.full(6, -1.0), numpy.full(6, 1.0))


def test_action_with_wrong_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="6개"):
        table.compute_joint_targets(numpy.zeros(5), numpy.full(6, -1.0), numpy.full(6, 1.0))


def test_action_and_targets_convert_back_and_forth() -> None:
    min_targets = numpy.array([-1.9, -1.7, -1.7, -1.6, -2.7, -0.2])
    max_targets = numpy.array([1.9, 1.7, 1.7, 1.6, 2.8, 1.7])

    action = table.action_for_the_targets(table.START_POSE_OF_THE_ARM_IN_RADIANS, min_targets, max_targets)
    targets = table.compute_joint_targets(action, min_targets, max_targets)

    assert targets == pytest.approx(table.START_POSE_OF_THE_ARM_IN_RADIANS, abs=1e-6)


@requires_so101_model
def test_model_with_other_physics_step_is_rejected() -> None:
    robot_file_step_model = scene.build_the_table_scene()

    with pytest.raises(ValueError, match="계산 간격"):
        table.So101TableEnvironment(robot_file_step_model)


@requires_so101_model
def test_finer_physics_covers_the_same_time() -> None:
    clocks = []
    angles = []
    for times_finer in (1, 4):
        environment = table.So101TableEnvironment(
            table.build_the_model_of_the_environment(times_finer), times_finer=times_finer
        )
        environment.reset(options={"position_number": 3})
        targets = numpy.array(table.START_POSE_OF_THE_ARM_IN_RADIANS) + 0.2
        action = table.action_for_the_targets(tuple(targets), environment.lowest_targets, environment.highest_targets)
        for _ in range(table.CONTROL_STEPS_PER_SECOND):
            environment.step(action)
        clocks.append(environment.data.time)
        angles.append(environment.data.qpos[environment.addresses_of_the_joint_positions].copy())
    assert clocks == pytest.approx([1.0, 1.0])
    assert angles[1] == pytest.approx(angles[0], abs=0.01)


@requires_so101_model
def test_action_has_six_values_and_observation_has_twenty_two(environment: table.So101TableEnvironment) -> None:
    observation, _ = environment.reset(seed=0)

    assert environment.action_space.shape == (6,)
    assert environment.observation_space.shape == (22,)
    assert observation.shape == (22,)
    assert observation.dtype == numpy.float32


@requires_so101_model
@pytest.mark.parametrize("position_number", [1, 2, 3, 4, 5])
def test_reset_places_block_on_requested_position(
    environment: table.So101TableEnvironment, position_number: int
) -> None:
    position_x, position_y = scene.places_of_the_block()[position_number]

    observation, information = environment.reset(options={"position_number": position_number})

    position_of_the_block = observation[BLOCK_POSITION_START:BLOCK_POSITION_END]
    assert position_of_the_block == pytest.approx((position_x, position_y, scene.SIDE_OF_THE_BLOCK / 2))
    assert information["position_number"] == position_number
    assert information["seconds_of_the_trial"] == 0.0
    assert not information["is_success"]


@requires_so101_model
def test_reset_rejects_unknown_position(environment: table.So101TableEnvironment) -> None:
    with pytest.raises(ValueError, match="블록 위치"):
        environment.reset(options={"position_number": 6})


@requires_so101_model
def test_reset_with_same_seed_chooses_same_position(environment: table.So101TableEnvironment) -> None:
    _, first_information = environment.reset(seed=7)
    _, second_information = environment.reset(seed=7)

    assert first_information["position_number"] == second_information["position_number"]
    assert first_information["position_number"] in scene.places_of_the_block()


@requires_so101_model
def test_arm_stays_in_start_pose_without_contact(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"position_number": 2})
    action = environment.make_start_pose_action()

    for _ in range(TWO_SECOND_CONTROL_STEPS):
        observation, _, _, _, _ = environment.step(action)

    joint_angles = observation[: table.NUMBER_OF_JOINTS]
    max_change = numpy.max(numpy.abs(joint_angles - table.START_POSE_OF_THE_ARM_IN_RADIANS))
    _, _, gripper_height = scene.gripper_position(environment.data)
    block_x, block_y, _ = scene.position_of_the_block(environment.data)
    assert max_change < TENTH_DEGREE_RAD
    assert gripper_height > scene.SIDE_OF_THE_BLOCK / 2
    assert not environment.is_arm_touching_block()
    assert (block_x, block_y) == pytest.approx(scene.places_of_the_block()[2], abs=ONE_MILLIMETER)


@requires_so101_model
def test_block_dropped_into_box_ends_episode_with_reward(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"position_number": 2})
    place_block_above_box(environment)
    action = environment.make_start_pose_action()
    rewards = []
    terminated = False
    truncated = False

    while not terminated and not truncated:
        _, reward, terminated, truncated, information = environment.step(action)
        rewards.append(reward)

    assert terminated
    assert not truncated
    assert information["is_success"]
    assert rewards[-1] == 1.0
    assert sum(rewards) == 1.0
    assert 1.0 <= information["seconds_of_the_trial"] < 2.0


@requires_so101_model
def test_episode_ends_at_forty_seconds_without_reward(
    environment: table.So101TableEnvironment,
) -> None:
    environment.reset(options={"position_number": 4})
    action = environment.make_start_pose_action()

    for _ in range(table.CONTROL_STEPS_OF_ONE_TRIAL - 1):
        _, reward, terminated, truncated, _ = environment.step(action)
        assert not terminated
        assert not truncated
        assert reward == 0.0
    _, reward, terminated, truncated, information = environment.step(action)

    assert truncated
    assert not terminated
    assert reward == 0.0
    assert not information["is_success"]
    assert information["seconds_of_the_trial"] == pytest.approx(40.0)


@requires_so101_model
def test_block_in_box_at_time_limit_is_a_success(
    environment: table.So101TableEnvironment,
) -> None:
    environment.reset(options={"position_number": 1})
    action = environment.make_start_pose_action()
    steps_before_drop = table.CONTROL_STEPS_OF_ONE_TRIAL - CONTROL_STEPS_LEFT_WHEN_BLOCK_IS_DROPPED_LATE

    for _ in range(steps_before_drop):
        environment.step(action)
    place_block_above_box(environment)
    for _ in range(CONTROL_STEPS_LEFT_WHEN_BLOCK_IS_DROPPED_LATE):
        _, reward, terminated, truncated, information = environment.step(action)

    assert truncated
    assert not terminated
    assert information["is_success"]
    assert reward == 1.0


@requires_so101_model
def test_arm_block_contact_is_detected(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"position_number": 2})
    assert not environment.is_arm_touching_block()
    assert environment.judgment_of_the_block().is_released_by_the_arm

    scene.place_block_at(environment.model, environment.data, scene.gripper_position(environment.data))

    assert environment.is_arm_touching_block()
    assert not environment.judgment_of_the_block().is_released_by_the_arm


@requires_so101_model
def test_same_seed_and_actions_give_same_episode(environment: table.So101TableEnvironment) -> None:
    actions = numpy.random.default_rng(3).uniform(-1.0, 1.0, size=(TWO_SECOND_CONTROL_STEPS, 6))
    two_episode_observations = []

    for _ in range(2):
        environment.reset(seed=11)
        for action in actions:
            observation, _, _, _, _ = environment.step(action)
        two_episode_observations.append(observation)

    assert numpy.array_equal(two_episode_observations[0], two_episode_observations[1])
    assert numpy.all(numpy.isfinite(two_episode_observations[0]))


@requires_so101_model
@pytest.mark.filterwarnings("ignore:.*Box observation space.*")
def test_environment_passes_gymnasium_check(environment: table.So101TableEnvironment) -> None:
    check_env(environment, skip_render_check=True)
