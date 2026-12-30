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
ONE_TENTH_OF_A_DEGREE_IN_RADIANS = 0.1 * numpy.pi / 180.0
HEIGHT_ABOVE_THE_RIM_TO_DROP_THE_BLOCK_FROM = 0.05
CONTROL_STEPS_OF_TWO_SECONDS = 2 * table.CONTROL_STEPS_PER_SECOND
CONTROL_STEPS_LEFT_WHEN_THE_BLOCK_IS_DROPPED_LATE = 15
FIRST_VALUE_OF_THE_BLOCK_POSITION = 15
VALUE_AFTER_THE_BLOCK_POSITION = 18

needs_the_so101_model = pytest.mark.skipif(
    not scene.FILE_OF_THE_SO101_MODEL.is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)


@pytest.fixture(scope="module")
def model_of_the_environment() -> mujoco.MjModel:
    return table.build_the_model_of_the_environment()


@pytest.fixture
def environment(model_of_the_environment: mujoco.MjModel) -> Iterator[table.So101TableEnvironment]:
    environment = table.So101TableEnvironment(model_of_the_environment)
    yield environment
    environment.close()


def put_the_block_above_the_middle_of_the_box(environment: table.So101TableEnvironment) -> None:
    x_of_the_box, y_of_the_box = scene.CENTER_OF_THE_BOX
    height = (
        scene.THICKNESS_OF_THE_BOX_FLOOR + scene.INNER_HEIGHT_OF_THE_BOX + HEIGHT_ABOVE_THE_RIM_TO_DROP_THE_BLOCK_FROM
    )
    scene.put_the_block_at(environment.model, environment.data, (x_of_the_box, y_of_the_box, height))


def test_one_control_step_is_one_thirtieth_of_a_second() -> None:
    seconds_of_one_control_step = table.SECONDS_OF_ONE_PHYSICS_STEP * table.PHYSICS_STEPS_PER_CONTROL_STEP

    assert seconds_of_one_control_step == pytest.approx(1.0 / 30.0)
    assert table.CONTROL_STEPS_OF_ONE_TRIAL == 1200
    assert table.CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX == 30


def test_an_action_at_the_ends_gives_the_ends_of_the_joint_ranges() -> None:
    lowest_targets = numpy.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    highest_targets = numpy.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0])

    targets_at_the_lowest_end = table.targets_of_the_joints_for(numpy.full(6, -1.0), lowest_targets, highest_targets)
    targets_at_the_highest_end = table.targets_of_the_joints_for(numpy.full(6, 1.0), lowest_targets, highest_targets)
    targets_in_the_middle = table.targets_of_the_joints_for(numpy.zeros(6), lowest_targets, highest_targets)

    assert targets_at_the_lowest_end == pytest.approx(lowest_targets)
    assert targets_at_the_highest_end == pytest.approx(highest_targets)
    assert targets_in_the_middle == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])


def test_an_action_beyond_the_ends_is_treated_as_the_end() -> None:
    lowest_targets = numpy.full(6, -2.0)
    highest_targets = numpy.full(6, 2.0)

    targets_at_one = table.targets_of_the_joints_for(numpy.full(6, 1.0), lowest_targets, highest_targets)
    targets_beyond_one = table.targets_of_the_joints_for(numpy.full(6, 1.5), lowest_targets, highest_targets)
    targets_at_minus_one = table.targets_of_the_joints_for(numpy.full(6, -1.0), lowest_targets, highest_targets)
    targets_beyond_minus_one = table.targets_of_the_joints_for(numpy.full(6, -3.0), lowest_targets, highest_targets)

    assert targets_beyond_one == pytest.approx(targets_at_one)
    assert targets_beyond_minus_one == pytest.approx(targets_at_minus_one)


@pytest.mark.parametrize("value_that_is_not_finite", [numpy.nan, numpy.inf, -numpy.inf])
def test_an_action_that_is_not_finite_is_refused(value_that_is_not_finite: float) -> None:
    action = numpy.zeros(6)
    action[2] = value_that_is_not_finite

    with pytest.raises(ValueError, match="유한하지 않은"):
        table.targets_of_the_joints_for(action, numpy.full(6, -1.0), numpy.full(6, 1.0))


def test_an_action_with_the_wrong_number_of_values_is_refused() -> None:
    with pytest.raises(ValueError, match="6개"):
        table.targets_of_the_joints_for(numpy.zeros(5), numpy.full(6, -1.0), numpy.full(6, 1.0))


def test_the_action_for_the_targets_is_the_reverse_of_the_targets_for_the_action() -> None:
    lowest_targets = numpy.array([-1.9, -1.7, -1.7, -1.6, -2.7, -0.2])
    highest_targets = numpy.array([1.9, 1.7, 1.7, 1.6, 2.8, 1.7])

    action = table.action_for_the_targets(table.START_POSE_OF_THE_ARM_IN_RADIANS, lowest_targets, highest_targets)
    targets = table.targets_of_the_joints_for(action, lowest_targets, highest_targets)

    assert targets == pytest.approx(table.START_POSE_OF_THE_ARM_IN_RADIANS, abs=1e-6)


@needs_the_so101_model
def test_a_model_with_another_physics_step_is_refused() -> None:
    model_with_the_step_of_the_robot_file = scene.build_the_table_scene()

    with pytest.raises(ValueError, match="계산 간격"):
        table.So101TableEnvironment(model_with_the_step_of_the_robot_file)


@needs_the_so101_model
def test_finer_physics_moves_the_arm_through_the_same_time() -> None:
    clocks = []
    angles = []
    for times_finer in (1, 4):
        environment = table.So101TableEnvironment(
            table.build_the_model_of_the_environment(times_finer), times_finer=times_finer
        )
        environment.reset(options={"place_of_the_block": 3})
        targets = numpy.array(table.START_POSE_OF_THE_ARM_IN_RADIANS) + 0.2
        action = table.action_for_the_targets(tuple(targets), environment.lowest_targets, environment.highest_targets)
        for _ in range(table.CONTROL_STEPS_PER_SECOND):
            environment.step(action)
        clocks.append(environment.data.time)
        angles.append(environment.data.qpos[environment.addresses_of_the_joint_positions].copy())
    assert clocks == pytest.approx([1.0, 1.0])
    assert angles[1] == pytest.approx(angles[0], abs=0.01)


@needs_the_so101_model
def test_there_are_six_actions_and_twenty_two_observed_values(environment: table.So101TableEnvironment) -> None:
    observation, _ = environment.reset(seed=0)

    assert environment.action_space.shape == (6,)
    assert environment.observation_space.shape == (22,)
    assert observation.shape == (22,)
    assert observation.dtype == numpy.float32


@needs_the_so101_model
@pytest.mark.parametrize("number_of_the_place", [1, 2, 3, 4, 5])
def test_reset_puts_the_block_on_the_place_asked_for(
    environment: table.So101TableEnvironment, number_of_the_place: int
) -> None:
    x_of_the_place, y_of_the_place = scene.places_of_the_block()[number_of_the_place]

    observation, information = environment.reset(options={"place_of_the_block": number_of_the_place})

    position_of_the_block = observation[FIRST_VALUE_OF_THE_BLOCK_POSITION:VALUE_AFTER_THE_BLOCK_POSITION]
    assert position_of_the_block == pytest.approx((x_of_the_place, y_of_the_place, scene.SIDE_OF_THE_BLOCK / 2))
    assert information["number_of_the_place"] == number_of_the_place
    assert information["seconds_of_the_trial"] == 0.0
    assert not information["is_success"]


@needs_the_so101_model
def test_reset_refuses_a_place_that_does_not_exist(environment: table.So101TableEnvironment) -> None:
    with pytest.raises(ValueError, match="블록 자리"):
        environment.reset(options={"place_of_the_block": 6})


@needs_the_so101_model
def test_reset_with_the_same_seed_chooses_the_same_place(environment: table.So101TableEnvironment) -> None:
    _, first_information = environment.reset(seed=7)
    _, second_information = environment.reset(seed=7)

    assert first_information["number_of_the_place"] == second_information["number_of_the_place"]
    assert first_information["number_of_the_place"] in scene.places_of_the_block()


@needs_the_so101_model
def test_the_arm_stays_in_the_start_pose_and_touches_nothing(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"place_of_the_block": 2})
    action = environment.action_that_keeps_the_start_pose()

    for _ in range(CONTROL_STEPS_OF_TWO_SECONDS):
        observation, _, _, _, _ = environment.step(action)

    angles_of_the_joints = observation[: table.NUMBER_OF_JOINTS]
    largest_change = numpy.max(numpy.abs(angles_of_the_joints - table.START_POSE_OF_THE_ARM_IN_RADIANS))
    _, _, height_of_the_gripper = scene.position_of_the_gripper(environment.data)
    x_of_the_block, y_of_the_block, _ = scene.position_of_the_block(environment.data)
    assert largest_change < ONE_TENTH_OF_A_DEGREE_IN_RADIANS
    assert height_of_the_gripper > scene.SIDE_OF_THE_BLOCK / 2
    assert not environment.arm_touches_the_block()
    assert (x_of_the_block, y_of_the_block) == pytest.approx(scene.places_of_the_block()[2], abs=ONE_MILLIMETER)


@needs_the_so101_model
def test_a_block_dropped_into_the_box_ends_the_trial_with_a_reward(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"place_of_the_block": 2})
    put_the_block_above_the_middle_of_the_box(environment)
    action = environment.action_that_keeps_the_start_pose()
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


@needs_the_so101_model
def test_the_trial_ends_at_forty_seconds_without_a_reward_when_the_block_stays_on_the_desk(
    environment: table.So101TableEnvironment,
) -> None:
    environment.reset(options={"place_of_the_block": 4})
    action = environment.action_that_keeps_the_start_pose()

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


@needs_the_so101_model
def test_a_block_that_is_in_the_box_when_the_time_ends_counts_as_a_success(
    environment: table.So101TableEnvironment,
) -> None:
    environment.reset(options={"place_of_the_block": 1})
    action = environment.action_that_keeps_the_start_pose()
    steps_before_the_drop = table.CONTROL_STEPS_OF_ONE_TRIAL - CONTROL_STEPS_LEFT_WHEN_THE_BLOCK_IS_DROPPED_LATE

    for _ in range(steps_before_the_drop):
        environment.step(action)
    put_the_block_above_the_middle_of_the_box(environment)
    for _ in range(CONTROL_STEPS_LEFT_WHEN_THE_BLOCK_IS_DROPPED_LATE):
        _, reward, terminated, truncated, information = environment.step(action)

    assert truncated
    assert not terminated
    assert information["is_success"]
    assert reward == 1.0


@needs_the_so101_model
def test_the_arm_touching_the_block_is_noticed(environment: table.So101TableEnvironment) -> None:
    environment.reset(options={"place_of_the_block": 2})
    assert not environment.arm_touches_the_block()
    assert environment.judgment_of_the_block().is_released_by_the_arm

    scene.put_the_block_at(environment.model, environment.data, scene.position_of_the_gripper(environment.data))

    assert environment.arm_touches_the_block()
    assert not environment.judgment_of_the_block().is_released_by_the_arm


@needs_the_so101_model
def test_the_same_seed_and_the_same_actions_give_the_same_trial(environment: table.So101TableEnvironment) -> None:
    actions = numpy.random.default_rng(3).uniform(-1.0, 1.0, size=(CONTROL_STEPS_OF_TWO_SECONDS, 6))
    observations_of_two_trials = []

    for _ in range(2):
        environment.reset(seed=11)
        for action in actions:
            observation, _, _, _, _ = environment.step(action)
        observations_of_two_trials.append(observation)

    assert numpy.array_equal(observations_of_two_trials[0], observations_of_two_trials[1])
    assert numpy.all(numpy.isfinite(observations_of_two_trials[0]))


@needs_the_so101_model
@pytest.mark.filterwarnings("ignore:.*Box observation space.*")
def test_the_environment_passes_the_check_of_gymnasium(environment: table.So101TableEnvironment) -> None:
    check_env(environment, skip_render_check=True)
