"""블록 집어 넣기의 학습용 환경의 테스트: 계산, 보상의 순서, 중간 상태, 과제 환경과 같은 관측과 판정."""

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from so101_pick_environments import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    CARRY_HEIGHT_M,
    CONTROL_STEPS_PER_EPISODE,
    DEFAULT_REWARDS,
    NUMBER_OF_JOINTS,
    OBSERVATION_SIZE,
    So101PickEnvironments,
    get_rotation_first_two_columns,
)
from so101_pick_policy import (  # noqa: E402  위와 같은 이유다.
    EpisodeResult,
    PolicyInTheTableEnvironment,
    TrialToRun,
    make_pick_policy,
    meets_criteria,
    trials_of_the_evaluation,
)
from so101_table_scene import (  # noqa: E402  위와 같은 이유다.
    CENTER_OF_THE_BOX,
    SO101_MODEL_FILE,
    places_of_the_block,
)
from starting_states_of_the_pick_task import make_starting_states  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")

NO_MOVE = numpy.zeros((1, NUMBER_OF_JOINTS))


def make_environment() -> So101PickEnvironments:
    environments = So101PickEnvironments(1, seed=1, thread_count=1)
    environments.completed_steps[:] = 0
    return environments


def place_block_above(environments: So101PickEnvironments, height: float) -> None:
    environments.place_blocks(numpy.array([0]), numpy.array([CENTER_OF_THE_BOX]), numpy.array([0.0]))
    environments.states[0, environments.block_first_column + 2] = height


def test_same_seed_gives_same_states_with_any_thread_count() -> None:
    actions = numpy.random.default_rng(3).uniform(-1.0, 1.0, (20, 8, NUMBER_OF_JOINTS))
    states = []
    for thread_count in (1, 2):
        environments = So101PickEnvironments(8, seed=7, thread_count=thread_count)
        for action in actions:
            environments.step(action)
        states.append(environments.states.copy())
    assert numpy.array_equal(states[0], states[1])


def test_every_episode_ends_at_time_limit() -> None:
    environments = make_environment()
    environments.completed_steps[:] = CONTROL_STEPS_PER_EPISODE - 2
    assert not environments.step(NO_MOVE).is_episode_ended[0]
    assert environments.step(NO_MOVE).is_episode_ended[0]
    assert environments.completed_steps[0] == 0


def test_block_dropped_into_box_gets_max_reward() -> None:
    environments = make_environment()
    place_block_above(environments, CARRY_HEIGHT_M)
    for _ in range(30):
        result = environments.step(NO_MOVE)
    assert result.is_in_box[0]
    assert result.rewards[0] == pytest.approx(DEFAULT_REWARDS.success_weight, abs=0.05)


def test_block_on_desk_is_not_in_box() -> None:
    environments = make_environment()
    result = environments.step(NO_MOVE)
    assert not result.is_in_box[0]
    assert not result.is_grasped[0]
    assert result.rewards[0] < DEFAULT_REWARDS.approaching_weight


def test_every_stage_is_worth_more_than_previous_stages() -> None:
    rewards = DEFAULT_REWARDS
    before_release = (
        rewards.approaching_weight
        + rewards.closing_weight
        + rewards.grasping_weight
        + rewards.lifting_weight
        + rewards.carrying_weight
    )
    assert before_release + rewards.opening_weight < rewards.success_weight


def test_rotation_columns_match_mujoco() -> None:
    quaternion = numpy.array([0.8, 0.2, -0.4, 0.4])
    matrix = numpy.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    expected = matrix.reshape(3, 3)[:, :2].T.reshape(-1)
    assert get_rotation_first_two_columns(quaternion[None, :])[0] == pytest.approx(expected)


def test_starting_states_come_from_successful_attempts() -> None:
    starting_states, usable_fraction = make_starting_states(8, seed=5)
    assert usable_fraction >= 0.75
    assert len(starting_states.states) == len(starting_states.joint_targets) > 100
    environments = make_environment()
    environments.starting_states = starting_states
    environments.mid_task_start_fraction = 1.0
    environments.start_again(numpy.array([0]))
    result = environments.step(NO_MOVE)
    assert result.rewards[0] > 0.0


def test_policy_observes_same_values_in_both_environments() -> None:
    """같은 위치의 블록에서 같은 정책을 실행하면, 학습용 환경과 과제 환경의 관측이 같다."""
    policy = make_pick_policy()
    forward, left = places_of_the_block()[4]
    runner = PolicyInTheTableEnvironment(policy)
    runner.start(TrialToRun(4, forward, left, 0.2))
    environments = make_environment()
    environments.place_blocks(numpy.array([0]), numpy.array([[forward, left]]), numpy.array([0.2]))
    environments.seen = environments.read_sensors_without_moving()
    for _ in range(15):
        runner.step()
        environments.step(policy.predict_actions_without_noise(environments.make_observations()))
    assert runner.observation().shape == (OBSERVATION_SIZE,)
    assert environments.make_observations()[0] == pytest.approx(runner.observation(), abs=0.01)


def test_evaluation_episodes_are_always_the_same() -> None:
    episodes = trials_of_the_evaluation(3)
    assert episodes == trials_of_the_evaluation(3)
    assert [episode.number_of_the_place for episode in episodes] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]


def make_results(successes_by_position: dict[int, int], episodes: int) -> list[EpisodeResult]:
    results = []
    for position, successes in successes_by_position.items():
        for index in range(episodes):
            results.append(EpisodeResult(position, 0.0, 0.0, 0.0, index < successes, 3.0, ""))
    return results


def test_one_failed_position_fails_the_policy() -> None:
    assert meets_criteria(make_results({1: 10, 2: 10, 3: 9, 4: 7, 5: 7}, 10))
    assert not meets_criteria(make_results({1: 10, 2: 10, 3: 10, 4: 10, 5: 6}, 10))
    assert not meets_criteria(make_results({1: 8, 2: 8, 3: 8, 4: 8, 5: 8}, 10))
