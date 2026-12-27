"""블록 집어 넣기의 학습용 환경: 계산, 보상의 차례, 중간 상태, 과제 환경과 같은 관측과 판정."""

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from so101_pick_environments import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    CONTROL_STEPS_OF_ONE_EPISODE,
    DEFAULT_REWARDS,
    HEIGHT_TO_CARRY_THE_BLOCK,
    NUMBER_OF_JOINTS,
    NUMBER_OF_OBSERVED_VALUES,
    So101PickEnvironments,
    first_two_columns_of_the_rotations,
)
from so101_pick_policy import (  # noqa: E402  위와 같은 이유다.
    PolicyInTheTableEnvironment,
    ResultOfATrial,
    TrialToRun,
    new_pick_policy,
    passes,
    trials_of_the_evaluation,
)
from so101_table_scene import (  # noqa: E402  위와 같은 이유다.
    CENTER_OF_THE_BOX,
    FILE_OF_THE_SO101_MODEL,
    places_of_the_block,
)
from starting_states_of_the_pick_task import make_the_starting_states  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")

NO_MOVE = numpy.zeros((1, NUMBER_OF_JOINTS))


def one_environment() -> So101PickEnvironments:
    environments = So101PickEnvironments(1, seed=1, number_of_threads=1)
    environments.steps_done[:] = 0
    return environments


def put_the_block_above(environments: So101PickEnvironments, height: float) -> None:
    environments.put_the_blocks(numpy.array([0]), numpy.array([CENTER_OF_THE_BOX]), numpy.array([0.0]))
    environments.states[0, environments.first_column_of_the_block + 2] = height


def test_the_same_seed_and_actions_give_the_same_states_with_any_number_of_threads() -> None:
    actions = numpy.random.default_rng(3).uniform(-1.0, 1.0, (20, 8, NUMBER_OF_JOINTS))
    states = []
    for number_of_threads in (1, 2):
        environments = So101PickEnvironments(8, seed=7, number_of_threads=number_of_threads)
        for action in actions:
            environments.step(action)
        states.append(environments.states.copy())
    assert numpy.array_equal(states[0], states[1])


def test_every_episode_ends_after_its_time() -> None:
    environments = one_environment()
    environments.steps_done[:] = CONTROL_STEPS_OF_ONE_EPISODE - 2
    assert not environments.step(NO_MOVE).episode_ended[0]
    assert environments.step(NO_MOVE).episode_ended[0]
    assert environments.steps_done[0] == 0


def test_a_block_dropped_into_the_box_gets_the_largest_reward() -> None:
    environments = one_environment()
    put_the_block_above(environments, HEIGHT_TO_CARRY_THE_BLOCK)
    for _ in range(30):
        result = environments.step(NO_MOVE)
    assert result.is_in_the_box[0]
    assert result.rewards[0] == pytest.approx(DEFAULT_REWARDS.weight_of_a_success, abs=0.05)


def test_a_block_on_the_desk_is_not_in_the_box() -> None:
    environments = one_environment()
    result = environments.step(NO_MOVE)
    assert not result.is_in_the_box[0]
    assert not result.is_grasped[0]
    assert result.rewards[0] < DEFAULT_REWARDS.weight_of_coming_near


def test_every_stage_is_worth_more_than_all_the_stages_before_it() -> None:
    rewards = DEFAULT_REWARDS
    before_the_release = (
        rewards.weight_of_coming_near
        + rewards.weight_of_closing
        + rewards.weight_of_grasping
        + rewards.weight_of_lifting
        + rewards.weight_of_carrying
    )
    assert before_the_release + rewards.weight_of_opening < rewards.weight_of_a_success


def test_the_columns_of_a_turned_block_are_those_of_mujoco() -> None:
    quaternion = numpy.array([0.8, 0.2, -0.4, 0.4])
    matrix = numpy.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    expected = matrix.reshape(3, 3)[:, :2].T.reshape(-1)
    assert first_two_columns_of_the_rotations(quaternion[None, :])[0] == pytest.approx(expected)


def test_the_starting_states_come_from_attempts_that_worked() -> None:
    starting_states, share_that_worked = make_the_starting_states(8, seed=5)
    assert share_that_worked >= 0.75
    assert len(starting_states.states) == len(starting_states.targets_of_the_joints) > 100
    environments = one_environment()
    environments.starting_states = starting_states
    environments.share_of_the_starts_in_the_middle = 1.0
    environments.start_again(numpy.array([0]))
    result = environments.step(NO_MOVE)
    assert result.rewards[0] > 0.0


def test_the_policy_sees_the_same_values_in_both_environments() -> None:
    """같은 자리의 블록에서 같은 정책을 돌리면, 학습용 환경과 과제 환경의 관측이 같다."""
    policy = new_pick_policy()
    forward, left = places_of_the_block()[4]
    runner = PolicyInTheTableEnvironment(policy)
    runner.start(TrialToRun(4, forward, left, 0.2))
    environments = one_environment()
    environments.put_the_blocks(numpy.array([0]), numpy.array([[forward, left]]), numpy.array([0.2]))
    environments.seen = environments.sensors_without_moving()
    for _ in range(15):
        runner.step()
        environments.step(policy.actions_without_noise(environments.observations()))
    assert runner.observation().shape == (NUMBER_OF_OBSERVED_VALUES,)
    assert environments.observations()[0] == pytest.approx(runner.observation(), abs=0.01)


def test_the_trials_of_the_evaluation_are_always_the_same() -> None:
    trials = trials_of_the_evaluation(3)
    assert trials == trials_of_the_evaluation(3)
    assert [trial.number_of_the_place for trial in trials] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]


def results_with(successes_of_the_places: dict[int, int], trials: int) -> list[ResultOfATrial]:
    results = []
    for place, successes in successes_of_the_places.items():
        for index in range(trials):
            results.append(ResultOfATrial(place, 0.0, 0.0, 0.0, index < successes, 3.0, ""))
    return results


def test_one_bad_place_is_enough_to_fail() -> None:
    assert passes(results_with({1: 10, 2: 10, 3: 9, 4: 7, 5: 7}, 10))
    assert not passes(results_with({1: 10, 2: 10, 3: 10, 4: 10, 5: 6}, 10))
    assert not passes(results_with({1: 8, 2: 8, 3: 8, 4: 8, 5: 8}, 10))
