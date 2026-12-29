"""저장된 팔 뻗기 정책의 회귀 시험의 테스트.

'저장된 정책이 저장된 평가만큼 여전히 된다'는 테스트가 회귀 시험 그 자체다. 그 아래는 회귀 시험이 제 일을 하는지
본다: 행동의 뜻이나 관측을 일부러 틀리게 하면 달라졌다고 해야 한다.
"""

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from regression_checks_of_the_reach_policy import (  # noqa: E402
    FOLDER_OF_THE_STORED_POLICY,
    NAME_OF_THE_STORED_TABLE,
    NumbersOfAnEvaluation,
    TolerancesOfTheReachPolicy,
    checks_of_the_stored_policy,
    number_of_episodes_in_the_stored_table,
    numbers_of_the_results,
    numbers_of_the_stored_table,
)
from so101_reach_environment import NUMBER_OF_TARGETS_IN_ONE_EPISODE, So101ReachEnvironment  # noqa: E402
from so101_reach_policy import NAME_OF_THE_POLICY_FILE, ResultOfOneTarget  # noqa: E402

EPISODES_OF_THE_STORED_TABLE = 100
SUCCESSES_OF_THE_STORED_TABLE = 299
MEAN_OF_THE_STORED_TABLE_IN_CENTIMETERS = 0.4389
EPISODES_FOR_A_CHANGE = 20
INDEX_OF_THE_FIRST_JOINT = 0
INDEX_OF_THE_SUCCESSES = 0
INDEX_OF_THE_MEAN = 1
ONE_CENTIMETER = 0.01
FIRST_OF_THE_VECTOR_TO_THE_TARGET = -3


def result_of_a_target(distance_in_meters: float, *, is_success: bool) -> ResultOfOneTarget:
    return ResultOfOneTarget(
        number_of_the_episode=0,
        number_of_the_target=0,
        position_of_the_target=(0.2, 0.0, 0.1),
        distance_at_the_end_in_meters=distance_in_meters,
        is_success=is_success,
        stayed_inside_for_the_last_second=is_success,
        largest_distance_in_the_last_second_in_meters=distance_in_meters,
        largest_speed_of_a_joint_in_the_last_second=0.0,
        mean_size_of_the_action_in_the_last_second=0.0,
    )


def test_the_stored_table_holds_a_hundred_episodes_and_gives_its_numbers() -> None:
    assert number_of_episodes_in_the_stored_table() == EPISODES_OF_THE_STORED_TABLE
    number_of_targets = EPISODES_OF_THE_STORED_TABLE * NUMBER_OF_TARGETS_IN_ONE_EPISODE
    numbers = numbers_of_the_stored_table(FOLDER_OF_THE_STORED_POLICY / NAME_OF_THE_STORED_TABLE, number_of_targets)
    assert numbers.number_of_successes == SUCCESSES_OF_THE_STORED_TABLE
    assert numbers.mean_distance_in_centimeters == pytest.approx(MEAN_OF_THE_STORED_TABLE_IN_CENTIMETERS, abs=1e-4)


def test_asking_for_more_targets_than_the_table_holds_is_an_error() -> None:
    number_of_targets = EPISODES_OF_THE_STORED_TABLE * NUMBER_OF_TARGETS_IN_ONE_EPISODE + 1
    with pytest.raises(ValueError, match="줄은"):
        numbers_of_the_stored_table(FOLDER_OF_THE_STORED_POLICY / NAME_OF_THE_STORED_TABLE, number_of_targets)


def test_the_numbers_of_results_are_the_count_of_successes_and_the_mean_in_centimeters() -> None:
    results = [result_of_a_target(0.004, is_success=True), result_of_a_target(0.020, is_success=False)]
    assert numbers_of_the_results(results) == NumbersOfAnEvaluation(
        number_of_targets=2, number_of_successes=1, mean_distance_in_centimeters=pytest.approx(1.2)
    )


def test_the_stored_policy_is_still_as_good_as_its_stored_evaluation() -> None:
    results = checks_of_the_stored_policy(
        FOLDER_OF_THE_STORED_POLICY, EPISODES_OF_THE_STORED_TABLE, TolerancesOfTheReachPolicy()
    )
    assert [result.has_passed for result in results] == [True, True], [result.now for result in results]


def test_a_first_joint_that_turns_the_other_way_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    move_as_before = So101ReachEnvironment.move_the_targets_of_the_joints

    def move_with_the_first_joint_reversed(environment: So101ReachEnvironment, action: numpy.ndarray) -> None:
        changed_action = numpy.array(action, dtype=numpy.float64)
        changed_action[INDEX_OF_THE_FIRST_JOINT] = -changed_action[INDEX_OF_THE_FIRST_JOINT]
        move_as_before(environment, changed_action)

    monkeypatch.setattr(So101ReachEnvironment, "move_the_targets_of_the_joints", move_with_the_first_joint_reversed)
    results = checks_of_the_stored_policy(
        FOLDER_OF_THE_STORED_POLICY, EPISODES_FOR_A_CHANGE, TolerancesOfTheReachPolicy()
    )
    assert [result.has_passed for result in results] == [False, False]


def test_a_target_seen_one_centimeter_off_is_noticed_by_the_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    observation_as_before = So101ReachEnvironment.observation

    def observation_with_the_target_seen_off(environment: So101ReachEnvironment) -> numpy.ndarray:
        values = observation_as_before(environment).copy()
        values[FIRST_OF_THE_VECTOR_TO_THE_TARGET] += ONE_CENTIMETER
        return values

    monkeypatch.setattr(So101ReachEnvironment, "observation", observation_with_the_target_seen_off)
    results = checks_of_the_stored_policy(
        FOLDER_OF_THE_STORED_POLICY, EPISODES_FOR_A_CHANGE, TolerancesOfTheReachPolicy()
    )
    assert results[INDEX_OF_THE_MEAN].has_passed is False
    assert results[INDEX_OF_THE_SUCCESSES].has_passed is True


def test_the_stored_policy_and_its_table_are_in_the_repository() -> None:
    assert (FOLDER_OF_THE_STORED_POLICY / NAME_OF_THE_POLICY_FILE).is_file()
    assert (FOLDER_OF_THE_STORED_POLICY / NAME_OF_THE_STORED_TABLE).is_file()
