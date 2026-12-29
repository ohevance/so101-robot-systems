"""세 팔에서의 시험: 정책이 어느 팔로 배웠는지 읽기, 시도마다의 모터, 표에서 가장 잘한 정책 고르기."""

import csv
from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from make_the_video_of_the_pick_policies_on_two_arms import (  # noqa: E402  위의 것이 없으면 건너뛰어야 한다.
    best_on_the_records,
    percent_of,
)
from make_the_video_of_the_replays import record_of_the_episode  # noqa: E402  위와 같은 이유다.
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, the_same_motor_six_times  # noqa: E402  위와 같은 이유다.
from so101_pick_policy import ResultOfATrial  # noqa: E402  위와 같은 이유다.
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.
from try_the_pick_policies_on_three_arms import (  # noqa: E402  위와 같은 이유다.
    ARM_OF_EACH_TRIAL,
    ARM_OF_THE_RECORDS,
    ARM_OF_THE_ROBOT_FILE,
    TRAINED_ON_THE_RECORDS,
    TRAINED_ON_THE_RECORDS_SHAKEN,
    TRAINED_ON_THE_ROBOT_FILE,
    TRAINED_ON_THE_ROBOT_FILE_SHAKEN,
    ResultOfTheWork,
    condition_of,
    motors_of_the_trials,
    row_of,
    word_of_the_judgment,
)

MOTORS_OF_THE_RECORDS = the_same_motor_six_times(16.0, 0.5, 0.8, 0.2, 0.025, 4)


def test_the_arm_a_policy_was_trained_on_is_read_from_its_facts() -> None:
    robot_file = list(MOTORS_OF_THE_ROBOT_FILE.stiffness)
    assert condition_of({"seed": 1}) == TRAINED_ON_THE_ROBOT_FILE
    assert (
        condition_of({"stiffness_of_the_motors": robot_file, "spread_of_the_motors": 1.0}) == TRAINED_ON_THE_ROBOT_FILE
    )
    shaken = {"stiffness_of_the_motors": robot_file, "spread_of_the_motors": 2.0}
    assert condition_of(shaken) == TRAINED_ON_THE_ROBOT_FILE_SHAKEN
    records = {"stiffness_of_the_motors": [16.0] * 6, "spread_of_the_motors": 1.0}
    assert condition_of(records) == TRAINED_ON_THE_RECORDS
    assert condition_of(records | {"spread_of_the_motors": 2.0}) == TRAINED_ON_THE_RECORDS_SHAKEN


def test_only_the_varied_arm_changes_from_trial_to_trial() -> None:
    assert set(motors_of_the_trials(ARM_OF_THE_ROBOT_FILE, MOTORS_OF_THE_RECORDS, 5)) == {MOTORS_OF_THE_ROBOT_FILE}
    assert set(motors_of_the_trials(ARM_OF_THE_RECORDS, MOTORS_OF_THE_RECORDS, 5)) == {MOTORS_OF_THE_RECORDS}
    varied = motors_of_the_trials(ARM_OF_EACH_TRIAL, MOTORS_OF_THE_RECORDS, 50)
    assert len(set(varied)) == 50
    assert varied == motors_of_the_trials(ARM_OF_EACH_TRIAL, MOTORS_OF_THE_RECORDS, 50)
    stiffnesses = numpy.array([motors.stiffness for motors in varied])
    assert stiffnesses.min() >= 16.0 / 1.5
    assert stiffnesses.max() <= 16.0 * 1.5


def result(number_of_the_place: int, *, is_success: bool) -> ResultOfATrial:
    return ResultOfATrial(number_of_the_place, 0.2, 0.0, 0.0, is_success, 3.0, "in the box")


def test_a_row_judges_the_lowest_place_too() -> None:
    results = [result(1, is_success=True) for _ in range(90)] + [result(2, is_success=False) for _ in range(10)]
    row = row_of(ResultOfTheWork("policy", TRAINED_ON_THE_RECORDS, ARM_OF_THE_RECORDS, results))
    assert row.share_of_successes == pytest.approx(0.9)
    assert row.lowest_share_of_a_place == 0.0
    assert not row.passes


def test_a_way_works_when_more_than_half_of_its_policies_pass() -> None:
    good = row_of(ResultOfTheWork("good", TRAINED_ON_THE_RECORDS, ARM_OF_THE_RECORDS, [result(1, is_success=True)]))
    bad = row_of(ResultOfTheWork("bad", TRAINED_ON_THE_RECORDS, ARM_OF_THE_RECORDS, [result(1, is_success=False)]))
    assert word_of_the_judgment([good, good, bad]) == "됨"
    assert word_of_the_judgment([good, bad]) == "안 됨"
    assert word_of_the_judgment([good, bad, bad]) == "안 됨"


def test_the_best_policy_on_the_records_is_found_in_the_table(tmp_path: Path) -> None:
    table = tmp_path / "table.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["policy", "arm", "share_of_successes"])
        writer.writerow(["one", ARM_OF_THE_RECORDS, 0.70])
        writer.writerow(["two", ARM_OF_THE_RECORDS, 0.95])
        writer.writerow(["one", ARM_OF_THE_ROBOT_FILE, 1.00])
    assert best_on_the_records([tmp_path / "one", tmp_path / "two"], table) == tmp_path / "two"
    assert percent_of(table, "one", ARM_OF_THE_ROBOT_FILE) == pytest.approx(100.0)
    with pytest.raises(ValueError, match="three"):
        percent_of(table, "three", ARM_OF_THE_RECORDS)


@pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")
def test_the_video_uses_an_episode_that_was_held_out() -> None:
    assert record_of_the_episode(20).number_of_the_episode == 20
    with pytest.raises(ValueError, match="6"):
        record_of_the_episode(6)
