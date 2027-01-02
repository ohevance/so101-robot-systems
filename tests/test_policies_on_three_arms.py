"""팔 3가지에서의 평가의 테스트: 정책을 어느 팔로 학습했는지 읽기, 에피소드마다의 모터, 표에서 가장 성공률이 높은 정책
고르기."""

import csv
from pathlib import Path

import numpy
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from evaluate_pick_policies_on_three_arms import (  # noqa: E402  위와 같은 이유다.
    RANDOMIZED_ARM,
    RECORDS_ARM,
    ROBOT_FILE_ARM,
    TRAINED_ON_RANDOMIZED_RECORDS,
    TRAINED_ON_RANDOMIZED_ROBOT_FILE,
    TRAINED_ON_RECORDS,
    TRAINED_ON_ROBOT_FILE,
    TaskResult,
    get_training_condition,
    get_verdict,
    make_episode_motors,
    make_row,
)
from motors_of_the_so101 import ROBOT_FILE_MOTORS, repeat_for_six_motors  # noqa: E402  위와 같은 이유다.
from render_pick_policies_on_two_arms_video import (  # noqa: E402  위의 것이 없으면 건너뛰어야 한다.
    choose_best_policy,
    convert_to_percent,
)
from render_replay_video import find_episode_record  # noqa: E402  위와 같은 이유다.
from so101_pick_policy import EpisodeResult  # noqa: E402  위와 같은 이유다.
from so101_table_scene import SO101_MODEL_FILE  # noqa: E402  위와 같은 이유다.

RECORD_MOTORS = repeat_for_six_motors(16.0, 0.5, 0.8, 0.2, 0.025, 4)


def test_training_arm_is_read_from_policy_facts() -> None:
    robot_file = list(ROBOT_FILE_MOTORS.stiffness)
    assert get_training_condition({"seed": 1}) == TRAINED_ON_ROBOT_FILE
    assert get_training_condition({"motor_stiffness": robot_file, "motor_spread": 1.0}) == TRAINED_ON_ROBOT_FILE
    shaken = {"motor_stiffness": robot_file, "motor_spread": 2.0}
    assert get_training_condition(shaken) == TRAINED_ON_RANDOMIZED_ROBOT_FILE
    records = {"motor_stiffness": [16.0] * 6, "motor_spread": 1.0}
    assert get_training_condition(records) == TRAINED_ON_RECORDS
    assert get_training_condition(records | {"motor_spread": 2.0}) == TRAINED_ON_RANDOMIZED_RECORDS


def test_only_randomized_arm_changes_between_episodes() -> None:
    assert set(make_episode_motors(ROBOT_FILE_ARM, RECORD_MOTORS, 5)) == {ROBOT_FILE_MOTORS}
    assert set(make_episode_motors(RECORDS_ARM, RECORD_MOTORS, 5)) == {RECORD_MOTORS}
    randomized = make_episode_motors(RANDOMIZED_ARM, RECORD_MOTORS, 50)
    assert len(set(randomized)) == 50
    assert randomized == make_episode_motors(RANDOMIZED_ARM, RECORD_MOTORS, 50)
    stiffnesses = numpy.array([motors.stiffness for motors in randomized])
    assert stiffnesses.min() >= 16.0 / 1.5
    assert stiffnesses.max() <= 16.0 * 1.5


def make_result(position_number: int, *, is_success: bool) -> EpisodeResult:
    return EpisodeResult(position_number, 0.2, 0.0, 0.0, is_success, 3.0, "in the box")


def test_row_verdict_includes_lowest_position() -> None:
    results = [make_result(1, is_success=True) for _ in range(90)] + [
        make_result(2, is_success=False) for _ in range(10)
    ]
    row = make_row(TaskResult("policy", TRAINED_ON_RECORDS, RECORDS_ARM, results))
    assert row.success_rate == pytest.approx(0.9)
    assert row.min_position_success_rate == 0.0
    assert not row.is_passing


def test_condition_passes_when_most_policies_pass() -> None:
    good = make_row(TaskResult("good", TRAINED_ON_RECORDS, RECORDS_ARM, [make_result(1, is_success=True)]))
    bad = make_row(TaskResult("bad", TRAINED_ON_RECORDS, RECORDS_ARM, [make_result(1, is_success=False)]))
    assert get_verdict([good, good, bad]) == "통과"
    assert get_verdict([good, bad]) == "기준에 못 미침"
    assert get_verdict([good, bad, bad]) == "기준에 못 미침"


def test_best_policy_on_records_arm_is_found_in_table(tmp_path: Path) -> None:
    table = tmp_path / "table.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["policy", "arm", "success_rate"])
        writer.writerow(["one", RECORDS_ARM, 0.70])
        writer.writerow(["two", RECORDS_ARM, 0.95])
        writer.writerow(["one", ROBOT_FILE_ARM, 1.00])
    assert choose_best_policy([tmp_path / "one", tmp_path / "two"], table) == tmp_path / "two"
    assert convert_to_percent(table, "one", ROBOT_FILE_ARM) == pytest.approx(100.0)
    with pytest.raises(ValueError, match="three"):
        convert_to_percent(table, "three", RECORDS_ARM)


@pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")
def test_video_uses_held_out_episode() -> None:
    assert find_episode_record(20).episode_index == 20
    with pytest.raises(ValueError, match="6"):
        find_episode_record(6)
