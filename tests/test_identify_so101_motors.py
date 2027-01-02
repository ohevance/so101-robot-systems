"""실제 팔의 기록과 모터의 값 찾기의 테스트: 기록의 형태와 단위, 기록 재생하기, 정답을 아는 모터 값을 다시
찾아내는지."""

import dataclasses

import numpy
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("matplotlib")

from identify_so101_motors import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    INITIAL_MOTORS,
    OWN_FRICTION,
    PER_JOINT_LAYOUT,
    SHARED_MOTOR_LAYOUT,
    STIFFNESS_IS_GIVEN,
    choose_delay_index,
    convert_to_log_parameters,
    estimate_motors,
    find_least_squares_parameters,
    find_still_moments,
    make_motors_from_parameters,
)
from joint_record_replay import RecordReplay, compute_root_mean_square  # noqa: E402  위와 같은 이유다.
from joint_records_of_the_follower import (  # noqa: E402  위와 같은 이유다.
    JointRecord,
    load_real_arm_records,
    split_records,
)
from motors_of_the_so101 import ROBOT_FILE_MOTORS, repeat_for_six_motors  # noqa: E402  위와 같은 이유다.
from so101_table_scene import SO101_MODEL_FILE  # noqa: E402  위와 같은 이유다.

JAW_LIMITS = (-0.17, 1.75)
KNOWN_MOTORS = repeat_for_six_motors(
    stiffness=20.0,
    controller_damping=0.4,
    joint_damping=1.0,
    friction=0.15,
    rotor_inertia=0.03,
    delay_physics_steps=3,
)
requires_robot_file = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")


def test_records_contain_49_episodes_in_radians() -> None:
    records = load_real_arm_records(JAW_LIMITS)
    assert len(records) == 49
    assert records[0].episode_index == 6
    assert sum(len(record.commands) for record in records) == 27702
    for record in records:
        assert record.commands.shape == record.measured.shape
        assert numpy.max(numpy.abs(record.measured)) < 2.0
        assert record.measured[:, 5].min() >= JAW_LIMITS[0]


def test_split_halves_share_no_episode() -> None:
    estimation_records, validation_records = split_records(load_real_arm_records(JAW_LIMITS))
    estimation_episodes = {record.episode_index for record in estimation_records}
    validation_episodes = {record.episode_index for record in validation_records}
    assert (len(estimation_episodes), len(validation_episodes)) == (25, 24)
    assert not estimation_episodes & validation_episodes


def test_middle_delay_is_used_when_errors_are_equal() -> None:
    assert choose_delay_index([0.446, 0.447, 0.446, 0.446, 0.447]) == 2
    assert choose_delay_index([0.60, 0.50, 0.45, 0.40, 0.55]) == 3


def test_log_parameters_convert_back_to_motors() -> None:
    for shape, expected_count in (
        (SHARED_MOTOR_LAYOUT, 5),
        (OWN_FRICTION, 9),
        (PER_JOINT_LAYOUT, 25),
        (STIFFNESS_IS_GIVEN, 4),
    ):
        assert shape.count_values() == expected_count
        log_parameters = convert_to_log_parameters(KNOWN_MOTORS, shape)
        assert len(log_parameters) == expected_count
        back = make_motors_from_parameters(log_parameters, shape, KNOWN_MOTORS)
        numpy.testing.assert_allclose(back.stiffness, KNOWN_MOTORS.stiffness)
        numpy.testing.assert_allclose(back.friction, KNOWN_MOTORS.friction)


def test_least_squares_finds_known_minimum() -> None:
    answer = numpy.array([0.7, -1.3])
    times = numpy.linspace(0.0, 1.0, 30)
    expected_positions = numpy.exp(answer[0]) * times + numpy.exp(answer[1]) * times**2

    def compute_residuals(position: numpy.ndarray) -> numpy.ndarray:
        return numpy.exp(position[0]) * times + numpy.exp(position[1]) * times**2 - expected_positions

    found = find_least_squares_parameters(compute_residuals, numpy.zeros(2))
    numpy.testing.assert_allclose(found, answer, atol=1e-2)


def test_still_moments_exclude_resting_pose_and_motion() -> None:
    commands = numpy.zeros((60, 6))
    commands[:20, 1] = numpy.deg2rad(-90.0)
    commands[20:40, 1] = numpy.linspace(numpy.deg2rad(-90.0), 0.0, 20)
    moments = find_still_moments(commands, commands)
    assert [moment.start for moment in moments] == [39, 49]


def make_record_with_known_motors() -> JointRecord:
    """팔을 흔드는 8초의 명령과, 정답을 아는 모터 값으로 실행해서 나온 각도. 이 각도를 '측정한 각도'로 쓴다."""
    duration_s = numpy.arange(240) / 30.0
    commands = numpy.zeros((240, 6))
    commands[:, 0] = 0.4 * numpy.sin(2.0 * numpy.pi * 0.5 * duration_s)
    commands[:, 1] = -0.6 + 0.5 * numpy.sin(2.0 * numpy.pi * 0.3 * duration_s)
    commands[:, 2] = 0.9 + 0.4 * numpy.sin(2.0 * numpy.pi * 0.45 * duration_s)
    commands[:, 3] = 0.3 * numpy.sin(2.0 * numpy.pi * 0.7 * duration_s)
    commands[:, 4] = 0.5 * numpy.sin(2.0 * numpy.pi * 0.6 * duration_s)
    commands_only = JointRecord(0, commands, commands.copy())
    measured = RecordReplay([commands_only], thread_count=1).replay_with_motors(KNOWN_MOTORS)[0]
    return JointRecord(0, commands, measured)


@requires_robot_file
def test_replay_with_same_motors_reproduces_record() -> None:
    record = make_record_with_known_motors()
    replay = RecordReplay([record], thread_count=1)
    same_motors = replay.compute_errors_deg(replay.replay_with_motors(KNOWN_MOTORS))
    assert numpy.max(numpy.abs(same_motors)) < 1e-9
    other = replay.compute_errors_deg(replay.replay_with_motors(ROBOT_FILE_MOTORS))
    assert compute_root_mean_square(other) > 1.0
    assert compute_root_mean_square(replay.compute_hand_errors_cm([record.measured])) == 0.0


@requires_robot_file
def test_short_and_long_records_are_replayed_together() -> None:
    record = make_record_with_known_motors()
    short = JointRecord(1, record.commands[:100], record.measured[:100])
    angles = RecordReplay([record, short], thread_count=1).replay_with_motors(KNOWN_MOTORS)
    assert [len(joint_angles) for joint_angles in angles] == [240, 100]
    numpy.testing.assert_allclose(angles[1], angles[0][:100], atol=1e-12)


@requires_robot_file
def test_known_motors_are_recovered() -> None:
    replay = RecordReplay([make_record_with_known_motors()], thread_count=1)
    initial_motors = dataclasses.replace(INITIAL_MOTORS, delay_physics_steps=3)
    found = estimate_motors(replay, SHARED_MOTOR_LAYOUT, initial_motors)
    assert compute_root_mean_square(replay.compute_errors_deg(replay.replay_with_motors(found))) < 0.02
    assert found.stiffness[0] == pytest.approx(20.0, rel=0.03)
    assert found.friction[0] == pytest.approx(0.15, rel=0.05)
