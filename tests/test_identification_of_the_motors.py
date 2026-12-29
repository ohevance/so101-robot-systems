"""실제 팔의 기록과 모터 찾기: 기록의 모양과 단위, 다시 돌리기, 아는 답을 되찾는가."""

import dataclasses

import numpy
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("matplotlib")

from identify_the_motors_of_the_so101 import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    ALL_MOTORS_ALIKE,
    EVERY_JOINT_ITS_OWN,
    MOTORS_TO_START_FROM,
    OWN_FRICTION,
    STIFFNESS_IS_GIVEN,
    logarithms_of,
    motors_that_fit,
    motors_with,
    place_of_the_delay_to_use,
    place_with_the_least_squares,
    still_moments_of,
)
from joint_records_of_the_follower import (  # noqa: E402  위와 같은 이유다.
    JointRecord,
    halves_of,
    records_of_the_real_arm,
)
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, the_same_motor_six_times  # noqa: E402  위와 같은 이유다.
from replay_of_the_joint_records import ReplayOfTheRecords, root_mean_square  # noqa: E402  위와 같은 이유다.
from so101_table_scene import FILE_OF_THE_SO101_MODEL  # noqa: E402  위와 같은 이유다.

LIMITS_OF_THE_JAW = (-0.17, 1.75)
KNOWN_MOTORS = the_same_motor_six_times(
    stiffness=20.0,
    damping_of_the_controller=0.4,
    damping_of_the_joint=1.0,
    friction=0.15,
    inertia_of_the_rotor=0.03,
    physics_steps_of_the_delay=3,
)
needs_the_robot_file = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")


def test_the_records_are_the_49_episodes_in_radians() -> None:
    records = records_of_the_real_arm(LIMITS_OF_THE_JAW)
    assert len(records) == 49
    assert records[0].number_of_the_episode == 6
    assert sum(len(record.commands) for record in records) == 27702
    for record in records:
        assert record.commands.shape == record.measured.shape
        assert numpy.max(numpy.abs(record.measured)) < 2.0
        assert record.measured[:, 5].min() >= LIMITS_OF_THE_JAW[0]


def test_the_halves_share_no_episode() -> None:
    to_find, to_check = halves_of(records_of_the_real_arm(LIMITS_OF_THE_JAW))
    numbers_to_find = {record.number_of_the_episode for record in to_find}
    numbers_to_check = {record.number_of_the_episode for record in to_check}
    assert (len(numbers_to_find), len(numbers_to_check)) == (25, 24)
    assert not numbers_to_find & numbers_to_check


def test_the_middle_delay_is_used_when_the_errors_do_not_tell_them_apart() -> None:
    assert place_of_the_delay_to_use([0.446, 0.447, 0.446, 0.446, 0.447]) == 2
    assert place_of_the_delay_to_use([0.60, 0.50, 0.45, 0.40, 0.55]) == 3


def test_logarithms_and_motors_go_both_ways() -> None:
    for shape, number in ((ALL_MOTORS_ALIKE, 5), (OWN_FRICTION, 9), (EVERY_JOINT_ITS_OWN, 25), (STIFFNESS_IS_GIVEN, 4)):
        assert shape.number_of_values() == number
        logarithms = logarithms_of(KNOWN_MOTORS, shape)
        assert len(logarithms) == number
        back = motors_with(logarithms, shape, KNOWN_MOTORS)
        numpy.testing.assert_allclose(back.stiffness, KNOWN_MOTORS.stiffness)
        numpy.testing.assert_allclose(back.friction, KNOWN_MOTORS.friction)


def test_the_least_squares_finds_a_known_place() -> None:
    answer = numpy.array([0.7, -1.3])
    times = numpy.linspace(0.0, 1.0, 30)
    wanted = numpy.exp(answer[0]) * times + numpy.exp(answer[1]) * times**2

    def differences_at(place: numpy.ndarray) -> numpy.ndarray:
        return numpy.exp(place[0]) * times + numpy.exp(place[1]) * times**2 - wanted

    found = place_with_the_least_squares(differences_at, numpy.zeros(2))
    numpy.testing.assert_allclose(found, answer, atol=1e-2)


def test_still_moments_leave_out_the_resting_pose_and_the_moves() -> None:
    commands = numpy.zeros((60, 6))
    commands[:20, 1] = numpy.deg2rad(-90.0)
    commands[20:40, 1] = numpy.linspace(numpy.deg2rad(-90.0), 0.0, 20)
    moments = still_moments_of(commands, commands)
    assert [moment.start for moment in moments] == [39, 49]


def record_made_with_the_known_motors() -> JointRecord:
    """팔을 흔드는 8초의 명령과, 아는 모터로 돌려 나온 각도. 이 각도를 '잰 각도'로 삼는다."""
    seconds = numpy.arange(240) / 30.0
    commands = numpy.zeros((240, 6))
    commands[:, 0] = 0.4 * numpy.sin(2.0 * numpy.pi * 0.5 * seconds)
    commands[:, 1] = -0.6 + 0.5 * numpy.sin(2.0 * numpy.pi * 0.3 * seconds)
    commands[:, 2] = 0.9 + 0.4 * numpy.sin(2.0 * numpy.pi * 0.45 * seconds)
    commands[:, 3] = 0.3 * numpy.sin(2.0 * numpy.pi * 0.7 * seconds)
    commands[:, 4] = 0.5 * numpy.sin(2.0 * numpy.pi * 0.6 * seconds)
    only_commands = JointRecord(0, commands, commands.copy())
    measured = ReplayOfTheRecords([only_commands], number_of_threads=1).angles_with(KNOWN_MOTORS)[0]
    return JointRecord(0, commands, measured)


@needs_the_robot_file
def test_a_replay_with_the_same_motors_repeats_the_record() -> None:
    record = record_made_with_the_known_motors()
    replay = ReplayOfTheRecords([record], number_of_threads=1)
    same = replay.errors_in_degrees(replay.angles_with(KNOWN_MOTORS))
    assert numpy.max(numpy.abs(same)) < 1e-9
    other = replay.errors_in_degrees(replay.angles_with(MOTORS_OF_THE_ROBOT_FILE))
    assert root_mean_square(other) > 1.0
    assert root_mean_square(replay.errors_of_the_hand_in_centimeters([record.measured])) == 0.0


@needs_the_robot_file
def test_short_and_long_records_are_replayed_together() -> None:
    record = record_made_with_the_known_motors()
    short = JointRecord(1, record.commands[:100], record.measured[:100])
    angles = ReplayOfTheRecords([record, short], number_of_threads=1).angles_with(KNOWN_MOTORS)
    assert [len(one) for one in angles] == [240, 100]
    numpy.testing.assert_allclose(angles[1], angles[0][:100], atol=1e-12)


@needs_the_robot_file
def test_known_motors_are_found_again() -> None:
    replay = ReplayOfTheRecords([record_made_with_the_known_motors()], number_of_threads=1)
    start = dataclasses.replace(MOTORS_TO_START_FROM, physics_steps_of_the_delay=3)
    found = motors_that_fit(replay, ALL_MOTORS_ALIKE, start)
    assert root_mean_square(replay.errors_in_degrees(replay.angles_with(found))) < 0.02
    assert found.stiffness[0] == pytest.approx(20.0, rel=0.03)
    assert found.friction[0] == pytest.approx(0.15, rel=0.05)
