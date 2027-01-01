"""실제 시간에 맞춰 도는 세계의 테스트. 드라이버 대신 시험이 모터에 바이트를 보낸다."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count

import numpy
import pytest
from arm_in_real_time import MOST_STEPS_TO_CATCH_UP, ArmInRealTime, MomentOfTheScene, PlaceForTheBlock, steps_due
from so101_table_environment import SECONDS_OF_ONE_PHYSICS_STEP, START_POSE_OF_THE_ARM_IN_RADIANS
from so101_table_scene import position_of_the_block
from stand_in_motors import StandInMotors
from the_motor_bus_was_built import REASON_TO_SKIP, may_skip_the_motor_bus
from write_the_calibration_of_the_follower import calibration_of_the_follower

needs_the_motor_bus = pytest.mark.skipif(may_skip_the_motor_bus(), reason=REASON_TO_SKIP)
numbers_for_names = count()

ID_OF_EVERY_MOTOR = 0xFE
WRITE_TO_SEVERAL = 0x83
ADDRESS_OF_THE_FORCE = 40
ADDRESS_OF_THE_GOAL = 42
LONGEST_WAIT_IN_SECONDS = 10.0


def test_nothing_is_due_before_the_first_step() -> None:
    assert steps_due(SECONDS_OF_ONE_PHYSICS_STEP * 0.99, 0).to_compute == 0
    assert steps_due(SECONDS_OF_ONE_PHYSICS_STEP * 1.01, 0).to_compute == 1


def test_steps_that_were_done_are_not_due_again() -> None:
    due = steps_due(1.0001, 297)
    assert (due.to_compute, due.to_give_up) == (3, 0)
    assert steps_due(1.0001, 400).to_compute == 0


def test_a_world_that_is_far_behind_gives_up_the_rest() -> None:
    seconds_of_the_limit = (MOST_STEPS_TO_CATCH_UP + 0.5) * SECONDS_OF_ONE_PHYSICS_STEP
    on_the_edge = steps_due(seconds_of_the_limit, 0)
    one_more = steps_due(seconds_of_the_limit + SECONDS_OF_ONE_PHYSICS_STEP, 0)
    assert (on_the_edge.to_compute, on_the_edge.to_give_up) == (MOST_STEPS_TO_CATCH_UP, 0)
    assert (one_more.to_compute, one_more.to_give_up) == (MOST_STEPS_TO_CATCH_UP, 1)


@dataclass(frozen=True)
class RunningWorld:
    world: ArmInRealTime
    port: str

    def write_to_every_motor(self, address: int, values: list[tuple[int, ...]]) -> None:
        number_of_values = len(values[0])
        contents = [ADDRESS_OF_THE_FORCE, number_of_values]
        contents[0] = address
        for id_of_the_motor, bytes_of_the_value in enumerate(values, start=1):
            contents.extend([id_of_the_motor, *bytes_of_the_value])
        body = [ID_OF_EVERY_MOTOR, len(contents) + 2, WRITE_TO_SEVERAL, *contents]
        packet = bytes([0xFF, 0xFF, *body, ~sum(body) & 0xFF])
        descriptor = os.open(self.port, os.O_RDWR | os.O_NOCTTY)
        os.write(descriptor, packet)
        # 답이 없는 요청이다. 가짜 모터가 읽기 전에 닫으면 바이트를 잃는다.
        time.sleep(0.1)
        os.close(descriptor)

    def moment(self) -> MomentOfTheScene:
        moment = MomentOfTheScene(self.world.model)
        self.world.copy_into(moment)
        return moment

    def angles(self) -> numpy.ndarray:
        environment = self.moment().environment
        return environment.data.qpos[environment.addresses_of_the_joint_positions].copy()

    def reaches(self, wanted: numpy.ndarray, tolerance: float) -> bool:
        deadline = time.monotonic() + LONGEST_WAIT_IN_SECONDS
        while time.monotonic() < deadline:
            if numpy.max(numpy.abs(self.angles() - wanted)) <= tolerance:
                return True
            time.sleep(0.05)
        return False


@pytest.fixture
def running() -> Iterator[RunningWorld]:
    calibration = calibration_of_the_follower()
    port = f"/tmp/so101_world_{os.getpid()}_{next(numbers_for_names)}"
    with StandInMotors(port, calibration.ids) as motors:
        world = ArmInRealTime(calibration, motors)
        world.start()
        yield RunningWorld(world, port)
        world.stop()


def goals_at(angles: numpy.ndarray) -> list[tuple[int, int]]:
    ticks = calibration_of_the_follower().nearest_ticks_of(angles)
    return [(int(tick) & 0xFF, int(tick) >> 8) for tick in ticks]


@needs_the_motor_bus
def test_the_world_keeps_up_with_the_clock(running: RunningWorld) -> None:
    first = running.moment().seconds_of_the_physics
    start = time.monotonic()
    time.sleep(1.0)
    second = running.moment().seconds_of_the_physics
    seconds_of_the_clock = time.monotonic() - start
    assert second - first == pytest.approx(seconds_of_the_clock, abs=0.15)


@needs_the_motor_bus
def test_the_arm_goes_where_the_bytes_say(running: RunningWorld) -> None:
    wanted = numpy.array([0.3, -1.0, 1.0, 0.8, 0.5, 0.6])
    running.write_to_every_motor(ADDRESS_OF_THE_GOAL, goals_at(wanted))
    running.write_to_every_motor(ADDRESS_OF_THE_FORCE, [(1,)] * 6)
    assert running.reaches(wanted, tolerance=0.02), running.angles()


@needs_the_motor_bus
def test_an_arm_without_force_falls_to_the_table(running: RunningWorld) -> None:
    """힘을 준 적이 없으면 팔은 제 무게에 처진다. 시작 자세의 어깨(-1.644rad)를 지키지 못한다."""
    time.sleep(1.5)
    moved = numpy.abs(running.angles() - numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS))
    assert numpy.max(moved) > 0.02, running.angles()


@needs_the_motor_bus
def test_the_block_is_placed_without_touching_the_arm(running: RunningWorld) -> None:
    hold_the_start_pose = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS)
    running.write_to_every_motor(ADDRESS_OF_THE_GOAL, goals_at(hold_the_start_pose))
    running.write_to_every_motor(ADDRESS_OF_THE_FORCE, [(1,)] * 6)
    assert running.reaches(hold_the_start_pose, tolerance=0.02), running.angles()
    before = running.angles()
    number = running.world.place_the_block(PlaceForTheBlock(forward=0.25, left=-0.06, turn=0.4))
    time.sleep(0.2)
    moment = running.moment()
    assert moment.number_of_the_placement == number == 1
    forward, left, _ = position_of_the_block(moment.data)
    assert (forward, left) == pytest.approx((0.25, -0.06), abs=0.002)
    assert running.angles() == pytest.approx(before, abs=0.01)
    assert not moment.judgment().block_is_in_the_box()


@needs_the_motor_bus
def test_a_moment_does_not_change_while_the_world_goes_on(running: RunningWorld) -> None:
    moment = running.moment()
    seconds = moment.seconds_of_the_physics
    time.sleep(0.1)
    assert moment.seconds_of_the_physics == seconds
    assert running.moment().seconds_of_the_physics > seconds
