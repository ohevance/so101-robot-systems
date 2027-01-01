"""시작 자세로 돌아가는 판단의 테스트."""

import math

import mujoco
import numpy
import pytest
from journey_to_the_start_pose import (
    LARGEST_LAG,
    SMALL_MOVEMENTS,
    TARGETS_BEHIND_WHEN_STUCK,
    ArmIsStuckError,
    JourneyToTheStartPose,
)
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import (
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from so101_table_scene import NAME_OF_THE_BLOCK, places_of_the_block
from starting_states_of_the_pick_task import targets_over
from way_to_the_start_pose import middle_of_the_places_the_policy_knows

START = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS)
LARGEST_STEP = 0.024
ABOVE_THE_TABLE = START + numpy.array([0.3, 0.4, -0.3, 0.2, 0.5, 0.4])
# 2026-12-30에 시뮬레이션에서 실패한 시도의 끝. 벌린 집게가 상자의 모서리를 감싸고 있다.
AROUND_THE_CORNER_OF_THE_BOX = numpy.array([-0.440, 1.214, -1.471, 1.664, -1.375, 0.921])


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def test_an_arm_that_follows_comes_to_the_start_pose(model: mujoco.MjModel) -> None:
    journey = JourneyToTheStartPose(model, ABOVE_THE_TABLE, ABOVE_THE_TABLE, LARGEST_STEP)
    measured = ABOVE_THE_TABLE
    while not journey.has_sent_everything():
        targets = journey.next_targets(measured)
        assert numpy.max(numpy.abs(targets - measured)) <= LARGEST_STEP + 1e-12
        measured = targets
    assert measured == pytest.approx(START)
    assert journey.small_movements_tried == 0


def targets_sent_to_an_arm_that_does_not_move(journey: JourneyToTheStartPose, number: int) -> list[numpy.ndarray]:
    return [journey.next_targets(ABOVE_THE_TABLE) for _ in range(number)]


def test_an_arm_that_does_not_move_is_stuck_after_a_while(model: mujoco.MjModel) -> None:
    """차이가 한계를 넘은 채로 15번째가 되면 미는 것을 그만두고 잰 자리에서 다시 시작한다."""
    journey = JourneyToTheStartPose(model, ABOVE_THE_TABLE, ABOVE_THE_TABLE, LARGEST_STEP)
    lags = []
    while journey.small_movements_tried == 0:
        targets = journey.next_targets(ABOVE_THE_TABLE)
        lags.append(float(numpy.max(numpy.abs(targets - ABOVE_THE_TABLE))))
    before_it_was_found = lags[:-1]
    assert sum(lag > LARGEST_LAG for lag in before_it_was_found) == TARGETS_BEHIND_WHEN_STUCK
    assert lags[-1] <= LARGEST_STEP + 1e-12


def test_every_small_movement_is_tried_once_and_then_a_person_is_called(model: mujoco.MjModel) -> None:
    journey = JourneyToTheStartPose(model, ABOVE_THE_TABLE, ABOVE_THE_TABLE, LARGEST_STEP)
    with pytest.raises(ArmIsStuckError, match="걸려"):
        targets_sent_to_an_arm_that_does_not_move(journey, 2_000)
    assert journey.small_movements_tried == len(SMALL_MOVEMENTS)


def test_the_first_small_movement_goes_to_the_elbow(model: mujoco.MjModel) -> None:
    journey = JourneyToTheStartPose(model, ABOVE_THE_TABLE, ABOVE_THE_TABLE, LARGEST_STEP)
    while journey.small_movements_tried == 0:
        targets = journey.next_targets(ABOVE_THE_TABLE)
    moved = targets - ABOVE_THE_TABLE
    assert moved[2] == pytest.approx(LARGEST_STEP)
    assert numpy.delete(moved, 2) == pytest.approx(numpy.zeros(5))


class ArmInTheScene:
    """책상 장면의 팔. 목표를 주면 물리가 0.02초씩 간다."""

    def __init__(self, model: mujoco.MjModel, number_of_the_place: int) -> None:
        self._environment = So101TableEnvironment(model)
        self._environment.start_a_trial_on(number_of_the_place)

    def put_the_arm_at(self, angles: numpy.ndarray) -> None:
        data = self._environment.data
        data.qpos[self._environment.addresses_of_the_joint_positions] = angles
        data.ctrl[self._environment.indices_of_the_actuators] = angles
        mujoco.mj_forward(self._environment.model, data)

    def measured(self) -> numpy.ndarray:
        return self._environment.data.qpos[self._environment.addresses_of_the_joint_positions].copy()

    def targets(self) -> numpy.ndarray:
        return self._environment.data.ctrl[self._environment.indices_of_the_actuators].copy()

    def place_of_the_block(self) -> numpy.ndarray:
        return self._environment.data.body(NAME_OF_THE_BLOCK).xpos.copy()

    def turn_of_the_block(self) -> float:
        """블록의 면이 책상의 앞뒤와 이루는 각도(rad). 90도마다 같은 모양이라 -45도에서 45도 사이로 낸다."""
        axis = self._environment.data.body(NAME_OF_THE_BLOCK).xmat.reshape(3, 3)[:, 0]
        quarter = math.pi / 2
        return (math.atan2(axis[1], axis[0]) + quarter / 2) % quarter - quarter / 2

    def follow(self, targets: numpy.ndarray) -> None:
        self._environment.data.ctrl[self._environment.indices_of_the_actuators] = targets
        for _ in range(6):
            mujoco.mj_step(self._environment.model, self._environment.data)

    def go_to(self, goal: numpy.ndarray) -> None:
        while numpy.max(numpy.abs(goal - self.targets())) > 0.0:
            self.follow(self.targets() + numpy.clip(goal - self.targets(), -LARGEST_STEP, LARGEST_STEP))
        for _ in range(25):
            self.follow(goal)


def seconds_to_come_home(arm: ArmInTheScene, journey: JourneyToTheStartPose) -> float:
    seconds = 0.0
    while not journey.has_sent_everything() or numpy.max(numpy.abs(arm.measured() - START)) > 0.05:
        assert seconds < 20.0, numpy.round(arm.measured(), 3)
        arm.follow(journey.next_targets(arm.measured()))
        seconds += 0.02
    return seconds


def test_an_arm_that_hugs_the_corner_of_the_box_comes_home(model: mujoco.MjModel) -> None:
    """그때는 손을 들기만 해서는 빠지지 않았다."""
    arm = ArmInTheScene(model, number_of_the_place=4)
    arm.put_the_arm_at(AROUND_THE_CORNER_OF_THE_BOX)
    journey = JourneyToTheStartPose(model, AROUND_THE_CORNER_OF_THE_BOX, AROUND_THE_CORNER_OF_THE_BOX, LARGEST_STEP)
    seconds_to_come_home(arm, journey)
    assert journey.small_movements_tried > 0
    assert not journey.holds_something


def test_a_block_in_the_hand_is_brought_back_to_a_place_the_policy_knows(model: mujoco.MjModel) -> None:
    """블록을 집어 상자 쪽으로 옮기던 도중에 고장이 난 때다. 놓으면 정책이 모르는 자리(0.30, 0.02)에 떨어진다."""
    arm = ArmInTheScene(model, number_of_the_place=2)
    follower = So101HandFollower(model, SettingsOfTheHandFollower())
    above = arm.targets()
    above[5] = 1.2
    forward, left = places_of_the_block()[2]
    for place in [(forward, left, 0.09), (forward, left, 0.018)]:
        above = targets_over(follower, place, 0.0, above)
        arm.go_to(above)
    closed = above.copy()
    closed[5] = -0.17
    arm.go_to(closed)
    arm.go_to(targets_over(follower, (0.30, 0.02, 0.10), 0.0, closed))
    assert arm.place_of_the_block()[2] > 0.08

    journey = JourneyToTheStartPose(model, arm.measured(), arm.targets(), LARGEST_STEP)
    assert journey.holds_something
    seconds_to_come_home(arm, journey)

    forward, left = middle_of_the_places_the_policy_knows()
    assert arm.place_of_the_block() == pytest.approx([forward, left, 0.015], abs=0.01)
    assert abs(math.degrees(arm.turn_of_the_block())) < 15.0
    assert journey.small_movements_tried == 0


def test_an_empty_hand_does_not_make_the_detour(model: mujoco.MjModel) -> None:
    closed = ABOVE_THE_TABLE.copy()
    closed[5] = -0.15
    journey = JourneyToTheStartPose(model, closed, closed - 0.02, LARGEST_STEP)
    assert not journey.holds_something
