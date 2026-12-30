"""기준 동작을 따라 하는 시도 하나. 그대로 하는 시도와, 바닥과 몸을 바꾸고 밀면서 하는 시도가 있다.

바꾸는 폭과 미는 세기는 학습할 때와 같다(MuJoCo Playground 1.1.1의 G1WholeBodyTracking):
  - 발바닥의 마찰 0.3~1.2, 몸통의 무게중심 앞뒤 2.5cm, 좌우와 위아래 5cm 안.
  - 1~3초마다 한 번씩 골반의 속도를 갑자기 바꾼다: 앞뒤와 좌우 0.5m/s, 위아래 0.2m/s, 기울기 0.52rad/s,
    돌기 0.78rad/s 안.
  - 관측에 섞는 잡음도 학습할 때와 같다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from g1_that_tracks_a_motion import (
    NAME_OF_THE_TORSO,
    NUMBER_OF_AXES,
    NUMBER_OF_JOINTS,
    NUMBER_OF_SPEEDS_OF_THE_BASE,
    SECONDS_OF_ONE_ACTION,
    G1ThatTracksAMotion,
    ReferenceMotion,
)
from tracking_policy_of_the_g1 import TrackingPolicy

LOWEST_FRICTION = 0.3
HIGHEST_FRICTION = 1.2
LARGEST_SHIFT_OF_THE_CENTER = (0.025, 0.05, 0.05)
SHORTEST_TIME_BETWEEN_THE_PUSHES = 1.0
LONGEST_TIME_BETWEEN_THE_PUSHES = 3.0
LARGEST_PUSH = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
# 관측의 차례대로, (숫자의 개수, 섞는 잡음의 가장 큰 값).
NOISE_OF_THE_OBSERVATION = (
    (2 * NUMBER_OF_JOINTS, 0.0),
    (NUMBER_OF_AXES, 0.25),
    (2 * NUMBER_OF_AXES, 0.05),
    (NUMBER_OF_AXES, 0.5),
    (NUMBER_OF_AXES, 0.2),
    (NUMBER_OF_JOINTS, 0.01),
    (NUMBER_OF_JOINTS, 0.5),
    (NUMBER_OF_JOINTS, 0.0),
)


@dataclass(frozen=True)
class ResultOfATrial:
    """시도 하나의 결과. 끝까지 가지 못했으면 seconds는 넘어지거나 손발이 벗어난 때다."""

    reached_the_end: bool
    has_fallen: bool
    seconds: float
    error_of_the_joints_in_degrees: float
    error_of_the_places_in_centimeters: float
    number_of_pushes: int


def largest_noises() -> numpy.ndarray:
    parts = []
    for count, largest in NOISE_OF_THE_OBSERVATION:
        parts.append(numpy.full(count, largest))
    return numpy.concatenate(parts)


class DisturbancesOfATrial:
    """시도 하나에서 바꾸는 것들. 씨앗(seed)이 같으면 똑같이 바꾼다."""

    def __init__(self, robot: G1ThatTracksAMotion, seed: int) -> None:
        self.robot = robot
        self.random = numpy.random.default_rng(seed)
        self.largest_noises = largest_noises()
        self.number_of_pushes = 0
        self.next_push = self.time_until_the_next_push()
        self.change_the_body_and_the_floor()

    def time_until_the_next_push(self) -> float:
        return self.random.uniform(SHORTEST_TIME_BETWEEN_THE_PUSHES, LONGEST_TIME_BETWEEN_THE_PUSHES)

    def change_the_body_and_the_floor(self) -> None:
        model = self.robot.model
        torso = model.body(NAME_OF_THE_TORSO).id
        largest_shift = numpy.array(LARGEST_SHIFT_OF_THE_CENTER)
        model.body_ipos[torso] += self.random.uniform(-largest_shift, largest_shift)
        self.friction = self.random.uniform(LOWEST_FRICTION, HIGHEST_FRICTION)
        for number in range(model.ngeom):
            if "foot" in model.geom(number).name:
                model.geom_friction[number, 0] = self.friction

    def noisy(self, observation: numpy.ndarray) -> numpy.ndarray:
        return observation + self.random.uniform(-self.largest_noises, self.largest_noises)

    def push_when_it_is_time(self, seconds: float) -> None:
        if seconds < self.next_push:
            return
        largest = numpy.array(LARGEST_PUSH)
        push = self.random.uniform(-largest, largest)
        data = self.robot.data
        turn = numpy.zeros(NUMBER_OF_AXES * NUMBER_OF_AXES)
        mujoco.mju_quat2Mat(turn, data.qpos[NUMBER_OF_AXES : NUMBER_OF_AXES + 4])
        spin = turn.reshape(NUMBER_OF_AXES, NUMBER_OF_AXES).T @ push[NUMBER_OF_AXES:]
        data.qvel[:NUMBER_OF_AXES] += push[:NUMBER_OF_AXES]
        data.qvel[NUMBER_OF_AXES:NUMBER_OF_SPEEDS_OF_THE_BASE] += spin
        self.number_of_pushes += 1
        self.next_push = seconds + self.time_until_the_next_push()


def result_of(robot: G1ThatTracksAMotion, errors: list[tuple[float, float]], pushes: int) -> ResultOfATrial:
    average = numpy.mean(numpy.array(errors), axis=0)
    return ResultOfATrial(
        reached_the_end=not robot.has_failed(),
        has_fallen=robot.has_fallen(),
        seconds=robot.frame * SECONDS_OF_ONE_ACTION,
        error_of_the_joints_in_degrees=float(average[0]),
        error_of_the_places_in_centimeters=float(average[1]),
        number_of_pushes=pushes,
    )


def track_the_motion(robot: G1ThatTracksAMotion, policy: TrackingPolicy) -> ResultOfATrial:
    """처음부터 끝까지 그대로 따라 한다."""
    robot.stand_at(0)
    errors = []
    while robot.frame < robot.reference.number_of_frames - 1:
        robot.act(policy.action_for(robot.observation()))
        errors.append((robot.error_of_the_joints(), robot.error_of_the_places()))
        if robot.has_failed():
            break
    return result_of(robot, errors, 0)


def send_only_the_angles(robot: G1ThatTracksAMotion) -> ResultOfATrial:
    """정책 없이, 기준 동작의 관절 각도를 모터에 그대로 보낸다. 넘어질 때까지 한다."""
    robot.stand_at(0)
    errors = []
    while robot.frame < robot.reference.number_of_frames - 1:
        robot.go_to(robot.reference.joints[robot.frame])
        errors.append((robot.error_of_the_joints(), robot.error_of_the_places()))
        if robot.has_fallen():
            break
    return result_of(robot, errors, 0)


def track_the_motion_while_pushed(reference: ReferenceMotion, policy: TrackingPolicy, seed: int) -> ResultOfATrial:
    """바닥과 몸을 바꾸고, 밀고, 관측에 잡음을 섞으면서 따라 한다."""
    robot = G1ThatTracksAMotion(reference)
    disturbances = DisturbancesOfATrial(robot, seed)
    robot.stand_at(0)
    errors = []
    while robot.frame < reference.number_of_frames - 1:
        disturbances.push_when_it_is_time(robot.frame * SECONDS_OF_ONE_ACTION)
        robot.act(policy.action_for(disturbances.noisy(robot.observation())))
        errors.append((robot.error_of_the_joints(), robot.error_of_the_places()))
        if robot.has_failed():
            break
    return result_of(robot, errors, disturbances.number_of_pushes)
