"""디디고 있는 발이 바닥에서 얼마나 미끄러졌는지 잰다."""

from dataclasses import dataclass

import mujoco
import numpy
from g1_that_tracks_a_motion import G1ThatTracksAMotion

SIDES = ("left", "right")
# 발에 이만큼(N)은 실려야 디딘 것으로 본다. 로봇의 무게는 340N쯤이다.
FORCE_OF_A_STANDING_FOOT = 60.0
NUMBER_OF_VALUES_OF_A_CONTACT_FORCE = 6


@dataclass(frozen=True)
class StandingFoot:
    """디딘 발 하나. place는 바닥에서 힘을 받는 자리(m), place_on_the_foot은 같은 점을 발에서 본 자리다."""

    body: int
    place: numpy.ndarray
    place_on_the_foot: numpy.ndarray


@dataclass(frozen=True)
class SlideOfAFoot:
    """한 걸음(0.02초) 동안 디딘 발이 바닥에서 움직인 것."""

    frame: int
    start: numpy.ndarray
    end: numpy.ndarray

    def meters(self) -> float:
        return float(numpy.linalg.norm((self.end - self.start)[:2]))


def soles_of(model: mujoco.MjModel, side: str) -> list[int]:
    """그 쪽 발바닥의 부딪히는 모양들의 번호."""
    return [number for number in range(model.ngeom) if model.geom(number).name.startswith(f"{side}_foot")]


def give_the_soles_a_friction(model: mujoco.MjModel, friction: float) -> None:
    for side in SIDES:
        for number in soles_of(model, side):
            model.geom_friction[number, 0] = friction


def standing_feet_of(robot: G1ThatTracksAMotion) -> list[StandingFoot]:
    """지금 무게가 실린 발들."""
    feet = []
    force = numpy.zeros(NUMBER_OF_VALUES_OF_A_CONTACT_FORCE)
    for side in SIDES:
        soles = soles_of(robot.model, side)
        load = 0.0
        place = numpy.zeros(3)
        for number in range(robot.data.ncon):
            contact = robot.data.contact[number]
            if contact.geom1 not in soles and contact.geom2 not in soles:
                continue
            mujoco.mj_contactForce(robot.model, robot.data, number, force)
            load += force[0]
            place += force[0] * contact.pos
        if load < FORCE_OF_A_STANDING_FOOT:
            continue
        place /= load
        body = int(robot.model.geom_bodyid[soles[0]])
        turn = robot.data.xmat[body].reshape(3, 3)
        feet.append(StandingFoot(body, place, turn.T @ (place - robot.data.xpos[body])))
    return feet


def slides_since(before: list[StandingFoot], robot: G1ThatTracksAMotion) -> list[SlideOfAFoot]:
    """앞의 걸음에서 디뎠고 지금도 디딘 발이 그 사이에 바닥에서 움직인 것."""
    bodies_that_stand = {foot.body for foot in standing_feet_of(robot)}
    slides = []
    for foot in before:
        if foot.body not in bodies_that_stand:
            continue
        turn = robot.data.xmat[foot.body].reshape(3, 3)
        now = robot.data.xpos[foot.body] + turn @ foot.place_on_the_foot
        slides.append(SlideOfAFoot(robot.frame, foot.place, now))
    return slides
