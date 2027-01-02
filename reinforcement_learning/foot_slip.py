"""바닥을 딛고 있는 발이 얼마나 미끄러졌는지 측정한다."""

from dataclasses import dataclass

import mujoco
import numpy
from g1_tracking_simulation import G1TrackingSimulation

SIDES = ("left", "right")
# 발이 이만큼(N)의 힘을 받아야 바닥을 딛고 있는 것으로 본다. 로봇의 무게는 약 340N이다.
MIN_STANCE_FORCE_N = 60.0
CONTACT_FORCE_SIZE = 6


@dataclass(frozen=True)
class StanceFoot:
    """바닥을 딛고 있는 발 하나. contact_point_m은 바닥에서 힘을 받는 위치이고, contact_point_in_foot_m은 같은 점을
    발에서 본 위치다."""

    body_id: int
    contact_point_m: numpy.ndarray
    contact_point_in_foot_m: numpy.ndarray


@dataclass(frozen=True)
class FootSlip:
    """한 스텝(0.02초) 동안 바닥을 딛고 있는 발이 바닥 위에서 움직인 것."""

    frame: int
    start_m: numpy.ndarray
    end_m: numpy.ndarray

    def compute_distance_m(self) -> float:
        return float(numpy.linalg.norm((self.end_m - self.start_m)[:2]))


def find_sole_geom_ids(model: mujoco.MjModel, side: str) -> list[int]:
    """왼발이나 오른발의 발바닥에서, 충돌을 계산하는 도형들의 번호를 찾는다."""
    return [geom_id for geom_id in range(model.ngeom) if model.geom(geom_id).name.startswith(f"{side}_foot")]


def set_sole_friction(model: mujoco.MjModel, friction: float) -> None:
    for side in SIDES:
        for geom_id in find_sole_geom_ids(model, side):
            model.geom_friction[geom_id, 0] = friction


def find_stance_feet(simulation: G1TrackingSimulation) -> list[StanceFoot]:
    """지금 몸무게를 받치고 있는 발들을 찾는다."""
    stance_feet = []
    contact_force = numpy.zeros(CONTACT_FORCE_SIZE)
    for side in SIDES:
        sole_geom_ids = find_sole_geom_ids(simulation.model, side)
        normal_force_n = 0.0
        contact_point_m = numpy.zeros(3)
        for contact_index in range(simulation.data.ncon):
            contact = simulation.data.contact[contact_index]
            if contact.geom1 not in sole_geom_ids and contact.geom2 not in sole_geom_ids:
                continue
            mujoco.mj_contactForce(simulation.model, simulation.data, contact_index, contact_force)
            normal_force_n += contact_force[0]
            contact_point_m += contact_force[0] * contact.pos
        if normal_force_n < MIN_STANCE_FORCE_N:
            continue
        contact_point_m /= normal_force_n
        body_id = int(simulation.model.geom_bodyid[sole_geom_ids[0]])
        foot_rotation = simulation.data.xmat[body_id].reshape(3, 3)
        stance_feet.append(
            StanceFoot(body_id, contact_point_m, foot_rotation.T @ (contact_point_m - simulation.data.xpos[body_id]))
        )
    return stance_feet


def compute_foot_slips(previous_stance_feet: list[StanceFoot], simulation: G1TrackingSimulation) -> list[FootSlip]:
    """이전 스텝에서 바닥을 딛고 있었고 지금도 딛고 있는 발이, 그 사이에 바닥 위에서 움직인 것을 계산한다."""
    stance_body_ids = {foot.body_id for foot in find_stance_feet(simulation)}
    slips = []
    for foot in previous_stance_feet:
        if foot.body_id not in stance_body_ids:
            continue
        foot_rotation = simulation.data.xmat[foot.body_id].reshape(3, 3)
        current_point_m = simulation.data.xpos[foot.body_id] + foot_rotation @ foot.contact_point_in_foot_m
        slips.append(FootSlip(simulation.frame, foot.contact_point_m, current_point_m))
    return slips
