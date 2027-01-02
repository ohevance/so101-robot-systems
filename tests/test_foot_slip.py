"""바닥을 딛고 있는 발이 미끄러진 거리를 바르게 측정하는지 확인한다. MuJoCo Playground가 없으면 건너뛴다."""

import mujoco
import numpy
import pytest

pytest.importorskip("mujoco_playground.robots.g1.sim")

from foot_slip import (  # noqa: E402
    SIDES,
    compute_foot_slips,
    find_sole_geom_ids,
    find_stance_feet,
    set_sole_friction,
)
from g1_tracking_simulation import G1TrackingSimulation, ReferenceMotion  # noqa: E402  위의 것이 없으면 건너뛴다.
from mujoco_playground.robots.g1.sim import device  # noqa: E402

STEPS_TO_SETTLE = 15
PUSH_SPEED_MPS = 1.0


def make_standing_robot(friction: float) -> G1TrackingSimulation:
    """무릎을 조금 굽히고 두 발로 선 로봇을 만든다."""
    simulation = G1TrackingSimulation(ReferenceMotion(*[numpy.zeros((2, 40, 4))] * 6))
    set_sole_friction(simulation.model, friction)
    simulation.data.qpos[:3] = device.KNEES_BENT_ROOT_POS
    simulation.data.qpos[3:7] = device.KNEES_BENT_ROOT_QUAT
    simulation.data.qpos[7:] = simulation.default_joint_angles_rad
    mujoco.mj_forward(simulation.model, simulation.data)
    for _ in range(STEPS_TO_SETTLE):
        simulation.apply_joint_targets(simulation.default_joint_angles_rad)
    return simulation


def measure_slip_after_push_cm(friction: float) -> float:
    simulation = make_standing_robot(friction)
    simulation.data.qvel[1] += PUSH_SPEED_MPS
    total_slip_cm = 0.0
    for _ in range(STEPS_TO_SETTLE):
        stance_feet = find_stance_feet(simulation)
        simulation.apply_joint_targets(simulation.default_joint_angles_rad)
        total_slip_cm += 100.0 * sum(slip.compute_distance_m() for slip in compute_foot_slips(stance_feet, simulation))
    return total_slip_cm


def test_friction_is_set_on_every_sole() -> None:
    simulation = make_standing_robot(0.35)
    for side in SIDES:
        sole_geom_ids = find_sole_geom_ids(simulation.model, side)
        assert sole_geom_ids
        numpy.testing.assert_allclose(simulation.model.geom_friction[sole_geom_ids, 0], 0.35)


def test_both_feet_of_standing_robot_are_in_stance() -> None:
    stance_feet = find_stance_feet(make_standing_robot(0.6))
    assert len(stance_feet) == len(SIDES)
    for foot in stance_feet:
        assert foot.contact_point_m[2] == pytest.approx(0.0, abs=0.01)


def test_feet_slip_further_on_slippery_floor() -> None:
    assert measure_slip_after_push_cm(0.1) > 3.0 * measure_slip_after_push_cm(1.0)
