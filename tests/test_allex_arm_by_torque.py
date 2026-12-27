"""토크 제어의 식과, ALLEX 오른팔의 중력 보상·임피던스를 확인한다.

ALLEX 모델은 저장소에 없다. 받아 둔 PC에서만 모델이 필요한 시험을 돌리고, 없으면 건너뛴다.
"""

from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")

from allex_arm_by_torque import (  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
    RightArmOfAllex,
    SettingsOfTheImpedance,
    damping_for,
)
from measure_the_torque_control_of_the_allex_arm import overshoot_of_the_formula  # noqa: E402  위와 같은 이유다.

FILE_OF_THE_SCENE = (
    Path(__file__).resolve().parent.parent / "teleop_eval" / "external" / "allex_model" / "mjcf" / "scene.xml"
)
needs_the_allex_model = pytest.mark.skipif(not FILE_OF_THE_SCENE.is_file(), reason="ALLEX 모델을 받지 않은 PC")


def test_the_damping_of_one_mass_is_two_times_the_ratio_times_the_root() -> None:
    damping = damping_for(numpy.array([[4.0]]), numpy.array([100.0]), damping_ratio=0.5)
    assert damping[0, 0] == pytest.approx(2.0 * 0.5 * numpy.sqrt(4.0 * 100.0))


def test_the_damping_keeps_the_ratio_in_every_direction_when_the_mass_couples_them() -> None:
    inertia = numpy.array([[3.0, 1.0], [1.0, 2.0]])
    stiffness = numpy.array([200.0, 50.0])
    ratio = 0.3
    damping = damping_for(inertia, stiffness, ratio)
    upper = numpy.hstack([numpy.zeros((2, 2)), numpy.eye(2)])
    inverse = numpy.linalg.inv(inertia)
    lower = numpy.hstack([-inverse @ numpy.diag(stiffness), -inverse @ damping])
    roots = numpy.linalg.eigvals(numpy.vstack([upper, lower]))
    numpy.testing.assert_allclose(-roots.real / numpy.abs(roots), ratio, rtol=1e-9)


def test_a_damping_ratio_of_one_has_no_overshoot_and_less_damping_has_more() -> None:
    assert overshoot_of_the_formula(1.0) == 0.0
    assert overshoot_of_the_formula(0.2) == pytest.approx(52.66, abs=0.01)
    assert overshoot_of_the_formula(0.2) > overshoot_of_the_formula(0.7)


@needs_the_allex_model
def test_the_gravity_torques_are_those_of_mujoco() -> None:
    arm = RightArmOfAllex(FILE_OF_THE_SCENE)
    numpy.testing.assert_allclose(arm.torques_that_hold_the_gravity(), arm.data.qfrc_bias, atol=1e-10)


@needs_the_allex_model
def test_the_hand_gives_way_by_the_force_over_the_stiffness() -> None:
    arm = RightArmOfAllex(FILE_OF_THE_SCENE, with_joint_friction=False)
    settings = SettingsOfTheImpedance(stiffness=1000.0)
    start = arm.place_of_the_hand_at_the_start
    for _ in range(1500):
        arm.step(arm.torques_of_the_impedance(start, settings), numpy.array([-20.0, 0.0, 0.0]))
    numpy.testing.assert_allclose(arm.place_of_the_hand() - start, [-0.02, 0.0, 0.0], atol=1e-4)
