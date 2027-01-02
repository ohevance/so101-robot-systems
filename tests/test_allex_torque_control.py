"""토크 제어의 식과, ALLEX 오른팔의 중력 보상과 임피던스 제어를 확인한다.

ALLEX 모델은 저장소에 없다. 모델을 내려받은 PC에서만 모델이 필요한 테스트를 실행하고, 없으면 건너뛴다.
"""

from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")

from allex_torque_control import (  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
    AllexRightArm,
    ImpedanceSettings,
    compute_damping_matrix,
)
from measure_allex_torque_control import compute_theoretical_overshoot_percent  # noqa: E402  위와 같은 이유다.

SCENE_FILE = Path(__file__).resolve().parent.parent / "teleop_eval" / "external" / "allex_model" / "mjcf" / "scene.xml"
requires_allex_model = pytest.mark.skipif(not SCENE_FILE.is_file(), reason="ALLEX 모델을 내려받지 않은 PC")


def test_damping_of_one_mass_matches_the_formula() -> None:
    damping = compute_damping_matrix(numpy.array([[4.0]]), numpy.array([100.0]), damping_ratio=0.5)
    assert damping[0, 0] == pytest.approx(2.0 * 0.5 * numpy.sqrt(4.0 * 100.0))


def test_damping_ratio_is_the_same_in_every_direction_with_coupled_inertia() -> None:
    inertia = numpy.array([[3.0, 1.0], [1.0, 2.0]])
    stiffness = numpy.array([200.0, 50.0])
    ratio = 0.3
    damping = compute_damping_matrix(inertia, stiffness, ratio)
    upper = numpy.hstack([numpy.zeros((2, 2)), numpy.eye(2)])
    inverse = numpy.linalg.inv(inertia)
    lower_triangle = numpy.hstack([-inverse @ numpy.diag(stiffness), -inverse @ damping])
    roots = numpy.linalg.eigvals(numpy.vstack([upper, lower_triangle]))
    numpy.testing.assert_allclose(-roots.real / numpy.abs(roots), ratio, rtol=1e-9)


def test_critical_damping_has_no_overshoot_and_lower_ratios_have_more() -> None:
    assert compute_theoretical_overshoot_percent(1.0) == 0.0
    assert compute_theoretical_overshoot_percent(0.2) == pytest.approx(52.66, abs=0.01)
    assert compute_theoretical_overshoot_percent(0.2) > compute_theoretical_overshoot_percent(0.7)


@requires_allex_model
def test_gravity_torques_match_mujoco() -> None:
    arm = AllexRightArm(SCENE_FILE)
    numpy.testing.assert_allclose(arm.compute_gravity_torques(), arm.data.qfrc_bias, atol=1e-10)


@requires_allex_model
def test_hand_deflection_is_force_divided_by_stiffness() -> None:
    arm = AllexRightArm(SCENE_FILE, has_joint_friction=False)
    settings = ImpedanceSettings(stiffness=1000.0)
    start_position = arm.initial_hand_position
    for _ in range(1500):
        arm.step(arm.compute_impedance_torques(start_position, settings), numpy.array([-20.0, 0.0, 0.0]))
    numpy.testing.assert_allclose(arm.get_hand_position() - start_position, [-0.02, 0.0, 0.0], atol=1e-4)
