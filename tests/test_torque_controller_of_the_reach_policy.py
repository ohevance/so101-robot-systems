"""위치 구동기를 토크 모터로 바꾼 제어기가 원래 구동기와 같은 일을 하는지, 주기를 늦추면 토크를 그대로 두는지 본다."""

import pytest

mujoco = pytest.importorskip("mujoco")
numpy = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from run_the_reach_policy_through_a_torque_controller import (  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
    SettingsOfTheTorqueController,
    TorqueControllerOfTheArm,
)
from so101_reach_environment import (  # noqa: E402  위와 같은 이유다.
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)

STEPS = 30
ACTION = numpy.array([0.5, -0.3, 0.4, 0.2, -0.5])
NO_ACTION = numpy.zeros(5)


def angles_after_some_steps(
    settings: SettingsOfTheTorqueController | None, action: numpy.ndarray = ACTION
) -> numpy.ndarray:
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    environment.reset(seed=1)
    if settings is not None:
        angles_at_the_start = environment.data.qpos.copy()
        controller = TorqueControllerOfTheArm(environment, settings)
        controller.targets[:] = angles_at_the_start[controller.addresses_of_the_angles]
        mujoco.set_mjcb_control(controller)
    try:
        for _ in range(STEPS):
            environment.step(action)
    finally:
        mujoco.set_mjcb_control(None)
    return environment.data.qpos[environment.addresses_of_the_joint_positions].copy()


def test_the_same_gains_move_the_arm_like_the_servo() -> None:
    by_the_servo = angles_after_some_steps(None)
    by_torque = angles_after_some_steps(SettingsOfTheTorqueController("same"))
    numpy.testing.assert_allclose(by_torque, by_the_servo, atol=0.02)


def test_holding_the_gravity_leaves_a_soft_arm_closer_to_its_targets() -> None:
    """팔을 가만히 두면, 강성을 낮춘 팔은 제 무게로 처진다. 중력을 받치면 덜 처진다."""
    by_the_servo = angles_after_some_steps(None, NO_ACTION)
    soft = SettingsOfTheTorqueController("soft", share_of_the_stiffness=0.01)
    soft_with_gravity = SettingsOfTheTorqueController("soft", share_of_the_stiffness=0.01, holds_the_gravity=True)
    sag = numpy.abs(angles_after_some_steps(soft, NO_ACTION) - by_the_servo).max()
    sag_with_gravity = numpy.abs(angles_after_some_steps(soft_with_gravity, NO_ACTION) - by_the_servo).max()
    assert sag_with_gravity < sag / 5.0


def test_the_torque_is_held_between_two_calculations() -> None:
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    controller = TorqueControllerOfTheArm(
        environment, SettingsOfTheTorqueController("slow", steps_between_calculations=10)
    )
    controller(environment.model, environment.data)
    first = environment.data.ctrl.copy()
    environment.data.qpos[controller.addresses_of_the_angles] += 0.01
    controller(environment.model, environment.data)
    numpy.testing.assert_array_equal(environment.data.ctrl, first)
