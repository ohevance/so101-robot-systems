"""위치 구동기를 토크 모터로 바꾼 제어기가 원래 구동기와 같은 동작을 하는지, 제어 주기를 늦추면 토크를 유지하는지
확인한다."""

import pytest

mujoco = pytest.importorskip("mujoco")
numpy = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from evaluate_reach_policy_with_torque_controller import (  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.
    ArmTorqueController,
    TorqueControllerSettings,
)
from so101_reach_environment import (  # noqa: E402  위와 같은 이유다.
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)

STEP_COUNT = 30
TEST_ACTION = numpy.array([0.5, -0.3, 0.4, 0.2, -0.5])
ZERO_ACTION = numpy.zeros(5)


def compute_final_joint_positions(
    settings: TorqueControllerSettings | None, action: numpy.ndarray = TEST_ACTION
) -> numpy.ndarray:
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    environment.reset(seed=1)
    if settings is not None:
        initial_joint_positions = environment.data.qpos.copy()
        controller = ArmTorqueController(environment, settings)
        controller.target_positions[:] = initial_joint_positions[controller.joint_position_addresses]
        mujoco.set_mjcb_control(controller)
    try:
        for _ in range(STEP_COUNT):
            environment.step(action)
    finally:
        mujoco.set_mjcb_control(None)
    return environment.data.qpos[environment.addresses_of_the_joint_positions].copy()


def test_same_gains_move_arm_like_servo() -> None:
    servo_positions = compute_final_joint_positions(None)
    torque_positions = compute_final_joint_positions(TorqueControllerSettings("same"))
    numpy.testing.assert_allclose(torque_positions, servo_positions, atol=0.02)


def test_gravity_compensation_keeps_soft_arm_closer_to_targets() -> None:
    """움직이지 않게 두면, 강성을 낮춘 팔은 자기 무게 때문에 처진다. 중력을 보상하면 덜 처진다."""
    servo_positions = compute_final_joint_positions(None, ZERO_ACTION)
    soft_settings = TorqueControllerSettings("soft", stiffness_scale=0.01)
    gravity_compensated_settings = TorqueControllerSettings("soft", stiffness_scale=0.01, has_gravity_compensation=True)
    sag_without_compensation = numpy.abs(
        compute_final_joint_positions(soft_settings, ZERO_ACTION) - servo_positions
    ).max()
    sag_with_compensation = numpy.abs(
        compute_final_joint_positions(gravity_compensated_settings, ZERO_ACTION) - servo_positions
    ).max()
    assert sag_with_compensation < sag_without_compensation / 5.0


def test_torque_is_held_between_two_calculations() -> None:
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    controller = ArmTorqueController(environment, TorqueControllerSettings("slow", control_interval_steps=10))
    controller(environment.model, environment.data)
    first_torques = environment.data.ctrl.copy()
    environment.data.qpos[controller.joint_position_addresses] += 0.01
    controller(environment.model, environment.data)
    numpy.testing.assert_array_equal(environment.data.ctrl, first_torques)
