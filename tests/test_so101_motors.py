"""SO-101의 모터 값의 테스트: 로봇 모델과 같은지, 모델에 적용되는지, 명령이 늦게 도착하는지, 에피소드마다 바뀌는지."""

import dataclasses
from pathlib import Path

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from motors_of_the_so101 import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    ROBOT_FILE_MOTORS,
    VALUE_NAMES,
    MotorValues,
    TrainingMotors,
    load_the_motors,
    put_the_motors_into,
    repeat_for_six_motors,
    save_motors,
    step_with_delay,
)
from so101_pick_environments import (  # noqa: E402  위와 같은 이유다.
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    So101PickEnvironments,
    build_pick_model,
)
from so101_table_environment import (  # noqa: E402  위와 같은 이유다.
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    action_for_the_targets,
    build_the_model_of_the_environment,
)
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS, SO101_MODEL_FILE  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")

SOFT_MOTORS = repeat_for_six_motors(
    stiffness=16.0,
    controller_damping=0.5,
    joint_damping=0.8,
    friction=0.2,
    rotor_inertia=0.025,
    delay_physics_steps=4,
)


def test_robot_file_values_match_constants() -> None:
    model = mujoco.MjModel.from_xml_path(str(SO101_MODEL_FILE))
    for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
        actuator = model.actuator(name)
        assert actuator.gainprm[0] == pytest.approx(ROBOT_FILE_MOTORS.stiffness[joint])
        assert actuator.biasprm[1] == pytest.approx(-ROBOT_FILE_MOTORS.stiffness[joint])
        assert actuator.biasprm[2] == pytest.approx(-ROBOT_FILE_MOTORS.controller_damping[joint])
        assert model.joint(name).damping[0] == pytest.approx(ROBOT_FILE_MOTORS.joint_damping[joint])
        assert model.joint(name).frictionloss[0] == pytest.approx(ROBOT_FILE_MOTORS.friction[joint])
        assert model.joint(name).armature[0] == pytest.approx(ROBOT_FILE_MOTORS.rotor_inertia[joint])


def test_robot_file_stiffness_matches_calculation() -> None:
    stall_torque_nm = 30 * 9.8 / 100
    stall_current_a = 2.7
    volts_per_radian = 16 * 180 / numpy.pi
    assumed_resistance_ohm = 1.0
    calculated = stall_torque_nm / stall_current_a * volts_per_radian / assumed_resistance_ohm
    assert ROBOT_FILE_MOTORS.stiffness[0] == pytest.approx(calculated, abs=0.01)


def test_only_motor_values_change() -> None:
    before = build_the_model_of_the_environment()
    after = build_the_model_of_the_environment()
    put_the_motors_into(after, SOFT_MOTORS)
    for name in NAMES_OF_THE_ARM_JOINTS:
        assert after.actuator(name).gainprm[0] == 16.0
        assert after.joint(name).frictionloss[0] == 0.2
    numpy.testing.assert_array_equal(before.body_mass, after.body_mass)
    numpy.testing.assert_array_equal(before.actuator_forcerange, after.actuator_forcerange)
    block = before.joint("block").dofadr[0]
    numpy.testing.assert_array_equal(before.dof_damping[block:], after.dof_damping[block:])


def test_invalid_numbers_are_rejected() -> None:
    with pytest.raises(ValueError, match="stiffness"):
        dataclasses.replace(SOFT_MOTORS, stiffness=(16.0, 16.0))
    with pytest.raises(ValueError, match="friction"):
        dataclasses.replace(SOFT_MOTORS, friction=(-0.1,) * 6)
    with pytest.raises(ValueError, match="지연"):
        dataclasses.replace(SOFT_MOTORS, delay_physics_steps=-1)


def test_saved_motors_are_loaded_unchanged(tmp_path: Path) -> None:
    save_motors(SOFT_MOTORS, tmp_path / "motors.json", {"found_in": "a test"})
    assert load_the_motors(tmp_path / "motors.json") == SOFT_MOTORS


def make_arm_at_start(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
        data.joint(name).qpos[0] = START_POSE_OF_THE_ARM_IN_RADIANS[joint]
        data.actuator(name).ctrl[0] = START_POSE_OF_THE_ARM_IN_RADIANS[joint]
    return data


def test_command_reaches_motors_after_delay() -> None:
    model = build_the_model_of_the_environment()
    actuators = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
    targets = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS) + 0.2
    late = make_arm_at_start(model)
    step_with_delay(model, late, actuators, targets, delay_physics_steps=3, physics_step_count=10)
    expected_arm = make_arm_at_start(model)
    for step in range(10):
        if step == 3:
            expected_arm.ctrl[actuators] = targets
        mujoco.mj_step(model, expected_arm)
    numpy.testing.assert_array_equal(late.qpos, expected_arm.qpos)
    with pytest.raises(ValueError, match="지연"):
        step_with_delay(model, late, actuators, targets, delay_physics_steps=10, physics_step_count=10)


def test_random_motors_stay_within_spread() -> None:
    motors = TrainingMotors(SOFT_MOTORS, spread=2.0, max_delay_physics_steps=8)
    random_generator = numpy.random.default_rng(0)
    drawn = [motors.sample_motors(random_generator) for _ in range(300)]
    for name in VALUE_NAMES:
        fractions = numpy.array([getattr(drawn_motors, name) for drawn_motors in drawn]) / numpy.asarray(
            getattr(SOFT_MOTORS, name)
        )
        assert fractions.min() >= 0.5
        assert fractions.max() <= 2.0
        assert numpy.median(fractions) == pytest.approx(1.0, abs=0.1)
    delays = {drawn_motors.delay_physics_steps for drawn_motors in drawn}
    assert delays == set(range(9))
    with pytest.raises(ValueError, match="범위"):
        TrainingMotors(SOFT_MOTORS, spread=0.5)


def test_removing_visual_geometry_does_not_change_physics() -> None:
    whole_model = build_pick_model()
    small = build_pick_model(has_visual_geometry=True)
    assert small.nbuffer < whole_model.nbuffer / 10
    states = []
    for model in (whole_model, small):
        data = make_arm_at_start(model)
        data.ctrl[:] = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS) + 0.3
        mujoco.mj_step(model, data, nstep=60)
        states.append(data.qpos.copy())
    numpy.testing.assert_allclose(states[0], states[1], rtol=0.0, atol=1e-9)


def move_both(motors: MotorValues) -> tuple[numpy.ndarray, numpy.ndarray]:
    """학습용 환경 하나와 과제 환경에 같은 명령을 20번 주고, 팔의 각도를 돌려준다."""
    many = So101PickEnvironments(1, seed=1, thread_count=1, motors=TrainingMotors(motors))
    many.place_blocks(numpy.arange(1), numpy.array([[0.25, 0.0]]), numpy.zeros(1))
    single = So101TableEnvironment(build_the_model_of_the_environment(), motors=motors)
    single.reset(options={"position_number": 3})
    single.data.qpos[:] = many.states[0, 1 : 1 + many.model.nq]
    targets = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
    action = numpy.array([[0.8, 1.0, -0.6, -0.4, 0.5, 0.7]])
    for _ in range(20):
        many.step(action)
        targets = numpy.clip(
            targets + action[0] * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
            single.lowest_targets,
            single.highest_targets,
        )
        single.step(action_for_the_targets(tuple(targets), single.lowest_targets, single.highest_targets))
    return many.states[0, many.joint_position_columns], single.data.qpos[single.addresses_of_the_joint_positions]


def test_both_environments_move_the_same_with_same_motors() -> None:
    training_positions, task_positions = move_both(SOFT_MOTORS)
    numpy.testing.assert_allclose(training_positions, task_positions, rtol=0.0, atol=1e-5)
    robot_file_positions, _ = move_both(ROBOT_FILE_MOTORS)
    assert numpy.max(numpy.abs(robot_file_positions - training_positions)) > 0.05


def test_every_environment_gets_its_own_motors() -> None:
    motors = TrainingMotors(SOFT_MOTORS, spread=2.0, max_delay_physics_steps=8)
    environments = So101PickEnvironments(4, seed=1, thread_count=1, motors=motors)
    stiffnesses = {float(model.actuator("elbow_flex").gainprm[0]) for model in environments.models}
    assert len(stiffnesses) == 4
    before = environments.models[2].actuator("elbow_flex").gainprm[0]
    environments.start_again(numpy.array([2]))
    assert environments.models[2].actuator("elbow_flex").gainprm[0] != before
    assert {float(model.actuator("elbow_flex").gainprm[0]) for model in environments.models} != stiffnesses
