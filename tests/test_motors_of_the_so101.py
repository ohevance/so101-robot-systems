"""SO-101의 모터 값: 로봇 파일과 같은가, 모델에 들어가는가, 늦게 닿는 명령, 에피소드마다 바뀌는 모터."""

import dataclasses
from pathlib import Path

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from motors_of_the_so101 import (  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
    MOTORS_OF_THE_ROBOT_FILE,
    NAMES_OF_THE_VALUES,
    MotorsOfTheTraining,
    MotorValues,
    load_the_motors,
    move_with_a_delay,
    put_the_motors_into,
    save_the_motors,
    the_same_motor_six_times,
)
from so101_pick_environments import (  # noqa: E402  위와 같은 이유다.
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    So101PickEnvironments,
    build_the_model_of_the_pick_environments,
)
from so101_table_environment import (  # noqa: E402  위와 같은 이유다.
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    action_for_the_targets,
    build_the_model_of_the_environment,
)
from so101_table_scene import FILE_OF_THE_SO101_MODEL, NAMES_OF_THE_ARM_JOINTS  # noqa: E402  위와 같은 이유다.

pytestmark = pytest.mark.skipif(not FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")

SOFT_MOTORS = the_same_motor_six_times(
    stiffness=16.0,
    damping_of_the_controller=0.5,
    damping_of_the_joint=0.8,
    friction=0.2,
    inertia_of_the_rotor=0.025,
    physics_steps_of_the_delay=4,
)


def test_the_values_of_the_robot_file_are_the_ones_written_here() -> None:
    model = mujoco.MjModel.from_xml_path(str(FILE_OF_THE_SO101_MODEL))
    for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
        actuator = model.actuator(name)
        assert actuator.gainprm[0] == pytest.approx(MOTORS_OF_THE_ROBOT_FILE.stiffness[joint])
        assert actuator.biasprm[1] == pytest.approx(-MOTORS_OF_THE_ROBOT_FILE.stiffness[joint])
        assert actuator.biasprm[2] == pytest.approx(-MOTORS_OF_THE_ROBOT_FILE.damping_of_the_controller[joint])
        assert model.joint(name).damping[0] == pytest.approx(MOTORS_OF_THE_ROBOT_FILE.damping_of_the_joint[joint])
        assert model.joint(name).frictionloss[0] == pytest.approx(MOTORS_OF_THE_ROBOT_FILE.friction[joint])
        assert model.joint(name).armature[0] == pytest.approx(MOTORS_OF_THE_ROBOT_FILE.inertia_of_the_rotor[joint])


def test_the_stiffness_of_the_robot_file_is_the_calculated_one() -> None:
    torque_when_stalled = 30 * 9.8 / 100
    amperes_when_stalled = 2.7
    volts_per_radian = 16 * 180 / numpy.pi
    ohms_that_were_assumed = 1.0
    calculated = torque_when_stalled / amperes_when_stalled * volts_per_radian / ohms_that_were_assumed
    assert MOTORS_OF_THE_ROBOT_FILE.stiffness[0] == pytest.approx(calculated, abs=0.01)


def test_only_the_motors_change() -> None:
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


def test_wrong_numbers_are_refused() -> None:
    with pytest.raises(ValueError, match="stiffness"):
        dataclasses.replace(SOFT_MOTORS, stiffness=(16.0, 16.0))
    with pytest.raises(ValueError, match="friction"):
        dataclasses.replace(SOFT_MOTORS, friction=(-0.1,) * 6)
    with pytest.raises(ValueError, match="지연"):
        dataclasses.replace(SOFT_MOTORS, physics_steps_of_the_delay=-1)


def test_saved_motors_come_back(tmp_path: Path) -> None:
    save_the_motors(SOFT_MOTORS, tmp_path / "motors.json", {"found_in": "a test"})
    assert load_the_motors(tmp_path / "motors.json") == SOFT_MOTORS


def arm_at_the_start(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    for joint, name in enumerate(NAMES_OF_THE_ARM_JOINTS):
        data.joint(name).qpos[0] = START_POSE_OF_THE_ARM_IN_RADIANS[joint]
        data.actuator(name).ctrl[0] = START_POSE_OF_THE_ARM_IN_RADIANS[joint]
    return data


def test_a_command_reaches_the_motors_late() -> None:
    model = build_the_model_of_the_environment()
    actuators = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
    targets = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS) + 0.2
    late = arm_at_the_start(model)
    move_with_a_delay(model, late, actuators, targets, physics_steps_of_the_delay=3, number_of_physics_steps=10)
    by_hand = arm_at_the_start(model)
    for step in range(10):
        if step == 3:
            by_hand.ctrl[actuators] = targets
        mujoco.mj_step(model, by_hand)
    numpy.testing.assert_array_equal(late.qpos, by_hand.qpos)
    with pytest.raises(ValueError, match="지연"):
        move_with_a_delay(model, late, actuators, targets, physics_steps_of_the_delay=10, number_of_physics_steps=10)


def test_random_motors_stay_within_the_spread() -> None:
    motors = MotorsOfTheTraining(SOFT_MOTORS, spread=2.0, longest_delay_in_physics_steps=8)
    random_numbers = numpy.random.default_rng(0)
    drawn = [motors.random_motors(random_numbers) for _ in range(300)]
    for name in NAMES_OF_THE_VALUES:
        shares = numpy.array([getattr(one, name) for one in drawn]) / numpy.asarray(getattr(SOFT_MOTORS, name))
        assert shares.min() >= 0.5
        assert shares.max() <= 2.0
        assert numpy.median(shares) == pytest.approx(1.0, abs=0.1)
    delays = {one.physics_steps_of_the_delay for one in drawn}
    assert delays == set(range(9))
    with pytest.raises(ValueError, match="폭"):
        MotorsOfTheTraining(SOFT_MOTORS, spread=0.5)


def test_leaving_out_the_looks_does_not_change_the_physics() -> None:
    whole = build_the_model_of_the_pick_environments()
    small = build_the_model_of_the_pick_environments(without_the_looks=True)
    assert small.nbuffer < whole.nbuffer / 10
    states = []
    for model in (whole, small):
        data = arm_at_the_start(model)
        data.ctrl[:] = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS) + 0.3
        mujoco.mj_step(model, data, nstep=60)
        states.append(data.qpos.copy())
    numpy.testing.assert_allclose(states[0], states[1], rtol=0.0, atol=1e-9)


def move_both(motors: MotorValues) -> tuple[numpy.ndarray, numpy.ndarray]:
    """학습용 환경 한 벌과 과제 환경에 같은 행동을 스무 번 주고, 팔의 각도를 돌려준다."""
    many = So101PickEnvironments(1, seed=1, number_of_threads=1, motors=MotorsOfTheTraining(motors))
    many.put_the_blocks(numpy.arange(1), numpy.array([[0.25, 0.0]]), numpy.zeros(1))
    single = So101TableEnvironment(build_the_model_of_the_environment(), motors=motors)
    single.reset(options={"place_of_the_block": 3})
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
    return many.states[0, many.columns_of_the_angles], single.data.qpos[single.addresses_of_the_joint_positions]


def test_both_environments_move_the_same_with_the_same_motors() -> None:
    in_the_training, in_the_task = move_both(SOFT_MOTORS)
    numpy.testing.assert_allclose(in_the_training, in_the_task, rtol=0.0, atol=1e-5)
    with_the_robot_file, _ = move_both(MOTORS_OF_THE_ROBOT_FILE)
    assert numpy.max(numpy.abs(with_the_robot_file - in_the_training)) > 0.05


def test_every_environment_gets_its_own_motors() -> None:
    motors = MotorsOfTheTraining(SOFT_MOTORS, spread=2.0, longest_delay_in_physics_steps=8)
    environments = So101PickEnvironments(4, seed=1, number_of_threads=1, motors=motors)
    stiffnesses = {float(model.actuator("elbow_flex").gainprm[0]) for model in environments.models}
    assert len(stiffnesses) == 4
    before = environments.models[2].actuator("elbow_flex").gainprm[0]
    environments.start_again(numpy.array([2]))
    assert environments.models[2].actuator("elbow_flex").gainprm[0] != before
    assert {float(model.actuator("elbow_flex").gainprm[0]) for model in environments.models} != stiffnesses
