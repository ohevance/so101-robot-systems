"""보행 정책을 MuJoCo에서 실행하는 부분의 테스트.

정책의 입력(관측)과 출력(명령)의 순서가 Isaac Lab에서 학습할 때의 기록과 같은지 확인한다.
"""

import re

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from evaluate_walking_in_mujoco import (  # noqa: E402  위와 같은 이유다.
    DEFAULT_MODEL_CONDITION,
    make_evaluation_conditions,
)
from mujoco_walking_simulation import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    SimulationSettings,
    VelocityCommand,
    WalkingSimulation,
    load_policy,
    run_episode,
)
from plot_walking_evaluation import PANELS  # noqa: E402  위와 같은 이유다.
from walking_robots import (  # noqa: E402  위와 같은 이유다.
    UNITREE_G1,
    UNITREE_GO2,
    UNITREE_H1,
    WALKING_ROBOTS,
    WalkingRobot,
)

# 콘솔에 출력된 관절 표의 한 줄: 번호, 이름, 버티는 힘(강성), 움직임을 늦추는 힘(감쇠), 모터의 관성, 마찰, 각도 범위,
# 최대 속도, 최대 토크.
JOINT_TABLE_ROW = re.compile(
    r"^\|\s+(?P<number>\d+)\s+\|\s+(?P<name>\w+)\s+\|\s+(?P<stiffness>[\d.]+)\s+\|\s+(?P<damping>[\d.]+)\s+\|"
    r"[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s+(?P<strongest>[\d.]+)\s+\|$",
    re.MULTILINE,
)
BASE_OBSERVATION_SIZE = 12

needs_robot_models = pytest.mark.skipif(
    not UNITREE_GO2.scene_path.is_file(), reason="보행 로봇의 모델 파일을 내려받지 않은 PC"
)


def read_joint_rows_of_console_log(robot: WalkingRobot) -> list[re.Match[str]]:
    text = (robot.training_directory / "console.txt").read_text(encoding="utf-8", errors="replace")
    rows = {}
    for row in JOINT_TABLE_ROW.finditer(text):
        rows.setdefault(int(row["number"]), row)
    return [rows[number] for number in sorted(rows)]


@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_joint_order_matches_training(name: str) -> None:
    robot = WALKING_ROBOTS[name]
    rows = read_joint_rows_of_console_log(robot)
    assert tuple(row["name"] for row in rows) == robot.joint_names
    assert tuple(float(row["strongest"]) for row in rows) == robot.torque_limits


@pytest.mark.parametrize("robot", [UNITREE_H1, UNITREE_G1])
def test_actuator_gains_match_training(robot: WalkingRobot) -> None:
    # Go2의 모터 값은 Isaac Lab이 직접 계산하기 때문에 표에는 0으로 나온다. 실제 값(25와 0.5)은 params/env.yaml에 있다.
    rows = read_joint_rows_of_console_log(robot)
    assert tuple(float(row["stiffness"]) for row in rows) == robot.joint_stiffness
    assert tuple(float(row["damping"]) for row in rows) == robot.joint_damping


def test_command_turns_toward_target_heading() -> None:
    command = VelocityCommand(UNITREE_GO2, numpy.random.default_rng(0))
    command.is_standing = False
    command.target_heading_rad = 3.0
    forward_velocity, lateral_velocity, yaw_rate = command.compute_target_velocity(-3.0)
    # 3.0rad에서 -3.0rad로 돌 때는 π를 지나가는 쪽이 더 가깝다(0.28rad만 돌면 된다).
    assert yaw_rate == pytest.approx(0.5 * (6.0 - 2.0 * numpy.pi))
    assert abs(forward_velocity) <= 1.0
    assert abs(lateral_velocity) <= 1.0
    command.is_standing = True
    assert (command.compute_target_velocity(0.0) == 0.0).all()


@needs_robot_models
@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_observation_size_matches_policy_input(name: str) -> None:
    robot = WALKING_ROBOTS[name]
    simulation = WalkingSimulation(robot, SimulationSettings())
    simulation.reset(numpy.random.default_rng(0))
    zero_action = numpy.zeros(len(robot.joint_names), dtype=numpy.float32)
    observation = numpy.concatenate(simulation.make_observation_parts(numpy.zeros(3), zero_action)).astype(
        numpy.float32
    )
    assert len(observation) == BASE_OBSERVATION_SIZE + 3 * len(robot.joint_names)
    # 기본 자세에서는 관절이 기본 자세에서 벗어난 각도가 0이고, 몸통을 기준으로 본 중력 방향이 똑바로 아래(0, 0, -1)다.
    start = BASE_OBSERVATION_SIZE
    numpy.testing.assert_allclose(observation[start : start + len(robot.joint_names)], 0.0, atol=1e-6)
    numpy.testing.assert_allclose(observation[6:9], (0.0, 0.0, -1.0), atol=1e-6)
    action = load_policy(robot)(torch.from_numpy(observation[None]))
    assert action.shape == (1, len(robot.joint_names))


@needs_robot_models
def test_settings_are_applied_to_model() -> None:
    changed_model = WalkingSimulation(
        UNITREE_GO2,
        SimulationSettings(floor_friction=0.3, trunk_mass_scale=2.0, joint_damping=0.1),
    ).model
    default_model = WalkingSimulation(UNITREE_GO2, SimulationSettings()).model
    assert (changed_model.geom_friction[:, 0] == pytest.approx(0.3)) is True
    assert (changed_model.dof_damping[6:] == pytest.approx(0.1)) is True
    trunk_body_id = default_model.body("base").id
    assert changed_model.body_mass[trunk_body_id] == pytest.approx(2.0 * default_model.body_mass[trunk_body_id])
    # 모터는 학습할 때의 모터와 같다. 다리마다 3개씩, 모두 12개다.
    assert default_model.nu == len(UNITREE_GO2.joint_names)
    assert default_model.actuator_gainprm[0, 0] == UNITREE_GO2.joint_stiffness[0]


@needs_robot_models
def test_isaac_lab_policy_walks_in_mujoco() -> None:
    simulation = WalkingSimulation(UNITREE_H1, SimulationSettings())
    result = run_episode(simulation, load_policy(UNITREE_H1), seed=1)
    assert not result.has_fallen
    assert result.duration_s == pytest.approx(20.0)
    assert result.velocity_error_mps < 0.25


@needs_robot_models
def test_stiff_contact_uses_smaller_physics_timestep() -> None:
    default_simulation = WalkingSimulation(UNITREE_H1, SimulationSettings())
    stiff_simulation = WalkingSimulation(UNITREE_H1, SimulationSettings(uses_stiff_contact=True))
    assert (default_simulation.physics_steps_per_control_step, stiff_simulation.physics_steps_per_control_step) == (
        4,
        8,
    )
    assert (stiff_simulation.model.geom_solref[:, 0] < default_simulation.model.geom_solref[:, 0]).all()


def test_conditions_change_one_setting_at_a_time() -> None:
    h1_conditions, go2_conditions = (
        make_evaluation_conditions(UNITREE_H1.name),
        make_evaluation_conditions(UNITREE_GO2.name),
    )
    assert h1_conditions[DEFAULT_MODEL_CONDITION] == SimulationSettings()
    assert h1_conditions["push_1.0"] == SimulationSettings(uses_stiff_contact=True, push_velocity_mps=1.0)
    # Go2는 관절의 움직임을 늦추는 힘(감쇠)을 로봇을 만든 회사의 값으로 두고, 나머지 조건을 하나씩 바꾼다.
    assert go2_conditions["push_1.0"] == SimulationSettings(
        uses_stiff_contact=True, push_velocity_mps=1.0, joint_damping=0.1
    )


@needs_robot_models
@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_figure_uses_actual_foot_friction(name: str) -> None:
    """그래프에서 '조건을 바꾸지 않은 모델'의 점이 놓이는 위치는, 발이 바닥에서 실제로 받는 마찰 값이어야 한다."""
    robot = WALKING_ROBOTS[name]
    simulation = WalkingSimulation(robot, SimulationSettings(uses_stiff_contact=True))
    simulation.reset(numpy.random.default_rng(1))
    for _ in range(10):
        simulation.step(numpy.zeros(len(robot.joint_names)))
    contact_frictions = {
        round(float(contact.friction[0]), 3)
        for contact in simulation.data.contact
        if 0 in simulation.model.geom_bodyid[contact.geom]
    }
    (panel,) = [one_panel for one_panel in PANELS if one_panel.condition_prefix == "friction"]
    assert contact_frictions == {panel.find_default_position(name)}
