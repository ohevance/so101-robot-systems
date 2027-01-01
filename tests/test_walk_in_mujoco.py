"""보행 정책을 MuJoCo로 옮기는 부분을 확인한다. 정책이 보고 내는 것의 차례는 학습의 기록과 같아야 한다."""

import re

import pytest

numpy = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from draw_the_walk_in_mujoco import PANELS  # noqa: E402  위와 같은 이유다.
from try_the_walk_in_mujoco import AS_IT_IS, conditions_of  # noqa: E402  위와 같은 이유다.
from walk_in_mujoco import (  # noqa: E402  위의 것이 없으면 건너뛴다.
    CommandToWalk,
    RobotInMujoco,
    ThingsThatAreChanged,
    load_the_policy_of,
    walk_once,
)
from walking_robots import (  # noqa: E402  위와 같은 이유다.
    UNITREE_G1,
    UNITREE_GO2,
    UNITREE_H1,
    WALKING_ROBOTS,
    WalkingRobot,
)

# 콘솔의 관절 표의 한 줄: 번호, 이름, 버티는 힘, 늦추는 힘, 모터의 관성, 마찰, 각도의 범위, 빠르기, 가장 큰 힘.
ROW_OF_A_JOINT = re.compile(
    r"^\|\s+(?P<number>\d+)\s+\|\s+(?P<name>\w+)\s+\|\s+(?P<stiffness>[\d.]+)\s+\|\s+(?P<damping>[\d.]+)\s+\|"
    r"[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s+(?P<strongest>[\d.]+)\s+\|$",
    re.MULTILINE,
)
NUMBERS_SEEN_BEFORE_THE_JOINTS = 12

needs_the_robots = pytest.mark.skipif(
    not UNITREE_GO2.file_of_the_scene.is_file(), reason="걷는 로봇의 모델을 받지 않은 PC"
)


def joints_in_the_console(robot: WalkingRobot) -> list[re.Match[str]]:
    text = (robot.folder_of_the_training / "console.txt").read_text(encoding="utf-8", errors="replace")
    rows = {}
    for row in ROW_OF_A_JOINT.finditer(text):
        rows.setdefault(int(row["number"]), row)
    return [rows[number] for number in sorted(rows)]


@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_the_joints_are_in_the_order_of_the_training(name: str) -> None:
    robot = WALKING_ROBOTS[name]
    rows = joints_in_the_console(robot)
    assert tuple(row["name"] for row in rows) == robot.joints
    assert tuple(float(row["strongest"]) for row in rows) == robot.strongest_torques


@pytest.mark.parametrize("robot", [UNITREE_H1, UNITREE_G1])
def test_the_motors_are_those_of_the_training(robot: WalkingRobot) -> None:
    # Go2의 모터는 Isaac Lab이 스스로 셈해서 표에 0으로 찍힌다. 그 값(25와 0.5)은 params/env.yaml에 있다.
    rows = joints_in_the_console(robot)
    assert tuple(float(row["stiffness"]) for row in rows) == robot.stiffness
    assert tuple(float(row["damping"]) for row in rows) == robot.damping


def test_the_command_turns_toward_the_heading() -> None:
    command = CommandToWalk(UNITREE_GO2, numpy.random.default_rng(0))
    command.is_standing_still = False
    command.heading = 3.0
    forward, sideways, turning = command.seen_from(-3.0)
    # 3.0rad에서 -3.0rad로는 뒤로 돌아가는 쪽이 가깝다(0.28rad).
    assert turning == pytest.approx(0.5 * (6.0 - 2.0 * numpy.pi))
    assert abs(forward) <= 1.0
    assert abs(sideways) <= 1.0
    command.is_standing_still = True
    assert (command.seen_from(0.0) == 0.0).all()


@needs_the_robots
@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_the_policy_sees_as_many_numbers_as_it_learned_with(name: str) -> None:
    robot = WALKING_ROBOTS[name]
    body = RobotInMujoco(robot, ThingsThatAreChanged())
    body.stand_up(numpy.random.default_rng(0))
    nothing = numpy.zeros(len(robot.joints), dtype=numpy.float32)
    seen = numpy.concatenate(body.what_the_policy_sees(numpy.zeros(3), nothing)).astype(numpy.float32)
    assert len(seen) == NUMBERS_SEEN_BEFORE_THE_JOINTS + 3 * len(robot.joints)
    # 시작 자세에서는 관절이 시작 자세에서 벗어난 만큼이 0이고, 아래쪽은 몸통에서도 아래쪽이다.
    first = NUMBERS_SEEN_BEFORE_THE_JOINTS
    numpy.testing.assert_allclose(seen[first : first + len(robot.joints)], 0.0, atol=1e-6)
    numpy.testing.assert_allclose(seen[6:9], (0.0, 0.0, -1.0), atol=1e-6)
    action = load_the_policy_of(robot)(torch.from_numpy(seen[None]))
    assert action.shape == (1, len(robot.joints))


@needs_the_robots
def test_the_changes_reach_the_model() -> None:
    changed = RobotInMujoco(
        UNITREE_GO2,
        ThingsThatAreChanged(friction_of_the_floor=0.3, times_heavier_trunk=2.0, damping_of_the_joints=0.1),
    ).model
    before = RobotInMujoco(UNITREE_GO2, ThingsThatAreChanged()).model
    assert (changed.geom_friction[:, 0] == pytest.approx(0.3)) is True
    assert (changed.dof_damping[6:] == pytest.approx(0.1)) is True
    trunk = before.body("base").id
    assert changed.body_mass[trunk] == pytest.approx(2.0 * before.body_mass[trunk])
    # 모터는 배울 때의 것이고, 다리마다 셋씩 모두 열둘이다.
    assert before.nu == len(UNITREE_GO2.joints)
    assert before.actuator_gainprm[0, 0] == UNITREE_GO2.stiffness[0]


@needs_the_robots
def test_a_humanoid_that_learned_in_another_simulator_walks_here() -> None:
    body = RobotInMujoco(UNITREE_H1, ThingsThatAreChanged())
    end = walk_once(body, load_the_policy_of(UNITREE_H1), seed=1)
    assert not end.has_fallen
    assert end.seconds == pytest.approx(20.0)
    assert end.miss_of_the_speed < 0.25


@needs_the_robots
def test_a_firm_floor_is_calculated_in_finer_steps() -> None:
    as_it_is = RobotInMujoco(UNITREE_H1, ThingsThatAreChanged())
    firm = RobotInMujoco(UNITREE_H1, ThingsThatAreChanged(has_a_firm_floor=True))
    assert (as_it_is.physics_steps_of_a_control_step, firm.physics_steps_of_a_control_step) == (4, 8)
    assert (firm.model.geom_solref[:, 0] < as_it_is.model.geom_solref[:, 0]).all()


def test_only_one_thing_is_changed_at_a_time() -> None:
    of_h1, of_go2 = conditions_of(UNITREE_H1.name), conditions_of(UNITREE_GO2.name)
    assert of_h1[AS_IT_IS] == ThingsThatAreChanged()
    assert of_h1["push_1.0"] == ThingsThatAreChanged(has_a_firm_floor=True, speed_of_a_push=1.0)
    # Go2는 관절의 움직임을 늦추는 힘을 만든 회사의 값으로 두고 나머지를 바꾼다.
    assert of_go2["push_1.0"] == ThingsThatAreChanged(
        has_a_firm_floor=True, speed_of_a_push=1.0, damping_of_the_joints=0.1
    )


@needs_the_robots
@pytest.mark.parametrize("name", list(WALKING_ROBOTS))
def test_the_picture_knows_the_friction_of_the_model(name: str) -> None:
    """그림에서 '바꾸지 않은 모델'이 놓이는 자리는, 발이 바닥에서 실제로 받는 마찰이어야 한다."""
    robot = WALKING_ROBOTS[name]
    body = RobotInMujoco(robot, ThingsThatAreChanged(has_a_firm_floor=True))
    body.stand_up(numpy.random.default_rng(1))
    for _ in range(10):
        body.move(numpy.zeros(len(robot.joints)))
    frictions = {
        round(float(contact.friction[0]), 3)
        for contact in body.data.contact
        if 0 in body.model.geom_bodyid[contact.geom]
    }
    (panel,) = [one for one in PANELS if one.prefix == "friction"]
    assert frictions == {panel.place_without_the_change(name)}
