"""실제 팔로 옮길 팔 뻗기: 실제 팔처럼 잰 관측, 에피소드마다 바뀌는 모터, 세 팔에서의 시험."""

import dataclasses
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("matplotlib")

import so101_reach_environment as reach  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
import try_the_reach_policies_on_three_arms as trying  # noqa: E402  위와 같은 이유다.
from bars_of_the_arms import GroupOfBars, draw_the_bars  # noqa: E402  위와 같은 이유다.
from motors_of_the_so101 import (  # noqa: E402  위와 같은 이유다.
    MOTORS_OF_THE_ROBOT_FILE,
    RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR,
    MotorsOfTheTraining,
    facts_about_the_motors,
    motors_that_the_policy_learned_with,
    the_same_motor_six_times,
)
from so101_reach_policy import (  # noqa: E402  위와 같은 이유다.
    environment_for_the_policy_of,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND  # noqa: E402  위와 같은 이유다.

MOTORS_OF_THE_RECORDS = the_same_motor_six_times(16.0, 0.5, 0.8, 0.2, 0.025, 4)
MEASURED = dataclasses.replace(reach.DEFAULT_TASK, joints_are_measured_as_on_the_real_arm=True)
SEED_OF_THE_TEST = 5
STEPS_OF_THE_TEST = 40
SMALLEST_DIFFERENCE = 1e-6
ONE_MILLIMETER = 0.001
NUMBER_OF_THE_JOINTS = reach.NUMBER_OF_REACHING_JOINTS
FIRST_VALUE_OF_THE_VECTOR_TO_THE_TARGET = 3 * NUMBER_OF_THE_JOINTS + scene.NUMBER_OF_POSITION_VALUES

needs_the_model = pytest.mark.skipif(not scene.FILE_OF_THE_SO101_MODEL.is_file(), reason="SO-101 모델을 받지 않은 PC")


def environment_with(
    settings: reach.SettingsOfTheReachTask, motors: MotorsOfTheTraining | None = None
) -> reach.So101ReachEnvironment:
    return reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment(), None, settings, motors)


def random_actions() -> numpy.ndarray:
    random_numbers = numpy.random.default_rng(SEED_OF_THE_TEST)
    return random_numbers.uniform(-1.0, 1.0, (STEPS_OF_THE_TEST, NUMBER_OF_THE_JOINTS))


@needs_the_model
def test_measured_angles_are_whole_ticks_and_speeds_are_differences_of_them() -> None:
    environment = environment_with(MEASURED, MotorsOfTheTraining(MOTORS_OF_THE_RECORDS))
    before, _ = environment.reset(seed=SEED_OF_THE_TEST)
    assert numpy.all(before[NUMBER_OF_THE_JOINTS : 2 * NUMBER_OF_THE_JOINTS] == 0.0)
    for action in random_actions():
        after, *_ = environment.step(action)
        angles = after[:NUMBER_OF_THE_JOINTS]
        ticks = angles / RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR
        assert ticks == pytest.approx(numpy.round(ticks), abs=1e-3)
        exact_angles = environment.data.qpos[environment.addresses_of_the_joint_positions]
        largest_error = float(numpy.abs(angles - exact_angles).max())
        assert largest_error <= RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR / 2 + SMALLEST_DIFFERENCE
        speeds = after[NUMBER_OF_THE_JOINTS : 2 * NUMBER_OF_THE_JOINTS]
        expected_speeds = (angles - before[:NUMBER_OF_THE_JOINTS]) * CONTROL_STEPS_PER_SECOND
        assert speeds == pytest.approx(expected_speeds, abs=1e-4)
        before = after


@needs_the_model
def test_the_measured_position_of_the_gripper_is_near_the_exact_one() -> None:
    environment = environment_with(MEASURED, MotorsOfTheTraining(MOTORS_OF_THE_RECORDS))
    environment.reset(seed=SEED_OF_THE_TEST)
    differences = []
    for action in random_actions():
        observation, *_ = environment.step(action)
        first = FIRST_VALUE_OF_THE_VECTOR_TO_THE_TARGET
        vector = observation[first : first + scene.NUMBER_OF_POSITION_VALUES]
        measured_position = environment.position_of_the_current_target() - vector
        exact_position = environment.data.site(reach.NAME_OF_THE_GRIPPER_SITE).xpos
        differences.append(float(numpy.linalg.norm(measured_position - exact_position)))
    # 각도를 센서의 한 칸(0.088도)으로 반올림해 생기는 차이다. 손끝에서는 1mm가 되지 않는다.
    assert 0.0 < max(differences) < ONE_MILLIMETER


@needs_the_model
def test_measuring_changes_what_is_observed_and_not_how_the_arm_moves() -> None:
    motors = MotorsOfTheTraining(MOTORS_OF_THE_RECORDS)
    exact = environment_with(reach.DEFAULT_TASK, motors)
    measured = environment_with(MEASURED, motors)
    exact.reset(seed=SEED_OF_THE_TEST)
    measured.reset(seed=SEED_OF_THE_TEST)
    for action in random_actions():
        exact.step(action)
        measured.step(action)
    assert numpy.array_equal(exact.data.qpos, measured.data.qpos)


@needs_the_model
def test_random_motors_are_drawn_for_every_episode_in_the_same_order() -> None:
    varied = MotorsOfTheTraining(MOTORS_OF_THE_RECORDS, spread=2.0, longest_delay_in_physics_steps=8)
    drawn = []
    for _ in range(2):
        environment = environment_with(reach.DEFAULT_TASK, varied)
        environment.reset(seed=SEED_OF_THE_TEST)
        of_this_environment = []
        for targets in targets_of_the_evaluation(3):
            environment.reset(options={reach.KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
            of_this_environment.append(float(environment.model.actuator(0).gainprm[0]))
        drawn.append(of_this_environment)
    assert drawn[0] == drawn[1]
    assert len(set(drawn[0])) == 3
    assert min(drawn[0]) >= MOTORS_OF_THE_RECORDS.stiffness[0] / 2.0
    assert max(drawn[0]) <= MOTORS_OF_THE_RECORDS.stiffness[0] * 2.0


def test_the_motors_of_the_training_come_back_from_the_facts() -> None:
    motors = MotorsOfTheTraining(MOTORS_OF_THE_RECORDS, spread=2.0, longest_delay_in_physics_steps=8)
    facts = facts_about_the_motors(motors)
    assert motors_that_the_policy_learned_with(facts) == MotorsOfTheTraining(MOTORS_OF_THE_RECORDS)
    assert motors_that_the_policy_learned_with({}).center == MOTORS_OF_THE_ROBOT_FILE


@needs_the_model
def test_a_policy_runs_on_the_arm_it_learned_with() -> None:
    facts = facts_about_the_motors(MotorsOfTheTraining(MOTORS_OF_THE_RECORDS, 2.0, 8))
    environment = environment_for_the_policy_of(facts | {"task": dataclasses.asdict(MEASURED)})
    assert environment.model.actuator(0).gainprm[0] == pytest.approx(MOTORS_OF_THE_RECORDS.stiffness[0])
    assert environment.settings.joints_are_measured_as_on_the_real_arm


@needs_the_model
def test_the_three_arms_of_the_trial() -> None:
    facts = {"task": dataclasses.asdict(MEASURED)}
    robot_file = trying.environment_of_the_arm(trying.ARM_OF_THE_ROBOT_FILE, facts, MOTORS_OF_THE_RECORDS)
    records = trying.environment_of_the_arm(trying.ARM_OF_THE_RECORDS, {}, MOTORS_OF_THE_RECORDS)
    varied = trying.environment_of_the_arm(trying.ARM_OF_EACH_TRIAL, {}, MOTORS_OF_THE_RECORDS)
    assert robot_file.model.actuator(0).gainprm[0] == pytest.approx(MOTORS_OF_THE_ROBOT_FILE.stiffness[0])
    assert not robot_file.settings.joints_are_measured_as_on_the_real_arm
    assert records.model.actuator(0).gainprm[0] == pytest.approx(MOTORS_OF_THE_RECORDS.stiffness[0])
    assert records.settings.joints_are_measured_as_on_the_real_arm
    assert varied.motors.are_random()
    assert varied.settings.joints_are_measured_as_on_the_real_arm


def test_how_a_policy_was_trained_is_read_from_its_facts() -> None:
    of_the_records = facts_about_the_motors(MotorsOfTheTraining(MOTORS_OF_THE_RECORDS))
    shaken = facts_about_the_motors(MotorsOfTheTraining(MOTORS_OF_THE_RECORDS, 2.0, 8))
    measured = {"task": {"joints_are_measured_as_on_the_real_arm": True}}
    assert trying.condition_of_a_reach_policy({}) == trying.TRAINED_ON_THE_ROBOT_FILE
    assert trying.condition_of_a_reach_policy(of_the_records) == trying.TRAINED_ON_THE_RECORDS
    assert trying.condition_of_a_reach_policy(shaken) == trying.TRAINED_ON_THE_RECORDS_SHAKEN
    assert trying.condition_of_a_reach_policy(shaken | measured) == trying.TRAINED_ON_MEASURED_VALUES


def work_with(share_of_the_targets: float, arm: str, name: str = "policies/seed_1") -> trying.ResultOfTheWork:
    """목표 100개 가운데 앞의 몇 개는 0.5cm, 나머지는 3cm를 남긴 결과. 책상에는 하나만 닿았다."""
    targets = []
    for number in range(100):
        distance = 0.03
        if number < share_of_the_targets * 100:
            distance = 0.005
        targets.append(
            {"distance_at_the_end": distance, "largest_speed_in_the_last_second": 0.2, "steps_on_the_desk": 0}
        )
    targets[0]["steps_on_the_desk"] = 3
    targets[1]["largest_speed_in_the_last_second"] = 1.5
    return trying.ResultOfTheWork(trying.TRAINED_ON_THE_ROBOT_FILE, name, arm, targets)


def test_a_policy_passes_when_ninety_five_percent_of_the_targets_are_reached() -> None:
    good = trying.row_of(work_with(0.95, trying.ARM_OF_THE_RECORDS))
    bad = trying.row_of(work_with(0.94, trying.ARM_OF_THE_RECORDS))
    assert good.passes
    assert not bad.passes
    assert good.mean_error == pytest.approx(0.95 * 0.5 + 0.05 * 3.0)
    assert good.targets_that_touched_the_desk == 1
    assert good.targets_that_still_moved == 1
    assert trying.name_of_the_policy(Path("policies") / "records" / "seed_1") == "records/seed_1"


def test_the_judgment_names_the_ways_that_were_tried(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for number, share in enumerate((0.99, 0.97, 0.50)):
        for arm in trying.ARMS:
            rows.append(trying.row_of(work_with(share, arm, f"policies/seed_{number}")))
    trying.say_the_judgment(rows)
    screen = capsys.readouterr().out
    assert "로봇 파일의 팔로 배움" in screen
    assert "통과 2 / 3 → 됨" in screen
    assert "기록의 팔로 배움" not in screen


def test_the_picture_of_the_bars_is_written(tmp_path: Path) -> None:
    path = tmp_path / "bars.png"
    groups = [GroupOfBars("one", "#2a78d6", [[90.0, 95.0], [], [50.0]]), GroupOfBars("two", "#1baf7a", [[], [], []])]
    draw_the_bars(groups, "success (%)", 95.0, path)
    assert path.stat().st_size > 0
