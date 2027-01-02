"""실제 팔에서 쓸 팔 뻗기의 테스트: 실제 팔처럼 측정한 관측, 에피소드마다 바뀌는 모터, 팔 3가지에서의 평가."""

import dataclasses
from pathlib import Path

import pytest

numpy = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("matplotlib")

import evaluate_reach_policies_on_three_arms as trying  # noqa: E402  위와 같은 이유다.
import so101_reach_environment as reach  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import so101_table_scene as scene  # noqa: E402  위와 같은 이유다.
from draw_arm_comparison_bars import BarGroup, draw_bars  # noqa: E402  위와 같은 이유다.
from motors_of_the_so101 import (  # noqa: E402  위와 같은 이유다.
    RADIANS_PER_TICK,
    ROBOT_FILE_MOTORS,
    TrainingMotors,
    get_policy_training_motors,
    make_motor_facts,
    repeat_for_six_motors,
)
from so101_reach_policy import (  # noqa: E402  위와 같은 이유다.
    environment_for_the_policy_of,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND  # noqa: E402  위와 같은 이유다.

RECORD_MOTORS = repeat_for_six_motors(16.0, 0.5, 0.8, 0.2, 0.025, 4)
MEASURED = dataclasses.replace(reach.DEFAULT_TASK, is_joint_measurement_realistic=True)
TEST_SEED = 5
TEST_STEPS = 40
MIN_DIFFERENCE = 1e-6
ONE_MILLIMETER = 0.001
JOINT_COUNT = reach.REACHING_JOINT_COUNT
TARGET_VECTOR_START = 3 * JOINT_COUNT + scene.NUMBER_OF_POSITION_VALUES

requires_model = pytest.mark.skipif(not scene.SO101_MODEL_FILE.is_file(), reason="SO-101 모델을 받지 않은 PC")


def make_environment(
    settings: reach.ReachTaskSettings, motors: TrainingMotors | None = None
) -> reach.So101ReachEnvironment:
    return reach.So101ReachEnvironment(reach.build_the_model_of_the_reach_environment(), None, settings, motors)


def make_random_actions() -> numpy.ndarray:
    random_generator = numpy.random.default_rng(TEST_SEED)
    return random_generator.uniform(-1.0, 1.0, (TEST_STEPS, JOINT_COUNT))


@requires_model
def test_measured_positions_are_whole_ticks_and_speeds_are_their_differences() -> None:
    environment = make_environment(MEASURED, TrainingMotors(RECORD_MOTORS))
    before, _ = environment.reset(seed=TEST_SEED)
    assert numpy.all(before[JOINT_COUNT : 2 * JOINT_COUNT] == 0.0)
    for action in make_random_actions():
        after, *_ = environment.step(action)
        angles = after[:JOINT_COUNT]
        ticks = angles / RADIANS_PER_TICK
        assert ticks == pytest.approx(numpy.round(ticks), abs=1e-3)
        exact_angles = environment.data.qpos[environment.addresses_of_the_joint_positions]
        max_error = float(numpy.abs(angles - exact_angles).max())
        assert max_error <= RADIANS_PER_TICK / 2 + MIN_DIFFERENCE
        speeds = after[JOINT_COUNT : 2 * JOINT_COUNT]
        expected_speeds = (angles - before[:JOINT_COUNT]) * CONTROL_STEPS_PER_SECOND
        assert speeds == pytest.approx(expected_speeds, abs=1e-4)
        before = after


@requires_model
def test_measured_gripper_position_is_near_exact_position() -> None:
    environment = make_environment(MEASURED, TrainingMotors(RECORD_MOTORS))
    environment.reset(seed=TEST_SEED)
    differences = []
    for action in make_random_actions():
        observation, *_ = environment.step(action)
        first = TARGET_VECTOR_START
        vector = observation[first : first + scene.NUMBER_OF_POSITION_VALUES]
        measured_position = environment.get_target_position() - vector
        exact_position = environment.data.site(reach.NAME_OF_THE_GRIPPER_SITE).xpos
        differences.append(float(numpy.linalg.norm(measured_position - exact_position)))
    # 각도를 센서의 최소 단위(0.088도)으로 반올림해 생기는 차이다. 손끝에서는 1mm가 되지 않는다.
    assert 0.0 < max(differences) < ONE_MILLIMETER


@requires_model
def test_measurement_changes_observation_but_not_motion() -> None:
    motors = TrainingMotors(RECORD_MOTORS)
    exact = make_environment(reach.DEFAULT_TASK, motors)
    measured = make_environment(MEASURED, motors)
    exact.reset(seed=TEST_SEED)
    measured.reset(seed=TEST_SEED)
    for action in make_random_actions():
        exact.step(action)
        measured.step(action)
    assert numpy.array_equal(exact.data.qpos, measured.data.qpos)


@requires_model
def test_random_motors_follow_the_same_order_for_same_seed() -> None:
    randomized = TrainingMotors(RECORD_MOTORS, spread=2.0, max_delay_physics_steps=8)
    drawn = []
    for _ in range(2):
        environment = make_environment(reach.DEFAULT_TASK, randomized)
        environment.reset(seed=TEST_SEED)
        environment_motors = []
        for targets in targets_of_the_evaluation(3):
            environment.reset(options={reach.TARGETS_OPTION_KEY: targets})
            environment_motors.append(float(environment.model.actuator(0).gainprm[0]))
        drawn.append(environment_motors)
    assert drawn[0] == drawn[1]
    assert len(set(drawn[0])) == 3
    assert min(drawn[0]) >= RECORD_MOTORS.stiffness[0] / 2.0
    assert max(drawn[0]) <= RECORD_MOTORS.stiffness[0] * 2.0


def test_training_motors_are_restored_from_facts() -> None:
    motors = TrainingMotors(RECORD_MOTORS, spread=2.0, max_delay_physics_steps=8)
    metadata = make_motor_facts(motors)
    assert get_policy_training_motors(metadata) == TrainingMotors(RECORD_MOTORS)
    assert get_policy_training_motors({}).center == ROBOT_FILE_MOTORS


@requires_model
def test_policy_runs_on_its_training_arm() -> None:
    metadata = make_motor_facts(TrainingMotors(RECORD_MOTORS, 2.0, 8))
    environment = environment_for_the_policy_of(metadata | {"task": dataclasses.asdict(MEASURED)})
    assert environment.model.actuator(0).gainprm[0] == pytest.approx(RECORD_MOTORS.stiffness[0])
    assert environment.settings.is_joint_measurement_realistic


@requires_model
def test_evaluation_uses_three_arms() -> None:
    metadata = {"task": dataclasses.asdict(MEASURED)}
    robot_file = trying.make_arm_environment(trying.ROBOT_FILE_ARM, metadata, RECORD_MOTORS)
    records = trying.make_arm_environment(trying.RECORDS_ARM, {}, RECORD_MOTORS)
    randomized = trying.make_arm_environment(trying.RANDOMIZED_ARM, {}, RECORD_MOTORS)
    assert robot_file.model.actuator(0).gainprm[0] == pytest.approx(ROBOT_FILE_MOTORS.stiffness[0])
    assert not robot_file.settings.is_joint_measurement_realistic
    assert records.model.actuator(0).gainprm[0] == pytest.approx(RECORD_MOTORS.stiffness[0])
    assert records.settings.is_joint_measurement_realistic
    assert randomized.motors.are_random()
    assert randomized.settings.is_joint_measurement_realistic


def test_training_condition_is_read_from_policy_facts() -> None:
    records_motors = make_motor_facts(TrainingMotors(RECORD_MOTORS))
    shaken = make_motor_facts(TrainingMotors(RECORD_MOTORS, 2.0, 8))
    measured = {"task": {"is_joint_measurement_realistic": True}}
    assert trying.get_reach_training_condition({}) == trying.TRAINED_ON_ROBOT_FILE
    assert trying.get_reach_training_condition(records_motors) == trying.TRAINED_ON_RECORDS
    assert trying.get_reach_training_condition(shaken) == trying.TRAINED_ON_RANDOMIZED_RECORDS
    assert trying.get_reach_training_condition(shaken | measured) == trying.TRAINED_ON_MEASURED_VALUES


def make_task(target_success_rate: float, arm: str, name: str = "policies/seed_1") -> trying.TaskResult:
    """목표 100개 가운데 앞의 몇 개는 0.5cm, 나머지는 3cm가 남은 결과. 책상에는 하나만 닿았다."""
    targets = []
    for index in range(100):
        distance = 0.03
        if index < target_success_rate * 100:
            distance = 0.005
        targets.append(
            {"final_distance_m": distance, "last_second_max_joint_speed_radps": 0.2, "desk_contact_steps": 0}
        )
    targets[0]["desk_contact_steps"] = 3
    targets[1]["last_second_max_joint_speed_radps"] = 1.5
    return trying.TaskResult(trying.TRAINED_ON_ROBOT_FILE, name, arm, targets)


def test_policy_passes_at_ninety_five_percent_success() -> None:
    good = trying.make_row(make_task(0.95, trying.RECORDS_ARM))
    bad = trying.make_row(make_task(0.94, trying.RECORDS_ARM))
    assert good.is_passing
    assert not bad.is_passing
    assert good.mean_error_cm == pytest.approx(0.95 * 0.5 + 0.05 * 3.0)
    assert good.desk_contact_target_count == 1
    assert good.moving_target_count == 1
    assert trying.make_policy_name(Path("policies") / "records" / "seed_1") == "records/seed_1"


def test_verdict_names_tested_conditions(capsys: pytest.CaptureFixture[str]) -> None:
    rows = []
    for index, fraction in enumerate((0.99, 0.97, 0.50)):
        for arm in trying.ARMS:
            rows.append(trying.make_row(make_task(fraction, arm, f"policies/seed_{index}")))
    trying.print_verdict(rows)
    screen = capsys.readouterr().out
    assert "로봇 모델의 팔로 학습" in screen
    assert "통과한 정책 2 / 3 → 통과" in screen
    assert "기록에 맞춘 팔로 학습" not in screen


def test_bar_figure_is_saved(tmp_path: Path) -> None:
    path = tmp_path / "bars.png"
    groups = [BarGroup("one", "#2a78d6", [[90.0, 95.0], [], [50.0]]), BarGroup("two", "#1baf7a", [[], [], []])]
    draw_bars(groups, "success (%)", 95.0, path)
    assert path.stat().st_size > 0
