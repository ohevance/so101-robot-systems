"""실제 팔의 기록에서 모터의 값을 찾는다(시스템 식별, System ID).

기록된 명령을 시뮬레이션의 팔에 그대로 주고, 시뮬레이션의 각도와 실제 각도의 차이가 가장 작아지는 모터의 값을 찾는다.
기록 49개를 번갈아 둘로 나눠, 한쪽으로 값을 찾고 다른 쪽으로 확인한다.

합격 기준(측정하기 전에 정했다. 확인하는 쪽의 기록으로 판단한다)
  1. 팔 관절 5개의 각도 오차(RMS)가 로봇 모델의 모터 값을 쓸 때의 절반 이하다.
  2. 손끝의 위치 오차(RMS)가 1.0cm 이하다.

순서:
  1. 로봇 모델의 모터 값으로 기록을 재생해 오차를 측정한다. 다른 로봇 모델 3개에 적힌 값으로도 측정한다.
  2. 지연을 0ms에서 27ms까지 바꿔 가며, 모터 6개의 값이 모두 같다고 보고 값 5가지를 찾는다. 오차가 가장 작은 지연을
     쓴다. 오차의 차이가 각도 센서의 반올림 오차보다 작으면 이 기록으로는 지연을 정할 수 없는 것이므로, 가운데 지연을
     쓴다.
  3. 어떤 값을 관절마다 따로 찾을지 3가지로 바꿔 가며 찾는다. 실제로 쓰는 것은 '모터는 같고 마찰만 관절마다 다름'이다.
     모터 6개는 같은 제품이고 설정도 같다. 마찰은 관절마다 걸린 무게와 조립 상태가 다르다.
  4. 버티는 힘(강성)을 정해 두고 나머지를 찾아, 오차가 가장 작은 값이 하나뿐인지 확인한다.
  5. 멈춰 있을 때 처진 각도와 중력의 토크로 버티는 힘(강성)을 따로 계산해 비교한다.
  6. 확인하는 쪽의 기록으로도 같은 방법으로 값을 찾아 저장한다. 학습한 정책을 평가할 때 쓴다.

실행: python identify_so101_motors.py --output-directory <폴더> [--threads 12]
"""

import argparse
import csv
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import mujoco
import numpy
from joint_record_replay import RecordReplay, build_arm_model, compute_root_mean_square
from joint_records_of_the_follower import ARM_JOINT_COUNT, load_real_arm_records, split_records
from motors_of_the_so101 import (
    EARLIER_MANUFACTURER_MOTORS,
    ISAAC_LAB_MOTORS,
    MUJOCO_PLAYGROUND_MOTORS,
    ROBOT_FILE_MOTORS,
    TICKS_PER_TURN,
    VALUE_NAMES,
    MotorValues,
    repeat_for_six_motors,
    save_motors,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND, SECONDS_OF_ONE_PHYSICS_STEP
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

MOTOR_FILE_NAME = "motors_of_the_real_arm.json"
OTHER_HALF_MOTOR_FILE_NAME = "motors_of_the_real_arm_from_the_other_half.json"
TABLE_NAME = "errors_of_the_replays.csv"
EPISODE_FIGURE_NAME = "one_episode_before_and_after.png"
ERROR_FIGURE_FILE_NAME = "errors_and_stiffness.png"

MAX_ERROR_RATIO = 0.5
MAX_HAND_ERROR_CM = 1.0

# 값을 찾기 시작하는 점. 버티는 힘(강성)은 로봇 모델의 값(998)과 찾은 값(16) 사이에서 정했다.
INITIAL_MOTORS = repeat_for_six_motors(
    stiffness=50.0,
    controller_damping=1.0,
    joint_damping=0.6,
    friction=0.1,
    rotor_inertia=0.028,
    delay_physics_steps=0,
)
DELAY_CANDIDATES_PHYSICS_STEPS = tuple(range(9))
STIFFNESS_CANDIDATES = (6.0, 9.0, 12.0, 16.0, 22.0, 30.0, 60.0, 120.0, 250.0)
# 각도 센서의 최소 단위는 0.088도이고, 반올림하면서 생기는 오차(RMS)는 최소 단위 ÷ √12 = 0.025도다.
SENSOR_ROUNDING_ERROR_DEG = 360.0 / TICKS_PER_TURN / numpy.sqrt(12.0)

# 제곱합이 가장 작은 값을 찾는 방법(레벤버그-마쿼트)의 설정. 값은 로그로 다루므로 변화는 비율이다.
FINITE_DIFFERENCE_STEP = 0.03
MAX_CHANGE_PER_ITERATION = 0.7
FIRST_CAUTION = 1e-2
MIN_DAMPING_FACTOR = 1e-6
DAMPING_FACTOR_SCALE = 5.0
MAX_TRIES_PER_ITERATION = 6
MAX_ITERATIONS = 25
MIN_IMPROVEMENT_RATIO = 1e-3

STILL_STEP_COUNT = 10
MAX_STILL_CHANGE_DEG = 0.2
# 어깨가 이보다 접혀 있으면 쉬는 자세다. 팔이 자기 몸에 기대고 있어서 처짐이 중력 때문만이 아니다.
RESTING_SHOULDER_ANGLE_DEG = -75.0
LOAD_BEARING_JOINT_NAMES = ("shoulder_lift", "elbow_flex", "wrist_flex")
MILLISECONDS_PER_SECOND = 1000.0
PERCENT = 100.0


@dataclass(frozen=True)
class ParameterLayout:
    """어떤 값을 찾고(나머지는 그대로 둔다), 그 가운데 어떤 값을 관절마다 따로 찾는지를 정한다."""

    name: str
    text: str
    parameter_count: tuple[str, ...] = VALUE_NAMES
    expand_joint_values: tuple[str, ...] = ()

    def count_values(self) -> int:
        """찾는 숫자의 개수."""
        parameter_count = 0
        for name in self.parameter_count:
            parameter_count += self.get_parameters_for(name)
        return parameter_count

    def get_parameters_for(self, name: str) -> int:
        if name in self.expand_joint_values:
            return ARM_JOINT_COUNT
        return 1


SHARED_MOTOR_LAYOUT = ParameterLayout("all motors alike", "모터 6개의 값이 모두 같음")
OWN_FRICTION = ParameterLayout(
    "alike, own friction", "모터는 같고 마찰만 관절마다 다름", expand_joint_values=("friction",)
)
PER_JOINT_LAYOUT = ParameterLayout(
    "every joint its own", "값 5가지가 모두 관절마다 다름", expand_joint_values=VALUE_NAMES
)
STIFFNESS_IS_GIVEN = ParameterLayout("stiffness is given", "버티는 힘(강성)은 고정", parameter_count=VALUE_NAMES[1:])


@dataclass(frozen=True)
class ReplayErrors:
    """모터 값 하나로 한쪽의 기록을 모두 재생한 결과(RMS 오차)."""

    joint_error_deg: float
    joint_errors_deg: tuple[float, ...]
    hand_errors_cm: float


def convert_to_log_parameters(motors: MotorValues, shape: ParameterLayout) -> numpy.ndarray:
    log_parameters = []
    for name in shape.parameter_count:
        values = getattr(motors, name)[:ARM_JOINT_COUNT]
        if name in shape.expand_joint_values:
            log_parameters.extend(numpy.log(values))
        else:
            log_parameters.append(float(numpy.mean(numpy.log(values))))
    return numpy.asarray(log_parameters)


def make_motors_from_parameters(
    log_parameters: numpy.ndarray, shape: ParameterLayout, motors: MotorValues
) -> MotorValues:
    """찾는 값만 바꾼 모터. 집게는 블록을 쥐고 있어서 기록과 비교할 수 없으므로, 손목을 돌리는 모터와 같은 값을
    쓴다."""
    changed: dict[str, tuple[float, ...]] = {}
    first = 0
    for name in shape.parameter_count:
        parameter_count = shape.get_parameters_for(name)
        values = numpy.exp(log_parameters[first : first + parameter_count])
        first += parameter_count
        arm_values = numpy.broadcast_to(values, ARM_JOINT_COUNT)
        changed[name] = (*arm_values.tolist(), float(arm_values[-1]))
    return dataclasses.replace(motors, **changed)


def compute_jacobian(
    compute_residuals: Callable[[numpy.ndarray], numpy.ndarray], position: numpy.ndarray, differences: numpy.ndarray
) -> numpy.ndarray:
    """값을 하나씩 조금 바꿔서 계산한, 각도 차이의 기울기. 형태(shape)는 (차이의 수, 값의 수)다."""
    slopes = numpy.zeros((len(differences), len(position)))
    for index in range(len(position)):
        movement = position.copy()
        movement[index] += FINITE_DIFFERENCE_STEP
        slopes[:, index] = (compute_residuals(movement) - differences) / FINITE_DIFFERENCE_STEP
    return slopes


def find_least_squares_parameters(
    compute_residuals: Callable[[numpy.ndarray], numpy.ndarray], initial_motors: numpy.ndarray
) -> numpy.ndarray:
    """각도 차이의 제곱합이 가장 작은 값을 찾는다(레벤버그-마쿼트 방법).

    기울기를 계산해서 한 번에 옮길 만큼을 정하고, 옮겨 보니 나빠졌으면 더 조금만 옮긴다.
    """
    position = initial_motors
    differences = compute_residuals(position)
    squares = float(differences @ differences)
    caution = FIRST_CAUTION
    for _ in range(MAX_ITERATIONS):
        slopes = compute_jacobian(compute_residuals, position, differences)
        curvature = slopes.T @ slopes
        downhill = slopes.T @ differences
        squares_before = squares
        for _ in range(MAX_TRIES_PER_ITERATION):
            step = -numpy.linalg.solve(curvature + caution * numpy.diag(numpy.diag(curvature)), downhill)
            candidate = position + numpy.clip(step, -MAX_CHANGE_PER_ITERATION, MAX_CHANGE_PER_ITERATION)
            candidate_residuals = compute_residuals(candidate)
            candidate_squared_error = float(candidate_residuals @ candidate_residuals)
            if candidate_squared_error < squares:
                position, differences, squares = candidate, candidate_residuals, candidate_squared_error
                caution = max(caution / DAMPING_FACTOR_SCALE, MIN_DAMPING_FACTOR)
                break
            caution *= DAMPING_FACTOR_SCALE
        if squares_before - squares < MIN_IMPROVEMENT_RATIO * squares_before:
            break
    return position


def estimate_motors(replay: RecordReplay, shape: ParameterLayout, initial_motors: MotorValues) -> MotorValues:
    """기록과의 차이가 가장 작은 모터 값. 지연과, 찾지 않기로 한 값은 initial_motors의 값을 그대로 쓴다."""

    def compute_residuals(log_parameters: numpy.ndarray) -> numpy.ndarray:
        angles = replay.replay_with_motors(make_motors_from_parameters(log_parameters, shape, initial_motors))
        return replay.compute_errors_deg(angles).ravel()

    return make_motors_from_parameters(
        find_least_squares_parameters(compute_residuals, convert_to_log_parameters(initial_motors, shape)),
        shape,
        initial_motors,
    )


def compute_replay_errors(replay: RecordReplay, motors: MotorValues) -> ReplayErrors:
    angles = replay.replay_with_motors(motors)
    errors_cm = replay.compute_errors_deg(angles)
    return ReplayErrors(
        joint_error_deg=compute_root_mean_square(errors_cm),
        joint_errors_deg=tuple(compute_root_mean_square(errors_cm[:, joint]) for joint in range(ARM_JOINT_COUNT)),
        hand_errors_cm=compute_root_mean_square(replay.compute_hand_errors_cm(angles)),
    )


def convert_steps_to_ms(physics_steps: int) -> float:
    return physics_steps * SECONDS_OF_ONE_PHYSICS_STEP * MILLISECONDS_PER_SECOND


def estimate_response_delay_ms(motors: MotorValues) -> float:
    """천천히 움직이는 명령을 팔이 얼마나 늦게 따라가는가: 지연 + 감쇠 ÷ 강성. 첫 번째 관절의 값으로 계산한다."""
    damping = motors.controller_damping[0] + motors.joint_damping[0]
    return convert_steps_to_ms(motors.delay_physics_steps) + damping / motors.stiffness[0] * MILLISECONDS_PER_SECOND


def choose_delay_index(errors_deg: list[float]) -> int:
    """지연마다의 오차를 보고 몇 번째 지연을 쓸지 정한다. 오차가 사실상 모두 같으면 가운데 지연을 쓴다."""
    if max(errors_deg) - min(errors_deg) < SENSOR_ROUNDING_ERROR_DEG:
        return len(errors_deg) // 2
    return errors_deg.index(min(errors_deg))


def describe_motors(motors: MotorValues) -> str:
    frictions = ", ".join(f"{friction:.3f}" for friction in motors.friction[:ARM_JOINT_COUNT])
    stiffnesses = ", ".join(f"{stiffness:.1f}" for stiffness in motors.stiffness[:ARM_JOINT_COUNT])
    if len(set(motors.stiffness)) == 1:
        stiffnesses = f"{motors.stiffness[0]:.2f}"
    if len(set(motors.friction)) == 1:
        frictions = f"{motors.friction[0]:.3f}"
    return (
        f"버티는 힘(강성) {stiffnesses} Nm/rad | 움직임을 늦추는 힘(감쇠) 제어기 {motors.controller_damping[0]:.3f}, "
        f"관절 {motors.joint_damping[0]:.3f} | 마찰 {frictions} Nm | "
        f"회전자의 관성 {motors.rotor_inertia[0]:.4f}"
    )


@dataclass(frozen=True)
class TableRow:
    """표의 한 줄: 어떤 모터 값으로 재생했고 오차가 얼마인지."""

    part: str
    name: str
    estimated_parameter_count: int
    delay_ms: float
    stiffness: float
    estimation_joint_error_deg: float
    validation_joint_error_deg: float
    validation_hand_error_cm: float


class Identification:
    """값을 찾고, 오차를 측정하고, 화면에 출력하고, 표에 적는 일을 순서대로 한다."""

    def __init__(self, thread_count: int | None) -> None:
        jaw = build_arm_model().joint(NAMES_OF_THE_ARM_JOINTS[-1]).range
        records = load_real_arm_records((float(jaw[0]), float(jaw[1])))
        estimation_records, validation_records = split_records(records)
        self.estimation_replay = RecordReplay(estimation_records, thread_count)
        self.validation_replay = RecordReplay(validation_records, thread_count)
        self.rows: list[TableRow] = []
        steps = sum(len(record.commands) for record in records)
        print(
            f"[기록] 에피소드 {len(records)}개({steps:,}스텝, {steps / CONTROL_STEPS_PER_SECOND / 60:.0f}분): "
            f"값을 찾는 데 {len(estimation_records)}개, 확인하는 데 {len(validation_records)}개",
            flush=True,
        )

    def measure(self, part: str, name: str, estimated_parameter_count: int, motors: MotorValues) -> TableRow:
        found = compute_replay_errors(self.estimation_replay, motors)
        validation_errors = compute_replay_errors(self.validation_replay, motors)
        row = TableRow(
            part=part,
            name=name,
            estimated_parameter_count=estimated_parameter_count,
            delay_ms=round(convert_steps_to_ms(motors.delay_physics_steps), 1),
            stiffness=float(numpy.mean(motors.stiffness[:ARM_JOINT_COUNT])),
            estimation_joint_error_deg=found.joint_error_deg,
            validation_joint_error_deg=validation_errors.joint_error_deg,
            validation_hand_error_cm=validation_errors.hand_errors_cm,
        )
        self.rows.append(row)
        return row

    def measure_robot_files(self) -> TableRow:
        """로봇 모델들에 적힌 모터 값으로 오차를 측정한다. 지금 쓰는 로봇 모델(MuJoCo Menagerie)의 줄을 돌려준다."""
        print("[로봇 모델] 모델에 적힌 모터 값으로 기록을 재생(오차는 찾는 쪽 / 확인하는 쪽)")
        used_values = self.measure("robot file", "robot file", 0, ROBOT_FILE_MOTORS)
        self.print_robot_file_result("지금 쓰는 모델(MuJoCo Menagerie)", used_values)
        row = self.measure("other file", "manufacturer's earlier file", 0, EARLIER_MANUFACTURER_MOTORS)
        self.print_robot_file_result("제작사의 모델", row)
        row = self.measure("other file", "Isaac Lab", 0, ISAAC_LAB_MOTORS)
        self.print_robot_file_result("Isaac Lab의 모델", row)
        row = self.measure("other file", "MuJoCo Playground", 0, MUJOCO_PLAYGROUND_MOTORS)
        self.print_robot_file_result("MuJoCo Playground의 모델", row)
        return used_values

    def print_robot_file_result(self, text: str, row: TableRow) -> None:
        print(
            f"  {text}: 버티는 힘(강성) 평균 {row.stiffness:.1f} Nm/rad | 오차 {row.estimation_joint_error_deg:.3f} / "
            f"{row.validation_joint_error_deg:.3f}도, 손끝 {row.validation_hand_error_cm:.2f}cm",
            flush=True,
        )

    def find_motors_with_chosen_delay(self) -> MotorValues:
        """지연마다 값 5가지를 찾아 비교하고, 쓰기로 한 지연에서 찾은 값을 돌려준다."""
        print("[지연] 지연을 바꿔 가며, 모터 6개가 같다고 보고 찾음(오차는 찾는 쪽 / 확인하는 쪽, 도)")
        initial_motors = INITIAL_MOTORS
        answers = []
        errors_cm = []
        for delay in DELAY_CANDIDATES_PHYSICS_STEPS:
            initial_motors = dataclasses.replace(initial_motors, delay_physics_steps=delay)
            motors = estimate_motors(self.estimation_replay, SHARED_MOTOR_LAYOUT, initial_motors)
            row = self.measure("delay", SHARED_MOTOR_LAYOUT.name, SHARED_MOTOR_LAYOUT.count_values() + 1, motors)
            print(
                f"  {row.delay_ms:4.1f}ms | {row.estimation_joint_error_deg:.4f} / "
                f"{row.validation_joint_error_deg:.4f} | 버티는 힘 {row.stiffness:.1f} | "
                f"팔이 명령보다 늦는 시간 {estimate_response_delay_ms(motors):.0f}ms",
                flush=True,
            )
            answers.append(motors)
            errors_cm.append(row.estimation_joint_error_deg)
            initial_motors = motors
        chosen = answers[choose_delay_index(errors_cm)]
        print(
            f"  지연에 따른 오차의 차이는 최대 {max(errors_cm) - min(errors_cm):.4f}도(각도 센서의 반올림 오차는 "
            f"{SENSOR_ROUNDING_ERROR_DEG:.3f}도) → 사용할 지연 "
            f"{convert_steps_to_ms(chosen.delay_physics_steps):.1f}ms",
            flush=True,
        )
        return chosen

    def find_motors_by_layout(self, initial_motors: MotorValues) -> dict[str, MotorValues]:
        print("[관절마다 다른 값] 어떤 값을 관절마다 따로 찾을지 바꿔 가며 찾음")
        answers = {}
        for shape in (SHARED_MOTOR_LAYOUT, OWN_FRICTION, PER_JOINT_LAYOUT):
            motors = estimate_motors(self.estimation_replay, shape, initial_motors)
            row = self.measure("shape", shape.name, shape.count_values() + 1, motors)
            answers[shape.name] = motors
            print(
                f"  {shape.text}(숫자 {row.estimated_parameter_count}개): 오차 {row.estimation_joint_error_deg:.3f} / "
                f"{row.validation_joint_error_deg:.3f}도, 손끝 {row.validation_hand_error_cm:.2f}cm",
                flush=True,
            )
            print(f"    {describe_motors(motors)}", flush=True)
        return answers

    def compute_stiffness_profile(self, initial_motors: MotorValues) -> None:
        print("[버티는 힘] 버티는 힘(강성)을 고정하고 나머지 4가지를 찾음(오차가 가장 작은 값이 하나뿐인지 확인)")
        for stiffness in STIFFNESS_CANDIDATES:
            damping = initial_motors.controller_damping[0] * stiffness / initial_motors.stiffness[0]
            given = dataclasses.replace(
                initial_motors,
                stiffness=(stiffness,) * len(initial_motors.stiffness),
                controller_damping=(damping,) * len(initial_motors.controller_damping),
            )
            motors = estimate_motors(self.estimation_replay, STIFFNESS_IS_GIVEN, given)
            row = self.measure("stiffness", STIFFNESS_IS_GIVEN.name, STIFFNESS_IS_GIVEN.count_values() + 1, motors)
            print(
                f"  {stiffness:5.0f} Nm/rad | {row.estimation_joint_error_deg:.3f} / "
                f"{row.validation_joint_error_deg:.3f}도",
                flush=True,
            )


def find_still_moments(commands: numpy.ndarray, measured: numpy.ndarray) -> list[slice]:
    """명령과 각도가 모두 움직이지 않은 짧은 구간들. 쉬는 자세(어깨를 다 접은 자세)는 뺀다."""
    max_error = numpy.deg2rad(MAX_STILL_CHANGE_DEG)
    shoulder = NAMES_OF_THE_ARM_JOINTS.index("shoulder_lift")
    moments = []
    step = 0
    while step + STILL_STEP_COUNT <= len(commands):
        moment = slice(step, step + STILL_STEP_COUNT)
        angle_ranges = numpy.ptp(numpy.concatenate([commands[moment], measured[moment]], axis=1), axis=0)
        is_arm_still = numpy.all(angle_ranges[:ARM_JOINT_COUNT] < max_error) and numpy.all(
            angle_ranges[len(NAMES_OF_THE_ARM_JOINTS) :][:ARM_JOINT_COUNT] < max_error
        )
        if not is_arm_still:
            step += 1
            continue
        if numpy.rad2deg(measured[step, shoulder]) > RESTING_SHOULDER_ANGLE_DEG:
            moments.append(moment)
        step += STILL_STEP_COUNT
    return moments


def print_stiffness_from_sag(replays: list[RecordReplay]) -> None:
    """버티는 힘(강성) = 중력의 토크 ÷ 처진 각도. 마찰 때문에 처진 각도가 양쪽으로 흔들리므로 여러 구간의 평균으로
    계산한다."""
    model = build_arm_model()
    data = mujoco.MjData(model)
    torques = []
    droops = []
    for replay in replays:
        for record in replay.records:
            for moment in find_still_moments(record.commands, record.measured):
                data.qpos[:] = record.measured[moment].mean(axis=0)
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                torques.append(data.qfrc_bias.copy())
                droops.append((record.commands[moment] - record.measured[moment]).mean(axis=0))
    mean_torque = numpy.mean(torques, axis=0)
    mean_droop = numpy.mean(droops, axis=0)
    print(f"[처짐] 팔이 멈춰 있던 구간 {len(torques)}개의 평균(찾은 값을 쓰지 않고 따로 계산함)")
    for name in LOAD_BEARING_JOINT_NAMES:
        joint = NAMES_OF_THE_ARM_JOINTS.index(name)
        sag_deg = abs(numpy.rad2deg(mean_droop[joint]))
        stiffness = mean_torque[joint] / mean_droop[joint]
        print(
            f"  {name}: 중력의 토크 {abs(mean_torque[joint]):.3f}Nm, 처진 각도 {sag_deg:.2f}도 "
            f"→ 버티는 힘 {stiffness:.1f} Nm/rad",
            flush=True,
        )


def save_table(rows: list[TableRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TableRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(dataclasses.asdict(row))


def draw_episode(replay: RecordReplay, motors: MotorValues, path: Path) -> None:
    """확인하는 쪽의 첫 에피소드에서, 명령과 실제 각도와 두 시뮬레이션의 각도를 그린다."""
    record = replay.records[0]
    robot_file_errors = replay.replay_with_motors(ROBOT_FILE_MOTORS)[0]
    record_motor_errors = replay.replay_with_motors(motors)[0]
    times_s = numpy.arange(len(record.commands)) / CONTROL_STEPS_PER_SECOND
    figure, axes = pyplot.subplots(ARM_JOINT_COUNT, 2, figsize=(12.0, 12.5), sharex=True)
    for joint in range(ARM_JOINT_COUNT):
        measured = numpy.rad2deg(record.measured[:, joint])
        left, right = axes[joint]
        left.plot(times_s, numpy.rad2deg(record.commands[:, joint]), color="0.6", linewidth=1.0, label="command")
        left.plot(times_s, measured, color="#1baf7a", linewidth=2.4, label="real arm")
        left.plot(
            times_s, numpy.rad2deg(robot_file_errors[:, joint]), color="#e34948", linewidth=1.1, label="robot model"
        )
        left.plot(
            times_s,
            numpy.rad2deg(record_motor_errors[:, joint]),
            color="#2a78d6",
            linewidth=1.1,
            label="from the records",
        )
        left.set_ylabel(f"{NAMES_OF_THE_ARM_JOINTS[joint]} (deg)")
        right.plot(times_s, numpy.rad2deg(robot_file_errors[:, joint]) - measured, color="#e34948", linewidth=1.1)
        right.plot(times_s, numpy.rad2deg(record_motor_errors[:, joint]) - measured, color="#2a78d6", linewidth=1.1)
        right.axhline(0.0, color="0.6", linewidth=0.8)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=4, fontsize=9, frameon=False)
    axes[0, 0].set_title(f"episode {record.episode_index}: angle")
    axes[0, 1].set_title("simulation - real arm (deg)")
    axes[-1, 0].set_xlabel("seconds")
    axes[-1, 1].set_xlabel("seconds")
    save_figure(figure, path)


def draw_errors(rows: list[TableRow], path: Path) -> None:
    """왼쪽은 관절마다 따로 찾는 값에 따른 오차, 오른쪽은 버티는 힘(강성)을 고정했을 때의 오차다."""
    figure, (left, right) = pyplot.subplots(1, 2, figsize=(15.0, 4.6), width_ratios=(1.9, 1.0))
    bars = [row for row in rows if row.part in ("robot file", "other file", "shape")]
    positions = numpy.arange(len(bars))
    left.bar(
        positions - 0.2,
        [row.estimation_joint_error_deg for row in bars],
        0.38,
        color="#86b6ef",
        label="demonstrations used for estimation",
    )
    left.bar(
        positions + 0.2,
        [row.validation_joint_error_deg for row in bars],
        0.38,
        color="#2a78d6",
        label="demonstrations held out for validation",
    )
    for position, row in zip(positions, bars, strict=True):
        height = row.validation_joint_error_deg
        left.text(position + 0.2, height + 0.04, f"{height:.2f}", ha="center")
    left.set_xticks(
        positions,
        [f"{row.name.replace('robot file', 'robot model')}\n({row.estimated_parameter_count} values)" for row in bars],
        fontsize=8,
    )
    left.set_ylabel("error of 5 joints (deg, RMS)")
    left.legend(fontsize=8)
    valley = [row for row in rows if row.part == "stiffness"]
    stiffnesses = [row.stiffness for row in valley]
    right.plot(stiffnesses, [row.validation_joint_error_deg for row in valley], color="#2a78d6", marker="o")
    right.axvline(ROBOT_FILE_MOTORS.stiffness[0], color="#e34948", linestyle="--", label="robot model (998)")
    right.set_xscale("log")
    right.set_ylim(bottom=0.0)
    right.set_xlabel("fixed stiffness (Nm/rad)")
    right.set_ylabel("validation error (deg, RMS)")
    right.legend(fontsize=8)
    save_figure(figure, path)


def save_figure(figure: pyplot.Figure, path: Path) -> None:
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="0.9")
        axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    pyplot.close(figure)


def print_verdict(before: TableRow, after: TableRow) -> None:
    error_ratio = after.validation_joint_error_deg / before.validation_joint_error_deg
    hand_error_cm = after.validation_hand_error_cm
    print("[판정] 값을 찾는 데 쓰지 않은 에피소드에서")
    print(
        f"  1. 각도 오차 {before.validation_joint_error_deg:.2f}도 → {after.validation_joint_error_deg:.2f}도"
        f"({error_ratio * PERCENT:.0f}%. 기준 {MAX_ERROR_RATIO * PERCENT:.0f}% 이하): "
        f"{get_verdict(is_passing=error_ratio <= MAX_ERROR_RATIO)}"
    )
    print(
        f"  2. 손끝의 위치 오차 {before.validation_hand_error_cm:.2f}cm → {hand_error_cm:.2f}cm"
        f"(기준 {MAX_HAND_ERROR_CM:.1f}cm 이하): "
        f"{get_verdict(is_passing=hand_error_cm <= MAX_HAND_ERROR_CM)}"
    )


def get_verdict(*, is_passing: bool) -> str:
    if is_passing:
        return "통과"
    return "기준에 못 미침"


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 팔의 기록에서 모터의 값을 찾는다.")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=None, help="기록을 재생할 때 쓸 CPU 스레드의 수")
    arguments = parser.parse_args()
    directory = arguments.output_directory
    directory.mkdir(parents=True, exist_ok=True)

    job = Identification(arguments.threads)
    before = job.measure_robot_files()
    alike = job.find_motors_with_chosen_delay()
    answers = job.find_motors_by_layout(alike)
    job.compute_stiffness_profile(alike)
    print_stiffness_from_sag([job.estimation_replay, job.validation_replay])

    chosen = answers[OWN_FRICTION.name]
    after = next(row for row in job.rows if row.part == "shape" and row.name == OWN_FRICTION.name)
    other_half_records = estimate_motors(job.validation_replay, OWN_FRICTION, alike)
    print(f"[확인하는 쪽] 이 기록에서 같은 방법으로 찾은 값\n    {describe_motors(other_half_records)}", flush=True)
    print_verdict(before, after)

    delay = round(convert_steps_to_ms(chosen.delay_physics_steps), 1)
    metadata = {"found_in": "the first half of the records", "delay_ms": delay}
    save_motors(chosen, directory / MOTOR_FILE_NAME, metadata)
    metadata = {"found_in": "the second half of the records", "delay_ms": delay}
    save_motors(other_half_records, directory / OTHER_HALF_MOTOR_FILE_NAME, metadata)
    save_table(job.rows, directory / TABLE_NAME)
    draw_episode(job.validation_replay, chosen, directory / EPISODE_FIGURE_NAME)
    draw_errors(job.rows, directory / ERROR_FIGURE_FILE_NAME)
    print(f"[저장] {directory}: 모터 값 파일 2개, 표 1개, 그림 2장")


if __name__ == "__main__":
    main()
