"""실제 팔의 기록에서 모터의 값을 찾는다(시스템 식별, System ID).

기록의 명령을 시뮬레이션의 팔에 그대로 주었을 때 나온 각도와 실제 각도의 차이가 가장 작아지는 모터의 값을 찾는다.
기록 49개를 번갈아 둘로 나눠, 한쪽에서 찾고 다른 쪽에서 확인한다.

재기 전에 정한 기준(확인하는 쪽에서):
  1. 팔 관절 다섯의 각도 오차(RMS)가 로봇 파일의 모터일 때의 절반 이하다.
  2. 손끝의 자리 오차(RMS)가 1.0cm 이하다.

차례:
  1. 로봇 파일의 모터로 다시 돌려 오차를 잰다. 다른 로봇 파일 셋에 든 값으로도 잰다.
  2. 지연을 0에서 27ms까지 바꿔 가며, 여섯 모터가 같다고 보고 다섯 값을 찾는다. 오차가 가장 작은 지연을 쓴다.
     오차의 차이가 각도 센서의 반올림 오차보다 작으면 이 기록으로는 지연을 정할 수 없는 것이므로, 가운데 지연을 쓴다.
  3. 값을 관절마다 따로 두는 정도를 셋으로 바꿔 가며 찾는다. 쓰는 것은 '모터는 같고 마찰만 관절마다'다.
     모터 여섯 개는 같은 제품이고 설정도 같다. 마찰은 관절마다 걸린 무게와 조립이 다르다.
  4. 버티는 힘(강성)을 정해 두고 나머지를 찾아, 답이 한 곳뿐인지 본다.
  5. 멈춰 있을 때 처진 각도와 중력의 토크로 버티는 힘을 따로 셈해 견준다.
  6. 확인하는 쪽의 기록에서도 같은 방법으로 찾아 적어 둔다. 학습한 정책을 시험할 때 쓴다.

실행: python identify_the_motors_of_the_so101.py --output-folder <폴더> [--threads 12]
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
from joint_records_of_the_follower import NUMBER_OF_ARM_JOINTS, halves_of, records_of_the_real_arm
from motors_of_the_so101 import (
    MOTORS_OF_ISAAC_LAB,
    MOTORS_OF_MUJOCO_PLAYGROUND,
    MOTORS_OF_THE_EARLIER_FILE_OF_THE_MAKER,
    MOTORS_OF_THE_ROBOT_FILE,
    NAMES_OF_THE_VALUES,
    MotorValues,
    save_the_motors,
    the_same_motor_six_times,
)
from replay_of_the_joint_records import ReplayOfTheRecords, model_of_the_arm_alone, root_mean_square
from so101_table_environment import CONTROL_STEPS_PER_SECOND, SECONDS_OF_ONE_PHYSICS_STEP
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NAME_OF_THE_MOTORS = "motors_of_the_real_arm.json"
NAME_OF_THE_MOTORS_OF_THE_OTHER_HALF = "motors_of_the_real_arm_from_the_other_half.json"
NAME_OF_THE_TABLE = "errors_of_the_replays.csv"
NAME_OF_THE_PICTURE_OF_AN_EPISODE = "one_episode_before_and_after.png"
NAME_OF_THE_PICTURE_OF_THE_ERRORS = "errors_and_stiffness.png"

LARGEST_SHARE_OF_THE_ERROR = 0.5
LARGEST_ERROR_OF_THE_HAND_IN_CENTIMETERS = 1.0

# 찾기 시작하는 값. 버티는 힘은 로봇 파일의 값(998)과 답(16) 사이의 어림이다.
MOTORS_TO_START_FROM = the_same_motor_six_times(
    stiffness=50.0,
    damping_of_the_controller=1.0,
    damping_of_the_joint=0.6,
    friction=0.1,
    inertia_of_the_rotor=0.028,
    physics_steps_of_the_delay=0,
)
DELAYS_TO_TRY = tuple(range(9))
STIFFNESSES_TO_TRY = (6.0, 9.0, 12.0, 16.0, 22.0, 30.0, 60.0, 120.0, 250.0)
# 모터는 한 바퀴를 4,096칸으로 읽는다. 한 칸은 0.088도이고, 반올림하며 생기는 오차(RMS)는 한 칸 ÷ √12 = 0.025도다.
TICKS_OF_THE_ANGLE_SENSOR_IN_ONE_TURN = 4096
ROUNDING_ERROR_OF_THE_ANGLE_SENSOR_IN_DEGREES = 360.0 / TICKS_OF_THE_ANGLE_SENSOR_IN_ONE_TURN / numpy.sqrt(12.0)

# 가장 작은 제곱합을 찾는 방법(레벤버그-마쿼트)의 설정. 값은 로그로 다루므로 변화는 비율이다.
CHANGE_TO_FEEL_THE_SLOPE = 0.03
LARGEST_CHANGE_IN_ONE_ROUND = 0.7
FIRST_CAUTION = 1e-2
LEAST_CAUTION = 1e-6
FACTOR_OF_THE_CAUTION = 5.0
TRIES_IN_ONE_ROUND = 6
MOST_ROUNDS = 25
SMALLEST_GAIN_WORTH_ANOTHER_ROUND = 1e-3

STEPS_OF_A_STILL_MOMENT = 10
LARGEST_CHANGE_WHILE_STILL_IN_DEGREES = 0.2
# 이보다 접힌 어깨는 쉬는 자세다. 팔이 제 몸에 기대어 있어 처짐이 중력만의 것이 아니다.
SHOULDER_ANGLE_OF_THE_RESTING_POSE_IN_DEGREES = -75.0
NAMES_OF_THE_JOINTS_THAT_CARRY_WEIGHT = ("shoulder_lift", "elbow_flex", "wrist_flex")
MILLISECONDS_IN_A_SECOND = 1000.0
PERCENT = 100.0


@dataclass(frozen=True)
class ShapeOfTheAnswer:
    """어느 값을 찾고(나머지는 그대로 둔다), 그 가운데 어느 값을 관절마다 따로 두는가."""

    name: str
    words: str
    values_to_find: tuple[str, ...] = NAMES_OF_THE_VALUES
    values_of_each_joint: tuple[str, ...] = ()

    def number_of_values(self) -> int:
        """찾는 숫자의 수."""
        number = 0
        for name in self.values_to_find:
            number += self.numbers_for(name)
        return number

    def numbers_for(self, name: str) -> int:
        if name in self.values_of_each_joint:
            return NUMBER_OF_ARM_JOINTS
        return 1


ALL_MOTORS_ALIKE = ShapeOfTheAnswer("all motors alike", "여섯 모터가 같음")
OWN_FRICTION = ShapeOfTheAnswer(
    "alike, own friction", "모터는 같고 마찰만 관절마다", values_of_each_joint=("friction",)
)
EVERY_JOINT_ITS_OWN = ShapeOfTheAnswer(
    "every joint its own", "다섯 값 모두 관절마다", values_of_each_joint=NAMES_OF_THE_VALUES
)
STIFFNESS_IS_GIVEN = ShapeOfTheAnswer(
    "stiffness is given", "버티는 힘은 정해 둠", values_to_find=NAMES_OF_THE_VALUES[1:]
)


@dataclass(frozen=True)
class ErrorsOfAReplay:
    """한 모터 값으로 한쪽 기록을 모두 다시 돌린 결과(RMS)."""

    degrees: float
    degrees_of_the_joints: tuple[float, ...]
    centimeters_of_the_hand: float


def logarithms_of(motors: MotorValues, shape: ShapeOfTheAnswer) -> numpy.ndarray:
    logarithms = []
    for name in shape.values_to_find:
        values = getattr(motors, name)[:NUMBER_OF_ARM_JOINTS]
        if name in shape.values_of_each_joint:
            logarithms.extend(numpy.log(values))
        else:
            logarithms.append(float(numpy.mean(numpy.log(values))))
    return numpy.asarray(logarithms)


def motors_with(logarithms: numpy.ndarray, shape: ShapeOfTheAnswer, motors: MotorValues) -> MotorValues:
    """찾는 값만 바꾼 모터. 집게는 기록에서 견줄 수 없어(블록을 쥔다) 손목을 돌리는 모터와 같게 둔다."""
    changed: dict[str, tuple[float, ...]] = {}
    first = 0
    for name in shape.values_to_find:
        number = shape.numbers_for(name)
        values = numpy.exp(logarithms[first : first + number])
        first += number
        values_of_the_arm = numpy.broadcast_to(values, NUMBER_OF_ARM_JOINTS)
        changed[name] = (*values_of_the_arm.tolist(), float(values_of_the_arm[-1]))
    return dataclasses.replace(motors, **changed)


def slopes_of(
    differences_at: Callable[[numpy.ndarray], numpy.ndarray], place: numpy.ndarray, differences: numpy.ndarray
) -> numpy.ndarray:
    """값 하나씩을 조금 바꿔 보아 잰, 차이들의 기울기. 모양은 (차이의 수, 값의 수)다."""
    slopes = numpy.zeros((len(differences), len(place)))
    for index in range(len(place)):
        moved = place.copy()
        moved[index] += CHANGE_TO_FEEL_THE_SLOPE
        slopes[:, index] = (differences_at(moved) - differences) / CHANGE_TO_FEEL_THE_SLOPE
    return slopes


def place_with_the_least_squares(
    differences_at: Callable[[numpy.ndarray], numpy.ndarray], start: numpy.ndarray
) -> numpy.ndarray:
    """차이의 제곱합이 가장 작은 곳을 찾는다(레벤버그-마쿼트).

    기울기를 재서 한 번에 갈 곳을 정하고, 가 보니 나빠졌으면 조심스러움을 키워 더 짧게 간다.
    """
    place = start
    differences = differences_at(place)
    squares = float(differences @ differences)
    caution = FIRST_CAUTION
    for _ in range(MOST_ROUNDS):
        slopes = slopes_of(differences_at, place, differences)
        curvature = slopes.T @ slopes
        downhill = slopes.T @ differences
        squares_before = squares
        for _ in range(TRIES_IN_ONE_ROUND):
            step = -numpy.linalg.solve(curvature + caution * numpy.diag(numpy.diag(curvature)), downhill)
            candidate = place + numpy.clip(step, -LARGEST_CHANGE_IN_ONE_ROUND, LARGEST_CHANGE_IN_ONE_ROUND)
            differences_there = differences_at(candidate)
            squares_there = float(differences_there @ differences_there)
            if squares_there < squares:
                place, differences, squares = candidate, differences_there, squares_there
                caution = max(caution / FACTOR_OF_THE_CAUTION, LEAST_CAUTION)
                break
            caution *= FACTOR_OF_THE_CAUTION
        if squares_before - squares < SMALLEST_GAIN_WORTH_ANOTHER_ROUND * squares_before:
            break
    return place


def motors_that_fit(replay: ReplayOfTheRecords, shape: ShapeOfTheAnswer, start: MotorValues) -> MotorValues:
    """기록과의 차이가 가장 작은 모터. 지연과, 모양이 찾지 않는 값은 start의 것 그대로다."""

    def differences_at(logarithms: numpy.ndarray) -> numpy.ndarray:
        angles = replay.angles_with(motors_with(logarithms, shape, start))
        return replay.errors_in_degrees(angles).ravel()

    return motors_with(place_with_the_least_squares(differences_at, logarithms_of(start, shape)), shape, start)


def errors_with(replay: ReplayOfTheRecords, motors: MotorValues) -> ErrorsOfAReplay:
    angles = replay.angles_with(motors)
    errors = replay.errors_in_degrees(angles)
    return ErrorsOfAReplay(
        degrees=root_mean_square(errors),
        degrees_of_the_joints=tuple(root_mean_square(errors[:, joint]) for joint in range(NUMBER_OF_ARM_JOINTS)),
        centimeters_of_the_hand=root_mean_square(replay.errors_of_the_hand_in_centimeters(angles)),
    )


def milliseconds_of(physics_steps: int) -> float:
    return physics_steps * SECONDS_OF_ONE_PHYSICS_STEP * MILLISECONDS_IN_A_SECOND


def milliseconds_the_arm_is_late(motors: MotorValues) -> float:
    """천천히 움직이는 명령을 팔이 얼마나 늦게 따라가는가: 지연 + 늦추는 힘 ÷ 버티는 힘. 첫 관절의 값으로 셈한다."""
    damping = motors.damping_of_the_controller[0] + motors.damping_of_the_joint[0]
    return milliseconds_of(motors.physics_steps_of_the_delay) + damping / motors.stiffness[0] * MILLISECONDS_IN_A_SECOND


def place_of_the_delay_to_use(errors_in_degrees: list[float]) -> int:
    """지연마다의 오차에서, 몇 번째 지연을 쓸지 정한다. 오차가 사실상 모두 같으면 가운데다."""
    if max(errors_in_degrees) - min(errors_in_degrees) < ROUNDING_ERROR_OF_THE_ANGLE_SENSOR_IN_DEGREES:
        return len(errors_in_degrees) // 2
    return errors_in_degrees.index(min(errors_in_degrees))


def words_of(motors: MotorValues) -> str:
    frictions = ", ".join(f"{friction:.3f}" for friction in motors.friction[:NUMBER_OF_ARM_JOINTS])
    stiffnesses = ", ".join(f"{stiffness:.1f}" for stiffness in motors.stiffness[:NUMBER_OF_ARM_JOINTS])
    if len(set(motors.stiffness)) == 1:
        stiffnesses = f"{motors.stiffness[0]:.2f}"
    if len(set(motors.friction)) == 1:
        frictions = f"{motors.friction[0]:.3f}"
    return (
        f"버티는 힘(강성) {stiffnesses} Nm/rad | 늦추는 힘(감쇠) 제어기 {motors.damping_of_the_controller[0]:.3f}, "
        f"관절 {motors.damping_of_the_joint[0]:.3f} | 마찰 {frictions} Nm | "
        f"회전자의 관성 {motors.inertia_of_the_rotor[0]:.4f}"
    )


@dataclass(frozen=True)
class RowOfTheTable:
    """표의 한 줄: 어느 모터로 돌렸고 오차가 얼마인가."""

    part: str
    name: str
    numbers_found: int
    delay_in_milliseconds: float
    stiffness: float
    degrees_where_it_was_found: float
    degrees_where_it_was_checked: float
    hand_in_centimeters_where_it_was_checked: float


class Identification:
    """차례마다 찾고, 재고, 찍고, 표에 적는다."""

    def __init__(self, number_of_threads: int | None) -> None:
        jaw = model_of_the_arm_alone().joint(NAMES_OF_THE_ARM_JOINTS[-1]).range
        records = records_of_the_real_arm((float(jaw[0]), float(jaw[1])))
        to_find, to_check = halves_of(records)
        self.replay_to_find = ReplayOfTheRecords(to_find, number_of_threads)
        self.replay_to_check = ReplayOfTheRecords(to_check, number_of_threads)
        self.rows: list[RowOfTheTable] = []
        steps = sum(len(record.commands) for record in records)
        print(
            f"[기록] 에피소드 {len(records)}개({steps:,}스텝, {steps / CONTROL_STEPS_PER_SECOND / 60:.0f}분): "
            f"찾는 데 {len(to_find)}개, 확인하는 데 {len(to_check)}개",
            flush=True,
        )

    def measure(self, part: str, name: str, numbers_found: int, motors: MotorValues) -> RowOfTheTable:
        found = errors_with(self.replay_to_find, motors)
        checked = errors_with(self.replay_to_check, motors)
        row = RowOfTheTable(
            part=part,
            name=name,
            numbers_found=numbers_found,
            delay_in_milliseconds=round(milliseconds_of(motors.physics_steps_of_the_delay), 1),
            stiffness=float(numpy.mean(motors.stiffness[:NUMBER_OF_ARM_JOINTS])),
            degrees_where_it_was_found=found.degrees,
            degrees_where_it_was_checked=checked.degrees,
            hand_in_centimeters_where_it_was_checked=checked.centimeters_of_the_hand,
        )
        self.rows.append(row)
        return row

    def robot_files(self) -> RowOfTheTable:
        """로봇 파일들에 적힌 모터로 잰다. 지금 쓰는 로봇 파일(MuJoCo Menagerie)의 줄을 돌려준다."""
        print("[로봇 파일] 파일에 적힌 모터로 다시 돌림(오차는 찾는 쪽 / 확인하는 쪽)")
        in_use = self.measure("robot file", "robot file", 0, MOTORS_OF_THE_ROBOT_FILE)
        self.say_a_robot_file("지금 쓰는 파일(MuJoCo Menagerie)", in_use)
        row = self.measure("other file", "maker's earlier file", 0, MOTORS_OF_THE_EARLIER_FILE_OF_THE_MAKER)
        self.say_a_robot_file("제작사의 앞선 파일", row)
        row = self.measure("other file", "Isaac Lab", 0, MOTORS_OF_ISAAC_LAB)
        self.say_a_robot_file("Isaac Lab의 파일", row)
        row = self.measure("other file", "MuJoCo Playground", 0, MOTORS_OF_MUJOCO_PLAYGROUND)
        self.say_a_robot_file("MuJoCo Playground의 파일", row)
        return in_use

    def say_a_robot_file(self, words: str, row: RowOfTheTable) -> None:
        print(
            f"  {words}: 버티는 힘(강성) 평균 {row.stiffness:.1f} Nm/rad | 오차 {row.degrees_where_it_was_found:.3f} / "
            f"{row.degrees_where_it_was_checked:.3f}도, 손끝 {row.hand_in_centimeters_where_it_was_checked:.2f}cm",
            flush=True,
        )

    def motors_with_the_delay_to_use(self) -> MotorValues:
        """지연마다 다섯 값을 찾아 견주고, 쓰기로 한 지연의 답을 돌려준다."""
        print("[지연] 지연을 바꿔 가며 여섯 모터가 같다고 보고 찾음(오차는 찾는 쪽 / 확인하는 쪽, 도)")
        start = MOTORS_TO_START_FROM
        answers = []
        errors = []
        for delay in DELAYS_TO_TRY:
            start = dataclasses.replace(start, physics_steps_of_the_delay=delay)
            motors = motors_that_fit(self.replay_to_find, ALL_MOTORS_ALIKE, start)
            row = self.measure("delay", ALL_MOTORS_ALIKE.name, ALL_MOTORS_ALIKE.number_of_values() + 1, motors)
            print(
                f"  {row.delay_in_milliseconds:4.1f}ms | {row.degrees_where_it_was_found:.4f} / "
                f"{row.degrees_where_it_was_checked:.4f} | 버티는 힘 {row.stiffness:.1f} | "
                f"팔이 명령보다 늦는 시간 {milliseconds_the_arm_is_late(motors):.0f}ms",
                flush=True,
            )
            answers.append(motors)
            errors.append(row.degrees_where_it_was_found)
            start = motors
        chosen = answers[place_of_the_delay_to_use(errors)]
        print(
            f"  오차의 차이는 가장 커도 {max(errors) - min(errors):.4f}도(각도 센서의 반올림 오차는 "
            f"{ROUNDING_ERROR_OF_THE_ANGLE_SENSOR_IN_DEGREES:.3f}도) → 쓰는 지연 "
            f"{milliseconds_of(chosen.physics_steps_of_the_delay):.1f}ms",
            flush=True,
        )
        return chosen

    def shapes(self, start: MotorValues) -> dict[str, MotorValues]:
        print("[모양] 값을 관절마다 따로 두는 정도를 바꿔 가며 찾음")
        answers = {}
        for shape in (ALL_MOTORS_ALIKE, OWN_FRICTION, EVERY_JOINT_ITS_OWN):
            motors = motors_that_fit(self.replay_to_find, shape, start)
            row = self.measure("shape", shape.name, shape.number_of_values() + 1, motors)
            answers[shape.name] = motors
            print(
                f"  {shape.words}(숫자 {row.numbers_found}개): 오차 {row.degrees_where_it_was_found:.3f} / "
                f"{row.degrees_where_it_was_checked:.3f}도, 손끝 {row.hand_in_centimeters_where_it_was_checked:.2f}cm",
                flush=True,
            )
            print(f"    {words_of(motors)}", flush=True)
        return answers

    def valley_of_the_stiffness(self, start: MotorValues) -> None:
        print("[버티는 힘] 버티는 힘(강성)을 정해 두고 나머지 넷을 찾음(답이 한 곳뿐인지 봄)")
        for stiffness in STIFFNESSES_TO_TRY:
            damping = start.damping_of_the_controller[0] * stiffness / start.stiffness[0]
            given = dataclasses.replace(
                start,
                stiffness=(stiffness,) * len(start.stiffness),
                damping_of_the_controller=(damping,) * len(start.damping_of_the_controller),
            )
            motors = motors_that_fit(self.replay_to_find, STIFFNESS_IS_GIVEN, given)
            row = self.measure("stiffness", STIFFNESS_IS_GIVEN.name, STIFFNESS_IS_GIVEN.number_of_values() + 1, motors)
            print(
                f"  {stiffness:5.0f} Nm/rad | {row.degrees_where_it_was_found:.3f} / "
                f"{row.degrees_where_it_was_checked:.3f}도",
                flush=True,
            )


def still_moments_of(commands: numpy.ndarray, measured: numpy.ndarray) -> list[slice]:
    """명령도 각도도 움직이지 않은 짧은 때들. 쉬는 자세(어깨를 다 접음)는 뺀다."""
    largest = numpy.deg2rad(LARGEST_CHANGE_WHILE_STILL_IN_DEGREES)
    shoulder = NAMES_OF_THE_ARM_JOINTS.index("shoulder_lift")
    moments = []
    step = 0
    while step + STEPS_OF_A_STILL_MOMENT <= len(commands):
        moment = slice(step, step + STEPS_OF_A_STILL_MOMENT)
        changes = numpy.ptp(numpy.concatenate([commands[moment], measured[moment]], axis=1), axis=0)
        arm_is_still = numpy.all(changes[:NUMBER_OF_ARM_JOINTS] < largest) and numpy.all(
            changes[len(NAMES_OF_THE_ARM_JOINTS) :][:NUMBER_OF_ARM_JOINTS] < largest
        )
        if not arm_is_still:
            step += 1
            continue
        if numpy.rad2deg(measured[step, shoulder]) > SHOULDER_ANGLE_OF_THE_RESTING_POSE_IN_DEGREES:
            moments.append(moment)
        step += STEPS_OF_A_STILL_MOMENT
    return moments


def say_the_stiffness_from_the_droop(replays: list[ReplayOfTheRecords]) -> None:
    """버티는 힘 = 중력의 토크 ÷ 처진 각도. 마찰이 처짐을 양쪽으로 흔들므로 여러 때의 평균으로 셈한다."""
    model = model_of_the_arm_alone()
    data = mujoco.MjData(model)
    torques = []
    droops = []
    for replay in replays:
        for record in replay.records:
            for moment in still_moments_of(record.commands, record.measured):
                data.qpos[:] = record.measured[moment].mean(axis=0)
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                torques.append(data.qfrc_bias.copy())
                droops.append((record.commands[moment] - record.measured[moment]).mean(axis=0))
    mean_torque = numpy.mean(torques, axis=0)
    mean_droop = numpy.mean(droops, axis=0)
    print(f"[처짐] 팔이 멈춰 있던 때 {len(torques)}번의 평균(찾은 값을 쓰지 않은 셈)")
    for name in NAMES_OF_THE_JOINTS_THAT_CARRY_WEIGHT:
        joint = NAMES_OF_THE_ARM_JOINTS.index(name)
        degrees = abs(numpy.rad2deg(mean_droop[joint]))
        stiffness = mean_torque[joint] / mean_droop[joint]
        print(
            f"  {name}: 받치는 토크 {abs(mean_torque[joint]):.3f}Nm, 처진 각도 {degrees:.2f}도 "
            f"→ 버티는 힘 {stiffness:.1f} Nm/rad",
            flush=True,
        )


def save_the_table(rows: list[RowOfTheTable], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(RowOfTheTable.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(dataclasses.asdict(row))


def draw_an_episode(replay: ReplayOfTheRecords, motors: MotorValues, path: Path) -> None:
    """확인하는 쪽의 첫 에피소드에서, 명령과 실제 각도와 두 시뮬레이션의 각도."""
    record = replay.records[0]
    with_the_robot_file = replay.angles_with(MOTORS_OF_THE_ROBOT_FILE)[0]
    with_the_records = replay.angles_with(motors)[0]
    seconds = numpy.arange(len(record.commands)) / CONTROL_STEPS_PER_SECOND
    figure, axes = pyplot.subplots(NUMBER_OF_ARM_JOINTS, 2, figsize=(12.0, 12.5), sharex=True)
    for joint in range(NUMBER_OF_ARM_JOINTS):
        measured = numpy.rad2deg(record.measured[:, joint])
        left, right = axes[joint]
        left.plot(seconds, numpy.rad2deg(record.commands[:, joint]), color="0.6", linewidth=1.0, label="command")
        left.plot(seconds, measured, color="#1baf7a", linewidth=2.4, label="real arm")
        left.plot(
            seconds, numpy.rad2deg(with_the_robot_file[:, joint]), color="#e34948", linewidth=1.1, label="robot file"
        )
        left.plot(
            seconds, numpy.rad2deg(with_the_records[:, joint]), color="#2a78d6", linewidth=1.1, label="from the records"
        )
        left.set_ylabel(f"{NAMES_OF_THE_ARM_JOINTS[joint]} (deg)")
        right.plot(seconds, numpy.rad2deg(with_the_robot_file[:, joint]) - measured, color="#e34948", linewidth=1.1)
        right.plot(seconds, numpy.rad2deg(with_the_records[:, joint]) - measured, color="#2a78d6", linewidth=1.1)
        right.axhline(0.0, color="0.6", linewidth=0.8)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=4, fontsize=9, frameon=False)
    axes[0, 0].set_title(f"episode {record.number_of_the_episode}: angle")
    axes[0, 1].set_title("simulation - real arm (deg)")
    axes[-1, 0].set_xlabel("seconds")
    axes[-1, 1].set_xlabel("seconds")
    finish_the_picture(figure, path)


def draw_the_errors(rows: list[RowOfTheTable], path: Path) -> None:
    """왼쪽은 모양마다의 오차, 오른쪽은 버티는 힘을 정해 두었을 때의 오차."""
    figure, (left, right) = pyplot.subplots(1, 2, figsize=(15.0, 4.6), width_ratios=(1.9, 1.0))
    bars = [row for row in rows if row.part in ("robot file", "other file", "shape")]
    places = numpy.arange(len(bars))
    left.bar(
        places - 0.2,
        [row.degrees_where_it_was_found for row in bars],
        0.38,
        color="#86b6ef",
        label="episodes used to find the motors",
    )
    left.bar(
        places + 0.2,
        [row.degrees_where_it_was_checked for row in bars],
        0.38,
        color="#2a78d6",
        label="episodes held out",
    )
    for place, row in zip(places, bars, strict=True):
        height = row.degrees_where_it_was_checked
        left.text(place + 0.2, height + 0.04, f"{height:.2f}", ha="center")
    left.set_xticks(places, [f"{row.name}\n({row.numbers_found} numbers)" for row in bars], fontsize=8)
    left.set_ylabel("error of the five joints (deg, RMS)")
    left.legend(fontsize=8)
    valley = [row for row in rows if row.part == "stiffness"]
    stiffnesses = [row.stiffness for row in valley]
    right.plot(stiffnesses, [row.degrees_where_it_was_checked for row in valley], color="#2a78d6", marker="o")
    right.axvline(MOTORS_OF_THE_ROBOT_FILE.stiffness[0], color="#e34948", linestyle="--", label="robot file (998)")
    right.set_xscale("log")
    right.set_ylim(bottom=0.0)
    right.set_xlabel("stiffness that was given (Nm/rad)")
    right.set_ylabel("error, held out (deg, RMS)")
    right.legend(fontsize=8)
    finish_the_picture(figure, path)


def finish_the_picture(figure: pyplot.Figure, path: Path) -> None:
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="0.9")
        axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    pyplot.close(figure)


def say_the_judgment(before: RowOfTheTable, after: RowOfTheTable) -> None:
    share = after.degrees_where_it_was_checked / before.degrees_where_it_was_checked
    error_of_the_hand = after.hand_in_centimeters_where_it_was_checked
    print("[판정] 값을 찾는 데 쓰지 않은 에피소드에서")
    print(
        f"  1. 각도 오차 {before.degrees_where_it_was_checked:.2f}도 → {after.degrees_where_it_was_checked:.2f}도"
        f"({share * PERCENT:.0f}%. 기준 {LARGEST_SHARE_OF_THE_ERROR * PERCENT:.0f}% 이하): "
        f"{word_of_the_judgment(passes=share <= LARGEST_SHARE_OF_THE_ERROR)}"
    )
    print(
        f"  2. 손끝의 자리 오차 {before.hand_in_centimeters_where_it_was_checked:.2f}cm → {error_of_the_hand:.2f}cm"
        f"(기준 {LARGEST_ERROR_OF_THE_HAND_IN_CENTIMETERS:.1f}cm 이하): "
        f"{word_of_the_judgment(passes=error_of_the_hand <= LARGEST_ERROR_OF_THE_HAND_IN_CENTIMETERS)}"
    )


def word_of_the_judgment(*, passes: bool) -> str:
    if passes:
        return "통과"
    return "떨어짐"


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 팔의 기록에서 모터의 값을 찾는다.")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=None, help="다시 돌리기에 쓸 CPU 스레드의 수")
    arguments = parser.parse_args()
    folder = arguments.output_folder
    folder.mkdir(parents=True, exist_ok=True)

    work = Identification(arguments.threads)
    before = work.robot_files()
    alike = work.motors_with_the_delay_to_use()
    answers = work.shapes(alike)
    work.valley_of_the_stiffness(alike)
    say_the_stiffness_from_the_droop([work.replay_to_find, work.replay_to_check])

    chosen = answers[OWN_FRICTION.name]
    after = next(row for row in work.rows if row.part == "shape" and row.name == OWN_FRICTION.name)
    other_half = motors_that_fit(work.replay_to_check, OWN_FRICTION, alike)
    print(f"[다른 쪽] 확인하는 쪽의 기록에서 같은 방법으로 찾은 값\n    {words_of(other_half)}", flush=True)
    say_the_judgment(before, after)

    delay = round(milliseconds_of(chosen.physics_steps_of_the_delay), 1)
    facts = {"found_in": "the first half of the records", "delay_in_milliseconds": delay}
    save_the_motors(chosen, folder / NAME_OF_THE_MOTORS, facts)
    facts = {"found_in": "the second half of the records", "delay_in_milliseconds": delay}
    save_the_motors(other_half, folder / NAME_OF_THE_MOTORS_OF_THE_OTHER_HALF, facts)
    save_the_table(work.rows, folder / NAME_OF_THE_TABLE)
    draw_an_episode(work.replay_to_check, chosen, folder / NAME_OF_THE_PICTURE_OF_AN_EPISODE)
    draw_the_errors(work.rows, folder / NAME_OF_THE_PICTURE_OF_THE_ERRORS)
    print(f"[저장] {folder}: 모터 값 둘, 표 하나, 그림 둘")


if __name__ == "__main__":
    main()
