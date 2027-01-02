"""ALLEX 오른팔의 토크 제어를 여덟 가지로 평가한다. 합격 기준은 평가하기 전에 정했고, 이론식으로 계산한 값을 근거로
삼았다.

  1. 중력 보상         중력을 보상하는 비율을 0, 0.5, 0.8, 1, 1.2로 바꾸고 2초 동안 관찰한다.
                       기준: 비율이 1이면 손이 1mm보다 많이 움직이지 않는다. 비율이 0이면 10cm 넘게 떨어진다.
  2. 강성              손을 20N으로 민다. 기준: 마찰이 없을 때 밀려난 거리와 힘/강성의 차이가 1% 이내다.
  3. 감쇠비            손을 밀다가 놓는다. 기준: 목표를 지나친 양과 2차 시스템의 식 exp(-πζ/√(1-ζ²))의 차이가 5%포인트
     이내다.
  4. 모르는 짐         모델에 없는 짐을 손에 단다. 기준: 처진 거리와 무게/강성의 차이가 1% 이내다.
  5. 벽에 닿기         벽 안쪽 3cm를 목표로 준다. 기준: 벽을 미는 힘과 강성×(목표-손)의 차이가 5% 이내다.
  6. 힘 제어           정해 둔 힘으로 벽을 민다. 기준: 마지막 1초의 평균 힘과 정해 둔 힘의 차이가 5% 이내다.
  7. 원 따라가기       반지름 8cm의 원을 4초에 한 바퀴 돈다. 기준: 중력을 보상하면 보상하지 않을 때보다 오차가 작다.
  8. 제어 주기         같은 임피던스 제어를 1초에 500, 250, 125, 63, 31번 계산한다. 기준은 없고 측정한 값만 기록한다.

실행: python measure_allex_torque_control.py
        --allex-scene <allex_model/mjcf/scene.xml> --output-directory <폴더>
"""

import argparse
import csv
import math
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy
from allex_torque_control import AllexRightArm, ImpedanceSettings

TABLE_NAME = "torque_control_of_the_allex_arm.csv"
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0
STEPS_PER_SECOND = 500

GRAVITY_COMPENSATION_RATIOS = (0.0, 0.5, 0.8, 1.0, 1.2)
GRAVITY_TEST_DURATION_S = 2.0
MAX_MOVEMENT_WITH_COMPENSATION_CM = 0.1
MIN_FALL_WITHOUT_COMPENSATION_CM = 10.0

PUSH_FORCE_N = 20.0
STIFFNESSES = (200.0, 500.0, 1000.0, 2000.0)
SETTLING_DURATION_S = 3.0
MAX_DEFLECTION_ERROR_PERCENT = 1.0

DEFAULT_STIFFNESS = 500.0
DAMPING_RATIOS = (0.2, 0.4, 0.7, 1.0)
MAX_OVERSHOOT_ERROR_POINTS = 5.0
CRITICAL_DAMPING_RATIO = 1.0

HAND_LOADS_KG = (0.5, 1.0, 2.0)
GRAVITY_MPS2 = 9.81

WALL_DISTANCE_M = 0.20
APPROACH_SPEED_MPS = 0.05
TARGET_DEPTH_IN_WALL_M = 0.03
WALL_STIFFNESSES = (200.0, 500.0, 1000.0, 5000.0)
MAX_FORCE_ERROR_PERCENT = 5.0

DESIRED_FORCES_N = (5.0, 10.0, 20.0)
FORCE_CONTROL_DURATION_S = 6.0
FORCE_INTEGRAL_GAIN = 4.0
FORCE_CONTROL_STIFFNESS = 500.0

CIRCLE_RADIUS_M = 0.08
CIRCLE_PERIOD_S = 4.0
TRACKED_CIRCLE_COUNT = 2
CIRCLE_STIFFNESSES = (200.0, 1000.0)

CONTROL_INTERVALS_IN_STEPS = (1, 2, 4, 8, 16)
SHAKING_TEST_DURATION_S = 2.0


@dataclass(frozen=True)
class Measurement:
    """표의 한 줄. expected_value는 이론식으로 계산한 값이고, 없으면 빈칸이다."""

    experiment: str
    condition: str
    measured_value: float
    unit: str
    expected_value: float | str
    criterion: str
    verdict: str


def format_yes_or_no(*, is_true: bool) -> str:
    if is_true:
        return "yes"
    return "no"


def compute_difference_percent(measured: float, expected: float) -> float:
    return abs(measured - expected) / abs(expected) * PERCENT


def run_controller(
    duration_s: float, arm: AllexRightArm, compute_torques: Callable[[], numpy.ndarray], push_force_n: float = 0.0
) -> None:
    """주어진 시간 동안 스텝마다 토크를 새로 계산해서 실행한다. push_force_n은 손을 뒤(-x)로 미는 힘이다."""
    push_force = numpy.array([-push_force_n, 0.0, 0.0])
    for _ in range(round(duration_s * STEPS_PER_SECOND)):
        arm.step(compute_torques(), push_force)


def make_hold_torque_function(arm: AllexRightArm, settings: ImpedanceSettings) -> Callable[[], numpy.ndarray]:
    target_position = arm.initial_hand_position

    def compute_torques() -> numpy.ndarray:
        return arm.compute_impedance_torques(target_position, settings)

    return compute_torques


def compute_hand_movement_cm(arm: AllexRightArm) -> numpy.ndarray:
    return (arm.get_hand_position() - arm.initial_hand_position) * CENTIMETERS_PER_METER


def measure_gravity_compensation(scene: Path) -> list[Measurement]:
    rows = []
    arm = AllexRightArm(scene)
    for ratio in GRAVITY_COMPENSATION_RATIOS:
        arm.reset()
        for _ in range(round(GRAVITY_TEST_DURATION_S * STEPS_PER_SECOND)):
            arm.step(ratio * arm.compute_gravity_torques())
        movement_cm = float(numpy.linalg.norm(compute_hand_movement_cm(arm)))
        criterion = ""
        is_passed_text = ""
        if ratio == 1.0:
            criterion = f"<= {MAX_MOVEMENT_WITH_COMPENSATION_CM} cm"
            is_passed_text = format_yes_or_no(is_true=movement_cm <= MAX_MOVEMENT_WITH_COMPENSATION_CM)
        if ratio == 0.0:
            criterion = f">= {MIN_FALL_WITHOUT_COMPENSATION_CM} cm"
            is_passed_text = format_yes_or_no(is_true=movement_cm >= MIN_FALL_WITHOUT_COMPENSATION_CM)
        rows.append(Measurement("1 gravity", f"share {ratio}", movement_cm, "cm moved", "", criterion, is_passed_text))
    return rows


def measure_stiffness(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {MAX_DEFLECTION_ERROR_PERCENT}%"
    for has_friction, condition_name in ((False, "no friction"), (True, "friction")):
        arm = AllexRightArm(scene, has_joint_friction=has_friction)
        for stiffness in STIFFNESSES:
            arm.reset()
            compute_torques = make_hold_torque_function(arm, ImpedanceSettings(stiffness))
            run_controller(SETTLING_DURATION_S, arm, compute_torques, PUSH_FORCE_N)
            deflection_cm = -float(compute_hand_movement_cm(arm)[0])
            expected = PUSH_FORCE_N / stiffness * CENTIMETERS_PER_METER
            condition = f"{stiffness:.0f} N/m, {condition_name}"
            if has_friction:
                rows.append(Measurement("2 stiffness", condition, deflection_cm, "cm back", expected, "", ""))
                run_controller(SETTLING_DURATION_S, arm, compute_torques)
                remaining_deflection_cm = -float(compute_hand_movement_cm(arm)[0])
                rows.append(
                    Measurement(
                        "2 stiffness", condition + ", released", remaining_deflection_cm, "cm left", 0.0, "", ""
                    )
                )
                continue
            is_close = compute_difference_percent(deflection_cm, expected) <= MAX_DEFLECTION_ERROR_PERCENT
            is_passed_text = format_yes_or_no(is_true=is_close)
            rows.append(
                Measurement("2 stiffness", condition, deflection_cm, "cm back", expected, criterion, is_passed_text)
            )
    return rows


def compute_theoretical_overshoot_percent(damping_ratio: float) -> float:
    if damping_ratio >= CRITICAL_DAMPING_RATIO:
        return 0.0
    return PERCENT * math.exp(-math.pi * damping_ratio / math.sqrt(1.0 - damping_ratio**2))


def measure_damping(scene: Path) -> list[Measurement]:
    """감쇠비 1로 제어하면서 손을 밀어 멈추게 한 다음, 감쇠비를 바꿔서 손을 놓는다."""
    rows = []
    criterion = f"within {MAX_OVERSHOOT_ERROR_POINTS} points"
    arm = AllexRightArm(scene, has_joint_friction=False)
    for damping_ratio in DAMPING_RATIOS:
        arm.reset()
        compute_settling_torques = make_hold_torque_function(arm, ImpedanceSettings(DEFAULT_STIFFNESS))
        run_controller(SETTLING_DURATION_S, arm, compute_settling_torques, PUSH_FORCE_N)
        deflection_cm = -float(compute_hand_movement_cm(arm)[0])
        compute_torques = make_hold_torque_function(arm, ImpedanceSettings(DEFAULT_STIFFNESS, damping_ratio))
        max_forward_movement_cm = 0.0
        for _ in range(round(SETTLING_DURATION_S * STEPS_PER_SECOND)):
            arm.step(compute_torques())
            max_forward_movement_cm = max(max_forward_movement_cm, float(compute_hand_movement_cm(arm)[0]))
        overshoot = max_forward_movement_cm / deflection_cm * PERCENT
        expected = compute_theoretical_overshoot_percent(damping_ratio)
        is_passed_text = format_yes_or_no(is_true=abs(overshoot - expected) <= MAX_OVERSHOOT_ERROR_POINTS)
        condition = f"damping ratio {damping_ratio}"
        rows.append(Measurement("3 damping", condition, overshoot, "% overshoot", expected, criterion, is_passed_text))
    return rows


def measure_unknown_load(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {MAX_DEFLECTION_ERROR_PERCENT}%"
    for load_kg in HAND_LOADS_KG:
        arm = AllexRightArm(scene, has_joint_friction=False, hand_load_kg=load_kg)
        run_controller(SETTLING_DURATION_S, arm, make_hold_torque_function(arm, ImpedanceSettings(DEFAULT_STIFFNESS)))
        sag_cm = -float(compute_hand_movement_cm(arm)[2])
        expected = load_kg * GRAVITY_MPS2 / DEFAULT_STIFFNESS * CENTIMETERS_PER_METER
        is_passed_text = format_yes_or_no(
            is_true=compute_difference_percent(sag_cm, expected) <= MAX_DEFLECTION_ERROR_PERCENT
        )
        condition = f"{load_kg} kg, {DEFAULT_STIFFNESS:.0f} N/m"
        rows.append(Measurement("4 unknown load", condition, sag_cm, "cm sag", expected, criterion, is_passed_text))
    return rows


def approach_wall(arm: AllexRightArm, settings: ImpedanceSettings) -> numpy.ndarray:
    """목표를 앞으로 천천히 옮겨서 손이 벽에 닿게 하고, 닿은 시점의 손 위치를 반환한다."""
    target_position = arm.initial_hand_position.copy()
    while arm.compute_wall_force_n() <= 0.0:
        target_position[0] += APPROACH_SPEED_MPS / STEPS_PER_SECOND
        arm.step(arm.compute_impedance_torques(target_position, settings))
        if target_position[0] > arm.initial_hand_position[0] + WALL_DISTANCE_M:
            message = "손이 벽에 닿지 않았습니다."
            raise RuntimeError(message)
    return arm.get_hand_position()


def measure_wall_contact_force(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {MAX_FORCE_ERROR_PERCENT}%"
    arm = AllexRightArm(scene, has_joint_friction=False, wall_distance_m=WALL_DISTANCE_M)
    for stiffness in WALL_STIFFNESSES:
        arm.reset()
        settings = ImpedanceSettings(stiffness)
        target_position = approach_wall(arm, settings) + numpy.array([TARGET_DEPTH_IN_WALL_M, 0.0, 0.0])
        max_force_n = 0.0
        forces = []
        for _ in range(round(SETTLING_DURATION_S * STEPS_PER_SECOND)):
            arm.step(arm.compute_impedance_torques(target_position, settings))
            forces.append(arm.compute_wall_force_n())
            max_force_n = max(max_force_n, forces[-1])
        steady_force_n = float(numpy.mean(forces[-STEPS_PER_SECOND:]))
        expected = stiffness * float(target_position[0] - arm.get_hand_position()[0])
        is_passed_text = format_yes_or_no(
            is_true=compute_difference_percent(steady_force_n, expected) <= MAX_FORCE_ERROR_PERCENT
        )
        condition = f"{stiffness:.0f} N/m, target 3 cm inside"
        rows.append(
            Measurement("5 wall", condition, steady_force_n, "N on the wall", expected, criterion, is_passed_text)
        )
        rows.append(Measurement("5 wall", condition, max_force_n, "N at most", "", "", ""))
    return rows


def measure_force_control(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {MAX_FORCE_ERROR_PERCENT}%"
    arm = AllexRightArm(scene, wall_distance_m=WALL_DISTANCE_M)
    settings = ImpedanceSettings(FORCE_CONTROL_STIFFNESS)
    for desired_force_n in DESIRED_FORCES_N:
        for integral_gain, condition_name in ((0.0, "no sum of the error"), (FORCE_INTEGRAL_GAIN, "sum of the error")):
            arm.reset()
            target_position = approach_wall(arm, settings)
            arm.force_error_integral = 0.0
            forces = []
            for _ in range(round(FORCE_CONTROL_DURATION_S * STEPS_PER_SECOND)):
                arm.step(arm.compute_force_control_torques(desired_force_n, target_position, settings, integral_gain))
                forces.append(arm.compute_wall_force_n())
            steady_force_n = float(numpy.mean(forces[-STEPS_PER_SECOND:]))
            condition = f"{desired_force_n:.0f} N, {condition_name}"
            if integral_gain == 0.0:
                rows.append(
                    Measurement("6 force control", condition, steady_force_n, "N on the wall", desired_force_n, "", "")
                )
                continue
            is_passed_text = format_yes_or_no(
                is_true=compute_difference_percent(steady_force_n, desired_force_n) <= MAX_FORCE_ERROR_PERCENT
            )
            rows.append(
                Measurement(
                    "6 force control",
                    condition,
                    steady_force_n,
                    "N on the wall",
                    desired_force_n,
                    criterion,
                    is_passed_text,
                )
            )
    return rows


def compute_circle_position(start_position: numpy.ndarray, duration_s: float) -> numpy.ndarray:
    """시작점에서 출발해서, 좌우와 위아래로 이루어진 평면에서 도는 원 위의 위치."""
    angle_rad = 2.0 * math.pi * duration_s / CIRCLE_PERIOD_S
    return start_position + CIRCLE_RADIUS_M * numpy.array([0.0, math.sin(angle_rad), 1.0 - math.cos(angle_rad)])


def measure_circle_tracking(scene: Path) -> list[Measurement]:
    rows = []
    arm = AllexRightArm(scene)
    for stiffness in CIRCLE_STIFFNESSES:
        tracking_errors_by_ratio = {}
        for ratio in (0.0, 1.0):
            arm.reset()
            settings = ImpedanceSettings(stiffness, gravity_compensation_ratio=ratio)
            squared_errors = []
            for step_index in range(round(TRACKED_CIRCLE_COUNT * CIRCLE_PERIOD_S * STEPS_PER_SECOND)):
                target_position = compute_circle_position(arm.initial_hand_position, step_index / STEPS_PER_SECOND)
                arm.step(arm.compute_impedance_torques(target_position, settings))
                squared_errors.append(float(numpy.sum((target_position - arm.get_hand_position()) ** 2)))
            tracking_errors_by_ratio[ratio] = math.sqrt(float(numpy.mean(squared_errors))) * CENTIMETERS_PER_METER
        condition_name = f"{stiffness:.0f} N/m"
        without_compensation, with_compensation = tracking_errors_by_ratio[0.0], tracking_errors_by_ratio[1.0]
        rows.append(
            Measurement("7 circle", condition_name + ", no gravity help", without_compensation, "cm RMS", "", "", "")
        )
        is_passed_text = format_yes_or_no(is_true=with_compensation < without_compensation)
        rows.append(
            Measurement(
                "7 circle",
                condition_name + ", gravity help",
                with_compensation,
                "cm RMS",
                "",
                "smaller",
                is_passed_text,
            )
        )
    return rows


def measure_control_rate(scene: Path) -> list[Measurement]:
    """토크를 몇 스텝마다 한 번만 새로 계산하고, 그 사이에는 그대로 유지한다. 손을 밀었다가 놓은 뒤 떨리는지 본다."""
    rows = []
    arm = AllexRightArm(scene, has_joint_friction=False)
    for stiffness in (DEFAULT_STIFFNESS, STIFFNESSES[-1]):
        for interval_steps in CONTROL_INTERVALS_IN_STEPS:
            arm.reset()
            compute_torques = make_hold_torque_function(arm, ImpedanceSettings(stiffness))
            hand_speeds = []
            held_torques = compute_torques()
            for step_index in range(round((SETTLING_DURATION_S + SHAKING_TEST_DURATION_S) * STEPS_PER_SECOND)):
                if step_index % interval_steps == 0:
                    held_torques = compute_torques()
                push_force_n = numpy.zeros(3)
                if step_index < STEPS_PER_SECOND:
                    push_force_n[0] = -PUSH_FORCE_N
                arm.step(held_torques, push_force_n)
                hand_speeds.append(float(numpy.linalg.norm(arm.compute_hand_velocity()[:3])))
            shaking_speed_mps = float(numpy.sqrt(numpy.mean(numpy.square(hand_speeds[-2 * STEPS_PER_SECOND :]))))
            condition = f"{stiffness:.0f} N/m, {STEPS_PER_SECOND / interval_steps:.0f} times a second"
            measured = shaking_speed_mps * CENTIMETERS_PER_METER
            rows.append(Measurement("8 rate", condition, measured, "cm/s left after 3 s", 0.0, "", ""))
    return rows


def print_rows(rows: list[Measurement]) -> None:
    for row in rows:
        expected = row.expected_value
        if isinstance(expected, float):
            expected = f"{expected:.3f}"
        print(
            f"  {row.experiment} | {row.condition} | {row.measured_value:.3f} {row.unit} | 이론값 {expected}"
            f" | 기준 {row.criterion} | {row.verdict}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ALLEX 오른팔의 토크 제어를 평가한다.")
    parser.add_argument("--allex-scene", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for run_measurement in (
        measure_gravity_compensation,
        measure_stiffness,
        measure_damping,
        measure_unknown_load,
        measure_wall_contact_force,
        measure_force_control,
        measure_circle_tracking,
        measure_control_rate,
    ):
        rows = run_measurement(arguments.allex_scene)
        print_rows(rows)
        all_rows.extend(rows)
    table_file = arguments.output_directory / TABLE_NAME
    with table_file.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow([field.name for field in fields(Measurement)])
        for row in all_rows:
            writer.writerow(astuple(row))
    judged_rows = [row for row in all_rows if row.verdict]
    passed_rows = [row for row in judged_rows if row.verdict == "yes"]
    print(f"[판정] 기준이 있는 항목 {len(judged_rows)}개 가운데 {len(passed_rows)}개 통과. 표: {table_file}")


if __name__ == "__main__":
    main()
