"""ALLEX 오른팔의 토크 제어를 여덟 가지로 잰다. 기준은 재기 전에 정했고, 기준의 근거는 식에서 나온 값이다.

  1. 중력 보상         보상하는 몫을 0, 0.5, 0.8, 1, 1.2로 두고 2초를 본다.
                       기준: 몫 1이면 손이 1mm 넘게 움직이지 않는다. 몫 0이면 10cm 넘게 떨어진다.
  2. 강성              손을 20N으로 민다. 기준: 마찰이 없을 때 물러난 거리가 힘/강성과 1% 안에서 같다.
  3. 감쇠비            밀던 것을 놓는다. 기준: 넘어간 양이 2차 계의 식 exp(-πζ/√(1-ζ²))과 5%포인트 안에서 같다.
  4. 모르는 짐         모델에 없는 짐을 손에 단다. 기준: 처진 거리가 무게/강성과 1% 안에서 같다.
  5. 벽에 닿기         벽 속 3cm를 목표로 준다. 기준: 벽을 미는 힘이 강성×(목표-손)과 5% 안에서 같다.
  6. 힘 제어           정한 힘으로 벽을 민다. 기준: 마지막 1초의 평균 힘이 정한 힘과 5% 안에서 같다.
  7. 원 따라가기       반지름 8cm의 원을 4초에 돈다. 기준: 중력을 보상하면 보상하지 않을 때보다 오차가 작다.
  8. 제어의 주기       같은 임피던스를 1초에 500, 250, 125, 63, 31번 계산한다. 기준 없음(잰 값을 적는다).

실행: python measure_the_torque_control_of_the_allex_arm.py
        --allex-scene <allex_model/mjcf/scene.xml> --output-folder <폴더>
"""

import argparse
import csv
import math
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy
from allex_arm_by_torque import RightArmOfAllex, SettingsOfTheImpedance

NAME_OF_THE_TABLE = "torque_control_of_the_allex_arm.csv"
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0
STEPS_PER_SECOND = 500

SHARES_OF_THE_GRAVITY = (0.0, 0.5, 0.8, 1.0, 1.2)
SECONDS_TO_WATCH_THE_GRAVITY = 2.0
MOST_MOVEMENT_WHEN_HELD_IN_CENTIMETERS = 0.1
LEAST_FALL_WITHOUT_HELP_IN_CENTIMETERS = 10.0

PUSH_IN_NEWTONS = 20.0
STIFFNESSES = (200.0, 500.0, 1000.0, 2000.0)
SECONDS_TO_SETTLE = 3.0
LARGEST_ERROR_OF_THE_STIFFNESS_IN_PERCENT = 1.0

STIFFNESS_FOR_THE_DAMPING = 500.0
DAMPING_RATIOS = (0.2, 0.4, 0.7, 1.0)
LARGEST_ERROR_OF_THE_OVERSHOOT_IN_POINTS = 5.0
RATIO_WITHOUT_OVERSHOOT = 1.0

LOADS_IN_KILOGRAMS = (0.5, 1.0, 2.0)
GRAVITY = 9.81

DISTANCE_OF_THE_WALL = 0.20
SPEED_TOWARDS_THE_WALL = 0.05
DEPTH_IN_THE_WALL = 0.03
STIFFNESSES_AT_THE_WALL = (200.0, 500.0, 1000.0, 5000.0)
LARGEST_ERROR_OF_A_FORCE_IN_PERCENT = 5.0

WANTED_FORCES = (5.0, 10.0, 20.0)
SECONDS_OF_THE_FORCE_CONTROL = 6.0
GAIN_OF_THE_SUM_OF_THE_FORCE_ERROR = 4.0
STIFFNESS_BESIDE_THE_FORCE = 500.0

RADIUS_OF_THE_CIRCLE = 0.08
SECONDS_OF_ONE_CIRCLE = 4.0
CIRCLES_TO_TRACK = 2
STIFFNESSES_ON_THE_CIRCLE = (200.0, 1000.0)

STEPS_BETWEEN_TWO_CALCULATIONS = (1, 2, 4, 8, 16)
SECONDS_TO_WATCH_THE_SHAKING = 2.0


@dataclass(frozen=True)
class Measurement:
    """표의 한 줄. expected는 식에서 나온 값이고, 없으면 빈칸이다."""

    experiment: str
    condition: str
    measured: float
    unit: str
    expected: float | str
    criterion: str
    passed: str


def yes_or_no(*, value: bool) -> str:
    if value:
        return "yes"
    return "no"


def difference_in_percent(measured: float, expected: float) -> float:
    return abs(measured - expected) / abs(expected) * PERCENT


def run_for(seconds: float, arm: RightArmOfAllex, torques: Callable[[], numpy.ndarray], push: float = 0.0) -> None:
    """주어진 시간 동안 스텝마다 토크를 새로 셈해 돌린다. push는 손을 뒤(-x)로 미는 힘이다."""
    force = numpy.array([-push, 0.0, 0.0])
    for _ in range(round(seconds * STEPS_PER_SECOND)):
        arm.step(torques(), force)


def hold_at_the_start(arm: RightArmOfAllex, settings: SettingsOfTheImpedance) -> Callable[[], numpy.ndarray]:
    target = arm.place_of_the_hand_at_the_start

    def torques() -> numpy.ndarray:
        return arm.torques_of_the_impedance(target, settings)

    return torques


def movement_in_centimeters(arm: RightArmOfAllex) -> numpy.ndarray:
    return (arm.place_of_the_hand() - arm.place_of_the_hand_at_the_start) * CENTIMETERS_PER_METER


def measure_the_gravity_compensation(scene: Path) -> list[Measurement]:
    rows = []
    arm = RightArmOfAllex(scene)
    for share in SHARES_OF_THE_GRAVITY:
        arm.restart()
        for _ in range(round(SECONDS_TO_WATCH_THE_GRAVITY * STEPS_PER_SECOND)):
            arm.step(share * arm.torques_that_hold_the_gravity())
        moved = float(numpy.linalg.norm(movement_in_centimeters(arm)))
        criterion = ""
        passed = ""
        if share == 1.0:
            criterion = f"<= {MOST_MOVEMENT_WHEN_HELD_IN_CENTIMETERS} cm"
            passed = yes_or_no(value=moved <= MOST_MOVEMENT_WHEN_HELD_IN_CENTIMETERS)
        if share == 0.0:
            criterion = f">= {LEAST_FALL_WITHOUT_HELP_IN_CENTIMETERS} cm"
            passed = yes_or_no(value=moved >= LEAST_FALL_WITHOUT_HELP_IN_CENTIMETERS)
        rows.append(Measurement("1 gravity", f"share {share}", moved, "cm moved", "", criterion, passed))
    return rows


def measure_the_stiffness(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {LARGEST_ERROR_OF_THE_STIFFNESS_IN_PERCENT}%"
    for with_friction, name in ((False, "no friction"), (True, "friction")):
        arm = RightArmOfAllex(scene, with_joint_friction=with_friction)
        for stiffness in STIFFNESSES:
            arm.restart()
            torques = hold_at_the_start(arm, SettingsOfTheImpedance(stiffness))
            run_for(SECONDS_TO_SETTLE, arm, torques, PUSH_IN_NEWTONS)
            pushed_back = -float(movement_in_centimeters(arm)[0])
            expected = PUSH_IN_NEWTONS / stiffness * CENTIMETERS_PER_METER
            condition = f"{stiffness:.0f} N/m, {name}"
            if with_friction:
                rows.append(Measurement("2 stiffness", condition, pushed_back, "cm back", expected, "", ""))
                run_for(SECONDS_TO_SETTLE, arm, torques)
                left = -float(movement_in_centimeters(arm)[0])
                rows.append(Measurement("2 stiffness", condition + ", released", left, "cm left", 0.0, "", ""))
                continue
            close = difference_in_percent(pushed_back, expected) <= LARGEST_ERROR_OF_THE_STIFFNESS_IN_PERCENT
            passed = yes_or_no(value=close)
            rows.append(Measurement("2 stiffness", condition, pushed_back, "cm back", expected, criterion, passed))
    return rows


def overshoot_of_the_formula(damping_ratio: float) -> float:
    if damping_ratio >= RATIO_WITHOUT_OVERSHOOT:
        return 0.0
    return PERCENT * math.exp(-math.pi * damping_ratio / math.sqrt(1.0 - damping_ratio**2))


def measure_the_damping(scene: Path) -> list[Measurement]:
    """감쇠비 1로 밀려 멈추게 한 뒤, 감쇠비를 바꾸면서 놓는다."""
    rows = []
    criterion = f"within {LARGEST_ERROR_OF_THE_OVERSHOOT_IN_POINTS} points"
    arm = RightArmOfAllex(scene, with_joint_friction=False)
    for damping_ratio in DAMPING_RATIOS:
        arm.restart()
        quiet = hold_at_the_start(arm, SettingsOfTheImpedance(STIFFNESS_FOR_THE_DAMPING))
        run_for(SECONDS_TO_SETTLE, arm, quiet, PUSH_IN_NEWTONS)
        pushed_back = -float(movement_in_centimeters(arm)[0])
        torques = hold_at_the_start(arm, SettingsOfTheImpedance(STIFFNESS_FOR_THE_DAMPING, damping_ratio))
        farthest_ahead = 0.0
        for _ in range(round(SECONDS_TO_SETTLE * STEPS_PER_SECOND)):
            arm.step(torques())
            farthest_ahead = max(farthest_ahead, float(movement_in_centimeters(arm)[0]))
        overshoot = farthest_ahead / pushed_back * PERCENT
        expected = overshoot_of_the_formula(damping_ratio)
        passed = yes_or_no(value=abs(overshoot - expected) <= LARGEST_ERROR_OF_THE_OVERSHOOT_IN_POINTS)
        condition = f"damping ratio {damping_ratio}"
        rows.append(Measurement("3 damping", condition, overshoot, "% overshoot", expected, criterion, passed))
    return rows


def measure_an_unknown_load(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {LARGEST_ERROR_OF_THE_STIFFNESS_IN_PERCENT}%"
    for load in LOADS_IN_KILOGRAMS:
        arm = RightArmOfAllex(scene, with_joint_friction=False, load_in_the_hand_in_kilograms=load)
        run_for(SECONDS_TO_SETTLE, arm, hold_at_the_start(arm, SettingsOfTheImpedance(STIFFNESS_FOR_THE_DAMPING)))
        sag = -float(movement_in_centimeters(arm)[2])
        expected = load * GRAVITY / STIFFNESS_FOR_THE_DAMPING * CENTIMETERS_PER_METER
        passed = yes_or_no(value=difference_in_percent(sag, expected) <= LARGEST_ERROR_OF_THE_STIFFNESS_IN_PERCENT)
        condition = f"{load} kg, {STIFFNESS_FOR_THE_DAMPING:.0f} N/m"
        rows.append(Measurement("4 unknown load", condition, sag, "cm sag", expected, criterion, passed))
    return rows


def touch_the_wall(arm: RightArmOfAllex, settings: SettingsOfTheImpedance) -> numpy.ndarray:
    """목표를 앞으로 천천히 옮겨 손이 벽에 닿게 하고, 닿은 때의 손의 자리를 돌려준다."""
    target = arm.place_of_the_hand_at_the_start.copy()
    while arm.force_on_the_wall() <= 0.0:
        target[0] += SPEED_TOWARDS_THE_WALL / STEPS_PER_SECOND
        arm.step(arm.torques_of_the_impedance(target, settings))
        if target[0] > arm.place_of_the_hand_at_the_start[0] + DISTANCE_OF_THE_WALL:
            message = "손이 벽에 닿지 않았습니다."
            raise RuntimeError(message)
    return arm.place_of_the_hand()


def measure_the_force_at_a_wall(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {LARGEST_ERROR_OF_A_FORCE_IN_PERCENT}%"
    arm = RightArmOfAllex(
        scene, with_joint_friction=False, distance_of_a_wall_in_front_of_the_hand=DISTANCE_OF_THE_WALL
    )
    for stiffness in STIFFNESSES_AT_THE_WALL:
        arm.restart()
        settings = SettingsOfTheImpedance(stiffness)
        target = touch_the_wall(arm, settings) + numpy.array([DEPTH_IN_THE_WALL, 0.0, 0.0])
        largest = 0.0
        forces = []
        for _ in range(round(SECONDS_TO_SETTLE * STEPS_PER_SECOND)):
            arm.step(arm.torques_of_the_impedance(target, settings))
            forces.append(arm.force_on_the_wall())
            largest = max(largest, forces[-1])
        steady = float(numpy.mean(forces[-STEPS_PER_SECOND:]))
        expected = stiffness * float(target[0] - arm.place_of_the_hand()[0])
        passed = yes_or_no(value=difference_in_percent(steady, expected) <= LARGEST_ERROR_OF_A_FORCE_IN_PERCENT)
        condition = f"{stiffness:.0f} N/m, target 3 cm inside"
        rows.append(Measurement("5 wall", condition, steady, "N on the wall", expected, criterion, passed))
        rows.append(Measurement("5 wall", condition, largest, "N at most", "", "", ""))
    return rows


def measure_the_force_control(scene: Path) -> list[Measurement]:
    rows = []
    criterion = f"within {LARGEST_ERROR_OF_A_FORCE_IN_PERCENT}%"
    arm = RightArmOfAllex(scene, distance_of_a_wall_in_front_of_the_hand=DISTANCE_OF_THE_WALL)
    settings = SettingsOfTheImpedance(STIFFNESS_BESIDE_THE_FORCE)
    for wanted in WANTED_FORCES:
        for gain, name in ((0.0, "no sum of the error"), (GAIN_OF_THE_SUM_OF_THE_FORCE_ERROR, "sum of the error")):
            arm.restart()
            target = touch_the_wall(arm, settings)
            arm.sum_of_the_force_error = 0.0
            forces = []
            for _ in range(round(SECONDS_OF_THE_FORCE_CONTROL * STEPS_PER_SECOND)):
                arm.step(arm.torques_that_push_with(wanted, target, settings, gain))
                forces.append(arm.force_on_the_wall())
            steady = float(numpy.mean(forces[-STEPS_PER_SECOND:]))
            condition = f"{wanted:.0f} N, {name}"
            if gain == 0.0:
                rows.append(Measurement("6 force control", condition, steady, "N on the wall", wanted, "", ""))
                continue
            passed = yes_or_no(value=difference_in_percent(steady, wanted) <= LARGEST_ERROR_OF_A_FORCE_IN_PERCENT)
            rows.append(Measurement("6 force control", condition, steady, "N on the wall", wanted, criterion, passed))
    return rows


def place_on_the_circle(start: numpy.ndarray, seconds: float) -> numpy.ndarray:
    """시작점에서 출발해 좌우·위아래의 면에서 도는 원."""
    turn = 2.0 * math.pi * seconds / SECONDS_OF_ONE_CIRCLE
    return start + RADIUS_OF_THE_CIRCLE * numpy.array([0.0, math.sin(turn), 1.0 - math.cos(turn)])


def measure_the_circle(scene: Path) -> list[Measurement]:
    rows = []
    arm = RightArmOfAllex(scene)
    for stiffness in STIFFNESSES_ON_THE_CIRCLE:
        errors_by_share = {}
        for share in (0.0, 1.0):
            arm.restart()
            settings = SettingsOfTheImpedance(stiffness, gravity_share=share)
            squares = []
            for step in range(round(CIRCLES_TO_TRACK * SECONDS_OF_ONE_CIRCLE * STEPS_PER_SECOND)):
                target = place_on_the_circle(arm.place_of_the_hand_at_the_start, step / STEPS_PER_SECOND)
                arm.step(arm.torques_of_the_impedance(target, settings))
                squares.append(float(numpy.sum((target - arm.place_of_the_hand()) ** 2)))
            errors_by_share[share] = math.sqrt(float(numpy.mean(squares))) * CENTIMETERS_PER_METER
        name = f"{stiffness:.0f} N/m"
        without, with_it = errors_by_share[0.0], errors_by_share[1.0]
        rows.append(Measurement("7 circle", name + ", no gravity help", without, "cm RMS", "", "", ""))
        passed = yes_or_no(value=with_it < without)
        rows.append(Measurement("7 circle", name + ", gravity help", with_it, "cm RMS", "", "smaller", passed))
    return rows


def measure_the_rate_of_the_control(scene: Path) -> list[Measurement]:
    """토크를 몇 스텝에 한 번만 새로 셈하고 그 사이에는 그대로 둔다. 밀었다 놓은 뒤 손이 떠는지를 본다."""
    rows = []
    arm = RightArmOfAllex(scene, with_joint_friction=False)
    for stiffness in (STIFFNESS_FOR_THE_DAMPING, STIFFNESSES[-1]):
        for steps in STEPS_BETWEEN_TWO_CALCULATIONS:
            arm.restart()
            torques = hold_at_the_start(arm, SettingsOfTheImpedance(stiffness))
            speeds = []
            held = torques()
            for step in range(round((SECONDS_TO_SETTLE + SECONDS_TO_WATCH_THE_SHAKING) * STEPS_PER_SECOND)):
                if step % steps == 0:
                    held = torques()
                push = numpy.zeros(3)
                if step < STEPS_PER_SECOND:
                    push[0] = -PUSH_IN_NEWTONS
                arm.step(held, push)
                speeds.append(float(numpy.linalg.norm(arm.velocity_of_the_hand()[:3])))
            shaking = float(numpy.sqrt(numpy.mean(numpy.square(speeds[-2 * STEPS_PER_SECOND :]))))
            condition = f"{stiffness:.0f} N/m, {STEPS_PER_SECOND / steps:.0f} times a second"
            measured = shaking * CENTIMETERS_PER_METER
            rows.append(Measurement("8 rate", condition, measured, "cm/s left after 3 s", 0.0, "", ""))
    return rows


def print_the_rows(rows: list[Measurement]) -> None:
    for row in rows:
        expected = row.expected
        if isinstance(expected, float):
            expected = f"{expected:.3f}"
        print(
            f"  {row.experiment} | {row.condition} | {row.measured:.3f} {row.unit} | 식의 값 {expected}"
            f" | 기준 {row.criterion} | {row.passed}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ALLEX 오른팔의 토크 제어를 잰다.")
    parser.add_argument("--allex-scene", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for measure in (
        measure_the_gravity_compensation,
        measure_the_stiffness,
        measure_the_damping,
        measure_an_unknown_load,
        measure_the_force_at_a_wall,
        measure_the_force_control,
        measure_the_circle,
        measure_the_rate_of_the_control,
    ):
        rows = measure(arguments.allex_scene)
        print_the_rows(rows)
        all_rows.extend(rows)
    file_of_the_table = arguments.output_folder / NAME_OF_THE_TABLE
    with file_of_the_table.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow([field.name for field in fields(Measurement)])
        for row in all_rows:
            writer.writerow(astuple(row))
    judged = [row for row in all_rows if row.passed]
    passed = [row for row in judged if row.passed == "yes"]
    print(f"[판정] 기준이 있는 것 {len(judged)}개 가운데 통과 {len(passed)}개. 표: {file_of_the_table}")


if __name__ == "__main__":
    main()
