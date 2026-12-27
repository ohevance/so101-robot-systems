"""학습한 팔 뻗기 정책과 모터 사이에 토크 제어기를 끼워, 하위 제어기의 강성과 주기가 정책의 결과에 주는 영향을 잰다.

정책은 1초에 30번 관절 목표를 낸다. 학습할 때는 모델의 위치 구동기가 그 목표를 따라갔다. 여기에서는 구동기를
토크 모터로 바꾸고, 물리 계산 한 번(1초에 300번)마다 토크를 직접 셈한다.
  토크 = 강성의 배수 × kp × (관절 목표 - 각도) - √(강성의 배수) × kv × 속도 + (켜면) 중력 보상
kp, kv와 토크의 한계는 모델의 위치 구동기에 적힌 값이다. 감쇠는 강성의 제곱근으로 줄여 감쇠비를 지킨다.

재기 전에 정한 기준: 배수 1이고 주기가 1초에 300번이면 원래의 구동기와 같은 일을 하는 것이다. 그러므로 목표 300개의
평균 오차의 차이가 0.1cm 안이고, 성공한 비율의 차이가 1%포인트 안이어야 한다. 나머지는 잰 값을 적는다.

실행: python run_the_reach_policy_through_a_torque_controller.py --policy-folder <정책의 폴더> --output-folder <폴더>
"""

import argparse
import csv
import math
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import mujoco
import numpy
from so101_reach_environment import So101ReachEnvironment
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    environment_for_the_policy_of,
    evaluate_without_noise,
    load_the_policy,
    summary_of,
)
from so101_table_environment import SECONDS_OF_ONE_PHYSICS_STEP

NAME_OF_THE_TABLE = "reach_policy_through_a_torque_controller.csv"
EPISODES_OF_THE_EVALUATION = 100
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0
LARGEST_DIFFERENCE_OF_THE_MEAN_ERROR = 0.1
LARGEST_DIFFERENCE_OF_THE_SUCCESSES = 1.0


@dataclass(frozen=True)
class SettingsOfTheTorqueController:
    """하위 제어기의 설정. 물리 계산 몇 번에 한 번 토크를 새로 셈하는지(steps_between_calculations)를 함께 둔다."""

    name: str
    share_of_the_stiffness: float = 1.0
    holds_the_gravity: bool = False
    steps_between_calculations: int = 1


SETTINGS_TO_TRY = (
    SettingsOfTheTorqueController("same as the servo"),
    SettingsOfTheTorqueController("stiffness x 0.5", share_of_the_stiffness=0.5),
    SettingsOfTheTorqueController("stiffness x 0.1", share_of_the_stiffness=0.1),
    SettingsOfTheTorqueController("stiffness x 0.05", share_of_the_stiffness=0.05),
    SettingsOfTheTorqueController("stiffness x 0.02", share_of_the_stiffness=0.02),
    SettingsOfTheTorqueController("stiffness x 0.01", share_of_the_stiffness=0.01),
    SettingsOfTheTorqueController("stiffness x 0.05, gravity", share_of_the_stiffness=0.05, holds_the_gravity=True),
    SettingsOfTheTorqueController("stiffness x 0.02, gravity", share_of_the_stiffness=0.02, holds_the_gravity=True),
    SettingsOfTheTorqueController("stiffness x 0.01, gravity", share_of_the_stiffness=0.01, holds_the_gravity=True),
    SettingsOfTheTorqueController("150 times a second", steps_between_calculations=2),
    SettingsOfTheTorqueController("100 times a second", steps_between_calculations=3),
    SettingsOfTheTorqueController("60 times a second", steps_between_calculations=5),
    SettingsOfTheTorqueController("30 times a second", steps_between_calculations=10),
)


@dataclass(frozen=True)
class RowOfTheTable:
    controller: str
    mean_error_cm: float
    median_error_cm: float
    largest_error_cm: float
    successes_percent: float
    median_joint_speed_at_the_end_rad_per_s: float


class TorqueControllerOfTheArm:
    """환경의 위치 구동기를 토크 모터로 바꾸고, MuJoCo가 물리 계산마다 부르는 함수로 토크를 넣는다."""

    def __init__(self, environment: So101ReachEnvironment, settings: SettingsOfTheTorqueController) -> None:
        self.settings = settings
        self.environment = environment
        model = environment.model
        self.stiffness = model.actuator_gainprm[:, 0].copy() * settings.share_of_the_stiffness
        self.damping = -model.actuator_biasprm[:, 2].copy() * math.sqrt(settings.share_of_the_stiffness)
        self.largest_torques = model.actuator_forcerange[:, 1].copy()
        joints = model.actuator_trnid[:, 0]
        self.addresses_of_the_angles = model.jnt_qposadr[joints]
        self.addresses_of_the_speeds = model.jnt_dofadr[joints]
        self.targets = numpy.zeros(model.nu)
        self.held_torques = numpy.zeros(model.nu)
        self.number_of_the_last_calculation = -1
        model.actuator_gainprm[:, 0] = 1.0
        model.actuator_biasprm[:, :3] = 0.0
        model.actuator_ctrllimited[:] = 0

    def targets_of_the_joints(self) -> numpy.ndarray:
        """정책이 옮긴 관절 목표. 정책이 다루지 않는 그리퍼는 시작 각도를 지킨다."""
        self.targets[self.environment.indices_of_the_actuators] = self.environment.targets_of_the_joints
        return self.targets

    def torques(self, data: mujoco.MjData) -> numpy.ndarray:
        angles = data.qpos[self.addresses_of_the_angles]
        speeds = data.qvel[self.addresses_of_the_speeds]
        torques = self.stiffness * (self.targets_of_the_joints() - angles) - self.damping * speeds
        if self.settings.holds_the_gravity:
            torques += self.torques_that_hold_the_gravity(data)
        return numpy.clip(torques, -self.largest_torques, self.largest_torques)

    def torques_that_hold_the_gravity(self, data: mujoco.MjData) -> numpy.ndarray:
        """몸체마다 무게를 무게중심의 자코비안으로 관절에 옮겨 더한 것의 반대."""
        model = self.environment.model
        torques = numpy.zeros(model.nv)
        moving = numpy.zeros((3, model.nv))
        for number_of_the_body in range(1, model.nbody):
            mujoco.mj_jacBodyCom(model, data, moving, None, number_of_the_body)
            torques -= moving.T @ (model.body_mass[number_of_the_body] * model.opt.gravity)
        return torques[self.addresses_of_the_speeds]

    def __call__(self, _model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """MuJoCo가 물리 계산마다 부른다. 정해 둔 횟수에 한 번만 새로 셈하고, 그 사이에는 앞의 토크를 그대로 건다."""
        number_of_the_step = round(data.time / SECONDS_OF_ONE_PHYSICS_STEP)
        number_of_the_calculation = number_of_the_step // self.settings.steps_between_calculations
        if number_of_the_calculation != self.number_of_the_last_calculation:
            self.held_torques = self.torques(data)
            self.number_of_the_last_calculation = number_of_the_calculation
        data.ctrl[:] = self.held_torques


def result_with(folder_of_the_policy: Path, settings: SettingsOfTheTorqueController | None) -> RowOfTheTable:
    """설정이 없으면 원래의 위치 구동기 그대로 평가한다."""
    policy, facts_of_the_training = load_the_policy(folder_of_the_policy / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(facts_of_the_training)
    name = "position servo of the model"
    if settings is not None:
        name = settings.name
        controller = TorqueControllerOfTheArm(environment, settings)
        controller.targets[:] = environment.data.qpos[controller.addresses_of_the_angles]
        mujoco.set_mjcb_control(controller)
    try:
        summary = summary_of(evaluate_without_noise(policy, environment, EPISODES_OF_THE_EVALUATION))
    finally:
        mujoco.set_mjcb_control(None)
    environment.close()
    return RowOfTheTable(
        controller=name,
        mean_error_cm=summary.mean_distance * CENTIMETERS_PER_METER,
        median_error_cm=summary.median_distance * CENTIMETERS_PER_METER,
        largest_error_cm=summary.largest_distance * CENTIMETERS_PER_METER,
        successes_percent=summary.fraction_of_successes * PERCENT,
        median_joint_speed_at_the_end_rad_per_s=summary.median_of_the_largest_speed_of_a_joint_in_the_last_second,
    )


def print_the_row(row: RowOfTheTable) -> None:
    print(
        f"  {row.controller:<28} | 평균 {row.mean_error_cm:6.2f} cm | 가운데 {row.median_error_cm:6.2f} cm"
        f" | 가장 큼 {row.largest_error_cm:6.2f} cm | 1.5cm 안 {row.successes_percent:5.1f}%"
        f" | 끝 1초의 관절 속도 {row.median_joint_speed_at_the_end_rad_per_s:5.2f} rad/s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="팔 뻗기 정책과 모터 사이의 토크 제어기를 바꿔 가며 평가한다.")
    parser.add_argument("--policy-folder", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    rows = [result_with(arguments.policy_folder, None)]
    print_the_row(rows[0])
    for settings in SETTINGS_TO_TRY:
        rows.append(result_with(arguments.policy_folder, settings))
        print_the_row(rows[-1])
    file_of_the_table = arguments.output_folder / NAME_OF_THE_TABLE
    with file_of_the_table.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow([field.name for field in fields(RowOfTheTable)])
        for row in rows:
            writer.writerow(astuple(row))
    difference_of_the_error = abs(rows[1].mean_error_cm - rows[0].mean_error_cm)
    difference_of_the_successes = abs(rows[1].successes_percent - rows[0].successes_percent)
    same = (
        difference_of_the_error <= LARGEST_DIFFERENCE_OF_THE_MEAN_ERROR
        and difference_of_the_successes <= LARGEST_DIFFERENCE_OF_THE_SUCCESSES
    )
    text = "통과하지 못함"
    if same:
        text = "통과"
    print(
        f"[판정] 같은 값의 토크 제어기와 원래의 구동기: 평균 오차의 차이 {difference_of_the_error:.3f} cm, "
        f"성공의 차이 {difference_of_the_successes:.1f}%포인트 -> {text}"
    )


if __name__ == "__main__":
    main()
