"""학습한 팔 뻗기 정책과 모터 사이에 토크 제어기를 넣고, 하위 제어기의 강성과 제어 주기가 정책의 결과에 주는 영향을
평가한다.

정책은 1초에 30번 관절의 목표 위치를 낸다. 학습할 때는 모델의 위치 구동기가 그 목표를 따라갔다. 여기에서는 구동기를
토크 모터로 바꾸고, 물리 스텝(1초에 300번)마다 토크를 직접 계산한다.
  토크 = 강성 배율 × kp × (목표 위치 - 관절 위치) - √(강성 배율) × kv × 관절 속도 + 중력 보상(켰을 때)
kp, kv와 토크의 한계는 모델의 위치 구동기에 적힌 값이다. 감쇠는 강성 배율의 제곱근만큼 줄여서 감쇠비를 같게 유지한다.

평가하기 전에 정한 기준: 배율이 1이고 주기가 1초에 300번이면 원래의 구동기와 같은 동작을 해야 한다. 그래서 목표
300개에서 평균 오차의 차이가 0.1cm 이내이고, 성공률의 차이가 1%포인트 이내여야 한다. 나머지 조건은 측정한 값만
기록한다.

실행: python evaluate_reach_policy_with_torque_controller.py --policy-directory <정책의 폴더> --output-directory
<폴더>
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

TABLE_NAME = "reach_policy_through_a_torque_controller.csv"
EVALUATION_EPISODE_COUNT = 100
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0
MAX_MEAN_ERROR_DIFFERENCE_CM = 0.1
MAX_SUCCESS_RATE_DIFFERENCE_POINTS = 1.0


@dataclass(frozen=True)
class TorqueControllerSettings:
    """하위 제어기의 설정. control_interval_steps는 토크를 새로 계산하는 간격(물리 스텝 수)이다."""

    name: str
    stiffness_scale: float = 1.0
    has_gravity_compensation: bool = False
    control_interval_steps: int = 1


CONTROLLER_SETTINGS = (
    TorqueControllerSettings("same as the servo"),
    TorqueControllerSettings("stiffness x 0.5", stiffness_scale=0.5),
    TorqueControllerSettings("stiffness x 0.1", stiffness_scale=0.1),
    TorqueControllerSettings("stiffness x 0.05", stiffness_scale=0.05),
    TorqueControllerSettings("stiffness x 0.02", stiffness_scale=0.02),
    TorqueControllerSettings("stiffness x 0.01", stiffness_scale=0.01),
    TorqueControllerSettings("stiffness x 0.05, gravity", stiffness_scale=0.05, has_gravity_compensation=True),
    TorqueControllerSettings("stiffness x 0.02, gravity", stiffness_scale=0.02, has_gravity_compensation=True),
    TorqueControllerSettings("stiffness x 0.01, gravity", stiffness_scale=0.01, has_gravity_compensation=True),
    TorqueControllerSettings("150 times a second", control_interval_steps=2),
    TorqueControllerSettings("100 times a second", control_interval_steps=3),
    TorqueControllerSettings("60 times a second", control_interval_steps=5),
    TorqueControllerSettings("30 times a second", control_interval_steps=10),
)


@dataclass(frozen=True)
class ControllerResult:
    controller: str
    mean_error_cm: float
    median_error_cm: float
    max_error_cm: float
    success_rate_percent: float
    median_final_joint_speed_radps: float


class ArmTorqueController:
    """환경의 위치 구동기를 토크 모터로 바꾸고, MuJoCo가 물리 스텝마다 호출하는 함수로 토크를 넣는다."""

    def __init__(self, environment: So101ReachEnvironment, settings: TorqueControllerSettings) -> None:
        self.settings = settings
        self.environment = environment
        model = environment.model
        self.stiffness = model.actuator_gainprm[:, 0].copy() * settings.stiffness_scale
        self.damping = -model.actuator_biasprm[:, 2].copy() * math.sqrt(settings.stiffness_scale)
        self.max_torques = model.actuator_forcerange[:, 1].copy()
        joint_ids = model.actuator_trnid[:, 0]
        self.joint_position_addresses = model.jnt_qposadr[joint_ids]
        self.joint_velocity_addresses = model.jnt_dofadr[joint_ids]
        self.target_positions = numpy.zeros(model.nu)
        self.held_torques = numpy.zeros(model.nu)
        self.last_control_update_index = -1
        model.actuator_gainprm[:, 0] = 1.0
        model.actuator_biasprm[:, :3] = 0.0
        model.actuator_ctrllimited[:] = 0

    def get_target_positions(self) -> numpy.ndarray:
        """정책이 정한 관절의 목표 위치. 정책이 움직이지 않는 그리퍼는 시작 각도를 유지한다."""
        self.target_positions[self.environment.indices_of_the_actuators] = self.environment.targets_of_the_joints
        return self.target_positions

    def compute_torques(self, data: mujoco.MjData) -> numpy.ndarray:
        joint_positions = data.qpos[self.joint_position_addresses]
        joint_velocities = data.qvel[self.joint_velocity_addresses]
        torques = self.stiffness * (self.get_target_positions() - joint_positions) - self.damping * joint_velocities
        if self.settings.has_gravity_compensation:
            torques += self.compute_gravity_torques(data)
        return numpy.clip(torques, -self.max_torques, self.max_torques)

    def compute_gravity_torques(self, data: mujoco.MjData) -> numpy.ndarray:
        """몸체마다 무게를 무게중심의 자코비안으로 관절 토크로 바꿔서 더하고, 부호를 반대로 한 값."""
        model = self.environment.model
        torques = numpy.zeros(model.nv)
        position_jacobian = numpy.zeros((3, model.nv))
        for body_id in range(1, model.nbody):
            mujoco.mj_jacBodyCom(model, data, position_jacobian, None, body_id)
            torques -= position_jacobian.T @ (model.body_mass[body_id] * model.opt.gravity)
        return torques[self.joint_velocity_addresses]

    def __call__(self, _model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """MuJoCo가 물리 스텝마다 호출한다. 정해 둔 간격마다 토크를 새로 계산하고, 그 사이에는 앞에서 계산한 토크를
        유지한다."""
        step_index = round(data.time / SECONDS_OF_ONE_PHYSICS_STEP)
        control_update_index = step_index // self.settings.control_interval_steps
        if control_update_index != self.last_control_update_index:
            self.held_torques = self.compute_torques(data)
            self.last_control_update_index = control_update_index
        data.ctrl[:] = self.held_torques


def evaluate_controller(policy_directory: Path, settings: TorqueControllerSettings | None) -> ControllerResult:
    """설정이 없으면 원래의 위치 구동기를 그대로 써서 평가한다."""
    policy, training_settings = load_the_policy(policy_directory / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(training_settings)
    name = "position servo of the model"
    if settings is not None:
        name = settings.name
        controller = ArmTorqueController(environment, settings)
        controller.target_positions[:] = environment.data.qpos[controller.joint_position_addresses]
        mujoco.set_mjcb_control(controller)
    try:
        summary = summary_of(evaluate_without_noise(policy, environment, EVALUATION_EPISODE_COUNT))
    finally:
        mujoco.set_mjcb_control(None)
    environment.close()
    return ControllerResult(
        controller=name,
        mean_error_cm=summary.mean_distance * CENTIMETERS_PER_METER,
        median_error_cm=summary.median_distance * CENTIMETERS_PER_METER,
        max_error_cm=summary.largest_distance * CENTIMETERS_PER_METER,
        success_rate_percent=summary.fraction_of_successes * PERCENT,
        median_final_joint_speed_radps=summary.median_of_the_largest_speed_of_a_joint_in_the_last_second,
    )


def print_result(row: ControllerResult) -> None:
    print(
        f"  {row.controller:<28} | 평균 {row.mean_error_cm:6.2f} cm | 중앙값 {row.median_error_cm:6.2f} cm"
        f" | 최댓값 {row.max_error_cm:6.2f} cm | 1.5cm 이내 {row.success_rate_percent:5.1f}%"
        f" | 마지막 1초의 관절 속도 {row.median_final_joint_speed_radps:5.2f} rad/s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="팔 뻗기 정책과 모터 사이의 토크 제어기를 바꿔 가며 평가한다.")
    parser.add_argument("--policy-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    rows = [evaluate_controller(arguments.policy_directory, None)]
    print_result(rows[0])
    for settings in CONTROLLER_SETTINGS:
        rows.append(evaluate_controller(arguments.policy_directory, settings))
        print_result(rows[-1])
    table_file = arguments.output_directory / TABLE_NAME
    with table_file.open("w", newline="", encoding="utf-8") as opened_file:
        writer = csv.writer(opened_file)
        writer.writerow([field.name for field in fields(ControllerResult)])
        for row in rows:
            writer.writerow(astuple(row))
    mean_error_difference_cm = abs(rows[1].mean_error_cm - rows[0].mean_error_cm)
    success_rate_difference_points = abs(rows[1].success_rate_percent - rows[0].success_rate_percent)
    is_equivalent = (
        mean_error_difference_cm <= MAX_MEAN_ERROR_DIFFERENCE_CM
        and success_rate_difference_points <= MAX_SUCCESS_RATE_DIFFERENCE_POINTS
    )
    verdict = "기준에 못 미침"
    if is_equivalent:
        verdict = "통과"
    print(
        f"[판정] 같은 값의 토크 제어기와 원래의 구동기: 평균 오차의 차이 {mean_error_difference_cm:.3f} cm, "
        f"성공률의 차이 {success_rate_difference_points:.1f}%포인트 -> {verdict}"
    )


if __name__ == "__main__":
    main()
