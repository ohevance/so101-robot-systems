"""SO-101의 모터를 시뮬레이션에서 나타내는 값들과, 그 값을 모델에 적용하는 함수.

SO-101 팔로워의 모터 6개는 모두 STS3215다. 목표 각도를 받으면 모터 안의 제어기가 토크(회전시키는 힘)를 낸다.
모터 하나를 값 6가지로 나타낸다. 괄호 안은 코드와 논문에서 쓰는 이름이다.

  버티는 힘(강성, stiffness)            목표에서 벗어난 만큼 되돌리는 힘의 세기. 약하면 팔이 자기 무게 때문에 처진다.
  제어기의 감쇠(damping)                빠르게 회전할수록 제어기가 반대로 내는 힘. 세면 목표를 천천히 따라간다.
  관절의 감쇠(damping)                  빠르게 회전할수록 기어와 기름이 움직임을 늦추는 힘.
  마찰(friction)                        움직이기 시작하려면 넘어야 하는 힘.
  회전자의 관성(armature)               관절과 함께 회전하는 기어와 회전자의 관성. 크면 천천히 빨라진다.
  지연(delay)                           명령이 모터에 도착할 때까지의 시간. 물리 계산 한 번(1/300초)을 단위로 센다.

  제어기가 내는 토크 = 강성 × (목표 각도 - 지금 각도) - 제어기의 감쇠 × 속도
                       모터가 낼 수 있는 토크(2.94Nm)를 넘지 못한다.
  관절에서 줄어드는 토크 = 관절의 감쇠 × 속도 + 마찰

로봇 모델(MuJoCo Menagerie)에 적힌 값과, 실제 팔의 기록에서 찾은 값을 모두 이 형식으로 다룬다.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

MOTOR_COUNT = len(NAMES_OF_THE_ARM_JOINTS)

# 모터는 한 바퀴를 4,096칸으로 읽는다. 최소 단위는 0.088도다.
TICKS_PER_TURN = 4096
RADIANS_PER_TICK = 2.0 * numpy.pi / TICKS_PER_TURN

MOTORS_FACT_KEY = "motor_center"
DEFAULT_MOTOR_SPREAD = 1.0
DEFAULT_MAX_DELAY_PHYSICS_STEPS = 8

# MuJoCo의 위치 구동기에서 값을 넣는 위치: 힘 = gain[0] × 명령 + bias[1] × 각도 + bias[2] × 속도.
GAIN_STIFFNESS_COLUMN = 0
BIAS_STIFFNESS_COLUMN = 1
BIAS_DAMPING_COLUMN = 2

# MuJoCo의 마찰은 조금씩 미끄러지는 제약이라서, 멈춰 있어야 할 관절이 조금씩 움직인다. 제약을 강하게 해서 움직이지
# 않게 한다. 앞의 두 값은 제약이 풀리는 시간(초)과 감쇠비, 뒤의 다섯 값은 제약의 강한 정도다.
FRICTION_RESPONSE_PHYSICS_STEPS = 2.0
FRICTION_DAMPING_RATIO = 1.0
FRICTION_IMPEDANCE = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class MotorValues:
    """모터 6개의 값. 순서는 NAMES_OF_THE_ARM_JOINTS와 같다."""

    stiffness: tuple[float, ...]
    controller_damping: tuple[float, ...]
    joint_damping: tuple[float, ...]
    friction: tuple[float, ...]
    rotor_inertia: tuple[float, ...]
    delay_physics_steps: int

    def __post_init__(self) -> None:
        for name in VALUE_NAMES:
            values = getattr(self, name)
            if len(values) != MOTOR_COUNT or min(values) < 0.0:
                raise ValueError(f"{name}은 0보다 작지 않은 값 {MOTOR_COUNT}개여야 합니다: {values}")
        if self.delay_physics_steps < 0:
            raise ValueError(f"지연은 0보다 작을 수 없습니다: {self.delay_physics_steps}")


VALUE_NAMES = (
    "stiffness",
    "controller_damping",
    "joint_damping",
    "friction",
    "rotor_inertia",
)


def repeat_for_six_motors(
    stiffness: float,
    controller_damping: float,
    joint_damping: float,
    friction: float,
    rotor_inertia: float,
    delay_physics_steps: int,
) -> MotorValues:
    return MotorValues(
        stiffness=(stiffness,) * MOTOR_COUNT,
        controller_damping=(controller_damping,) * MOTOR_COUNT,
        joint_damping=(joint_damping,) * MOTOR_COUNT,
        friction=(friction,) * MOTOR_COUNT,
        rotor_inertia=(rotor_inertia,) * MOTOR_COUNT,
        delay_physics_steps=delay_physics_steps,
    )


# 로봇 모델(so101.xml)의 sts3215에 적힌 값 그대로다. 로봇 모델과 같은지는 테스트로 확인한다.
# 998.22는 측정한 값이 아니라 계산한 값이다(로봇 모델이 출처로 적은 RBE501-RL-arm-project의 calc_actuator_model.py).
#   멈춤 토크 2.94Nm ÷ 멈춤 전류 2.7A × P 이득 16 × 180/π ÷ 코일의 저항 1Ω = 998.22Nm/rad
# 계산의 가정이 둘 있다. 저항을 1Ω으로 두었고(멈춤 전류대로면 12V ÷ 2.7A = 4.4Ω),
# P 이득 16을 '1도 벗어나면 16V'로 읽었다.
ROBOT_FILE_MOTORS = repeat_for_six_motors(
    stiffness=998.22,
    controller_damping=2.731,
    joint_damping=0.60,
    friction=0.052,
    rotor_inertia=0.028,
    delay_physics_steps=0,
)

# 다른 로봇 모델에 적힌 같은 모터의 값이다. 비교하는 데만 쓴다.
# 제작사의 모델: TheRobotStudio/SO-ARM100의 Simulation/SO101/joints_properties.xml(커밋 141aea7).
EARLIER_MANUFACTURER_MOTORS = repeat_for_six_motors(
    stiffness=17.8,
    controller_damping=0.0,
    joint_damping=0.60,
    friction=0.052,
    rotor_inertia=0.028,
    delay_physics_steps=0,
)
# Isaac Lab의 so101_new_calib_SysID: 2026-12-25의 학습이 시작할 때 출력된 표의 값이다. 관절마다 다르다.
ISAAC_LAB_MOTORS = MotorValues(
    stiffness=(48.420, 47.783, 14.715, 43.607, 54.874, 68.251),
    controller_damping=(3.335, 2.563, 0.343, 4.139, 2.968, 2.819),
    joint_damping=(0.0,) * MOTOR_COUNT,
    friction=(0.347, 0.345, 0.411, 0.248, 0.222, 0.083),
    rotor_inertia=(0.068, 0.028, 0.038, 0.051, 0.055, 0.078),
    delay_physics_steps=0,
)
# MuJoCo Playground 1.1.1의 robots/so101/sim/constant.py: 다른 SO-101의 조종 기록에서 찾은 값이라고 적혀 있다.
# 모터의 설정은 여기와 같다(P 16, I 0, D 32).
MUJOCO_PLAYGROUND_MOTORS = MotorValues(
    stiffness=(251.5896, 265.0958, 243.9844, 223.2804, 218.4066, 223.3508),
    controller_damping=(17.5096, 28.0620, 25.6669, 25.4543, 23.1058, 34.1633),
    joint_damping=(0.0,) * MOTOR_COUNT,
    friction=(0.0001, 0.0, 0.0, 0.0, 0.0, 0.2517),
    rotor_inertia=(0.1088, 0.1472, 0.1224, 0.1133, 0.1146, 0.1985),
    delay_physics_steps=0,
)


@dataclass(frozen=True)
class TrainingMotors:
    """학습용 환경의 모터. spread가 1이면 모든 에피소드에서 같은 모터 값을 쓴다.

    spread가 1보다 크면(도메인 랜덤화) 에피소드마다, 관절마다, 값마다 따로 무작위로 고른다.
    spread가 2이면 중심값의 절반에서 2배 사이다.
    지연은 0에서 최대 지연 사이의 정수를 무작위로 고른다.
    """

    center: MotorValues
    spread: float = 1.0
    max_delay_physics_steps: int = 0

    def __post_init__(self) -> None:
        if self.spread < 1.0:
            raise ValueError(f"값을 바꾸는 범위는 1배보다 작을 수 없습니다: {self.spread}")

    def are_random(self) -> bool:
        return self.spread > 1.0

    def sample_motors(self, random_generator: numpy.random.Generator) -> MotorValues:
        """에피소드 하나의 모터. 배수는 로그 눈금에서 고른 확률로 고르므로, 절반이 될 확률과 2배가 될 확률이 같다."""
        values = {}
        for name in VALUE_NAMES:
            log_factors = random_generator.uniform(-1.0, 1.0, MOTOR_COUNT) * numpy.log(self.spread)
            values[name] = tuple(numpy.asarray(getattr(self.center, name)) * numpy.exp(log_factors))
        delay = int(random_generator.integers(0, self.max_delay_physics_steps, endpoint=True))
        return MotorValues(**values, delay_physics_steps=delay)


ROBOT_FILE_TRAINING_MOTORS = TrainingMotors(ROBOT_FILE_MOTORS)


def save_motors(motors: MotorValues, path: Path, metadata: dict[str, object]) -> None:
    contents = {"joints": NAMES_OF_THE_ARM_JOINTS, "motors": asdict(motors), "facts": metadata}
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_the_motors(path: Path) -> MotorValues:
    values = json.loads(path.read_text(encoding="utf-8"))["motors"]
    for name in VALUE_NAMES:
        values[name] = tuple(values[name])
    return MotorValues(**values)


def add_motor_arguments(parser: argparse.ArgumentParser) -> None:
    """학습 스크립트의 명령에 모터의 값을 정하는 인자 3개를 추가한다."""
    parser.add_argument("--motors", type=Path, default=None, help="모터 값의 json. 없으면 로봇 모델의 모터")
    parser.add_argument(
        "--motor-spread",
        type=float,
        default=DEFAULT_MOTOR_SPREAD,
        help="에피소드마다 값을 바꾸는 범위(배수). 1이면 바꾸지 않고, 2이면 절반에서 2배 사이다",
    )
    parser.add_argument(
        "--max-delay-physics-steps",
        type=int,
        default=DEFAULT_MAX_DELAY_PHYSICS_STEPS,
        help="값을 바꿀 때의 최대 지연(물리 계산의 수, 한 번이 1/300초)",
    )


def get_requested_motors(arguments: argparse.Namespace) -> TrainingMotors:
    center = ROBOT_FILE_MOTORS
    if arguments.motors is not None:
        center = load_the_motors(arguments.motors)
    return TrainingMotors(center, arguments.motor_spread, arguments.max_delay_physics_steps)


def get_max_delay(motors: TrainingMotors) -> int:
    """이 학습에서 나올 수 있는 최대 지연. 모터 값을 바꾸지 않으면 중심값의 지연 하나뿐이다."""
    if motors.are_random():
        return motors.max_delay_physics_steps
    return motors.center.delay_physics_steps


def make_motor_facts(motors: TrainingMotors) -> dict[str, object]:
    """정책 파일에 함께 저장할 내용: 어떤 모터 값으로 학습했는지."""
    return {
        MOTORS_FACT_KEY: asdict(motors.center),
        "motor_stiffness": list(motors.center.stiffness),
        "motor_spread": motors.spread,
        "max_delay_physics_steps": get_max_delay(motors),
    }


def get_policy_training_motors(training_facts: dict[str, object]) -> TrainingMotors:
    """정책을 학습한 팔의 모터(중심값). 적혀 있지 않으면 로봇 모델의 모터로 학습한 것이다."""
    if MOTORS_FACT_KEY not in training_facts:
        return ROBOT_FILE_TRAINING_MOTORS
    return TrainingMotors(MotorValues(**training_facts[MOTORS_FACT_KEY]))


def step_with_delay(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_indices: list[int],
    targets: numpy.ndarray,
    delay_physics_steps: int,
    physics_step_count: int,
) -> None:
    """새 목표를 주고 물리를 계산한다. 새 목표는 지연만큼 늦게 도착하고, 그동안은 직전 목표를 따라간다."""
    if not 0 <= delay_physics_steps < physics_step_count:
        raise ValueError(f"지연이 명령 하나의 시간보다 깁니다: {delay_physics_steps}")
    if delay_physics_steps > 0:
        mujoco.mj_step(model, data, nstep=delay_physics_steps)
    data.ctrl[actuator_indices] = targets
    mujoco.mj_step(model, data, nstep=physics_step_count - delay_physics_steps)


def put_the_motors_into(model: mujoco.MjModel, motors: MotorValues) -> None:
    """모델의 팔 관절 6개와 구동기 6개의 값을 바꾼다. 지연은 모델이 아니라 명령을 주는 코드에서 처리한다."""
    actuator_indices = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
    joint_indices = [int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
    model.actuator_gainprm[actuator_indices, GAIN_STIFFNESS_COLUMN] = motors.stiffness
    model.actuator_biasprm[actuator_indices, BIAS_STIFFNESS_COLUMN] = -numpy.asarray(motors.stiffness)
    model.actuator_biasprm[actuator_indices, BIAS_DAMPING_COLUMN] = -numpy.asarray(motors.controller_damping)
    model.dof_damping[joint_indices] = motors.joint_damping
    model.dof_frictionloss[joint_indices] = motors.friction
    model.dof_armature[joint_indices] = motors.rotor_inertia
    model.dof_solref[joint_indices] = (
        FRICTION_RESPONSE_PHYSICS_STEPS * model.opt.timestep,
        FRICTION_DAMPING_RATIO,
    )
    model.dof_solimp[joint_indices] = FRICTION_IMPEDANCE
