"""SO-101의 모터를 시뮬레이션에서 나타내는 값들과, 그 값을 모델에 넣는 함수.

SO-101 팔로워의 모터 여섯 개는 모두 STS3215다. 목표 각도를 받으면 모터 안의 제어기가 토크(돌리는 힘)를 낸다.
모터 하나를 값 여섯 개로 나타낸다. 괄호 안은 책과 코드에서 쓰는 이름이다.

  버티는 힘(강성, stiffness)            목표에서 벗어난 만큼 되돌리는 힘의 세기. 약하면 팔이 제 무게에 처진다.
  제어기가 늦추는 힘(감쇠, damping)     빨리 돌수록 제어기가 반대로 내는 힘. 세면 천천히 따라간다.
  관절이 늦추는 힘(감쇠, damping)       빨리 돌수록 기어와 기름이 빼앗는 힘.
  마찰(friction)                        움직이기 시작하려면 넘어야 하는 힘.
  회전자의 관성(armature)               관절과 함께 도는 기어와 회전자의 무거움. 크면 천천히 빨라진다.
  지연(delay)                           명령이 모터에 닿기까지의 시간. 물리 계산 한 번(1/300초)을 단위로 센다.

  제어기가 내는 토크 = 버티는 힘 × (목표 각도 - 지금 각도) - 제어기가 늦추는 힘 × 속도
                       모터가 낼 수 있는 토크(2.94Nm)를 넘지 못한다.
  관절에서 빠지는 토크 = 관절이 늦추는 힘 × 속도 + 마찰

로봇 파일(MuJoCo Menagerie)에 든 값과, 실제 팔의 기록에서 찾은 값을 모두 이 모양으로 다룬다.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NUMBER_OF_MOTORS = len(NAMES_OF_THE_ARM_JOINTS)

# 모터는 한 바퀴를 4,096칸으로 읽는다. 한 칸은 0.088도다.
TICKS_OF_THE_ANGLE_SENSOR_IN_ONE_TURN = 4096
RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR = 2.0 * numpy.pi / TICKS_OF_THE_ANGLE_SENSOR_IN_ONE_TURN

KEY_OF_THE_MOTORS_IN_THE_FACTS = "center_of_the_motors"
DEFAULT_SPREAD_OF_THE_MOTORS = 1.0
DEFAULT_LONGEST_DELAY_IN_PHYSICS_STEPS = 8

# MuJoCo의 위치 구동기에서 값이 놓이는 칸: 힘 = gain[0] × 명령 + bias[1] × 각도 + bias[2] × 속도.
COLUMN_OF_THE_STIFFNESS_IN_THE_GAIN = 0
COLUMN_OF_THE_STIFFNESS_IN_THE_BIAS = 1
COLUMN_OF_THE_DAMPING_IN_THE_BIAS = 2

# MuJoCo의 마찰은 조금 밀리는 제약이라, 멈춰 있어야 할 관절이 조금씩 흐른다. 단단하게 해서 흐르지 않게 한다.
# 앞의 두 값은 제약이 풀리는 시간(초)과 감쇠비, 뒤의 다섯 값은 제약의 단단함이다.
PHYSICS_STEPS_FOR_THE_FRICTION_TO_ACT = 2.0
DAMPING_RATIO_OF_THE_FRICTION = 1.0
HARDNESS_OF_THE_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class MotorValues:
    """모터 여섯 개의 값. 순서는 NAMES_OF_THE_ARM_JOINTS와 같다."""

    stiffness: tuple[float, ...]
    damping_of_the_controller: tuple[float, ...]
    damping_of_the_joint: tuple[float, ...]
    friction: tuple[float, ...]
    inertia_of_the_rotor: tuple[float, ...]
    physics_steps_of_the_delay: int

    def __post_init__(self) -> None:
        for name in NAMES_OF_THE_VALUES:
            values = getattr(self, name)
            if len(values) != NUMBER_OF_MOTORS or min(values) < 0.0:
                raise ValueError(f"{name}은 0보다 작지 않은 값 {NUMBER_OF_MOTORS}개여야 합니다: {values}")
        if self.physics_steps_of_the_delay < 0:
            raise ValueError(f"지연은 0보다 작을 수 없습니다: {self.physics_steps_of_the_delay}")


NAMES_OF_THE_VALUES = (
    "stiffness",
    "damping_of_the_controller",
    "damping_of_the_joint",
    "friction",
    "inertia_of_the_rotor",
)


def the_same_motor_six_times(
    stiffness: float,
    damping_of_the_controller: float,
    damping_of_the_joint: float,
    friction: float,
    inertia_of_the_rotor: float,
    physics_steps_of_the_delay: int,
) -> MotorValues:
    return MotorValues(
        stiffness=(stiffness,) * NUMBER_OF_MOTORS,
        damping_of_the_controller=(damping_of_the_controller,) * NUMBER_OF_MOTORS,
        damping_of_the_joint=(damping_of_the_joint,) * NUMBER_OF_MOTORS,
        friction=(friction,) * NUMBER_OF_MOTORS,
        inertia_of_the_rotor=(inertia_of_the_rotor,) * NUMBER_OF_MOTORS,
        physics_steps_of_the_delay=physics_steps_of_the_delay,
    )


# 로봇 파일(so101.xml)의 sts3215에 적힌 값 그대로다. 테스트가 로봇 파일과 같은지 본다.
# 998.22는 잰 값이 아니라 계산한 값이다(로봇 파일이 출처로 적은 RBE501-RL-arm-project의 calc_actuator_model.py).
#   멈춤 토크 2.94Nm ÷ 멈춤 전류 2.7A × P 이득 16 × 180/π ÷ 코일의 저항 1Ω = 998.22Nm/rad
# 계산의 가정이 둘 있다. 저항을 1Ω으로 두었고(멈춤 전류대로면 12V ÷ 2.7A = 4.4Ω),
# P 이득 16을 '1도 벗어나면 16V'로 읽었다.
MOTORS_OF_THE_ROBOT_FILE = the_same_motor_six_times(
    stiffness=998.22,
    damping_of_the_controller=2.731,
    damping_of_the_joint=0.60,
    friction=0.052,
    inertia_of_the_rotor=0.028,
    physics_steps_of_the_delay=0,
)

# 다른 로봇 파일에 든 같은 모터의 값이다. 견주는 데만 쓴다.
# 제작사의 앞선 파일: TheRobotStudio/SO-ARM100의 Simulation/SO101/joints_properties.xml(커밋 141aea7).
MOTORS_OF_THE_EARLIER_FILE_OF_THE_MAKER = the_same_motor_six_times(
    stiffness=17.8,
    damping_of_the_controller=0.0,
    damping_of_the_joint=0.60,
    friction=0.052,
    inertia_of_the_rotor=0.028,
    physics_steps_of_the_delay=0,
)
# Isaac Lab의 so101_new_calib_SysID: 2026-12-25의 학습이 시작할 때 찍은 표의 값이다. 관절마다 다르다.
MOTORS_OF_ISAAC_LAB = MotorValues(
    stiffness=(48.420, 47.783, 14.715, 43.607, 54.874, 68.251),
    damping_of_the_controller=(3.335, 2.563, 0.343, 4.139, 2.968, 2.819),
    damping_of_the_joint=(0.0,) * NUMBER_OF_MOTORS,
    friction=(0.347, 0.345, 0.411, 0.248, 0.222, 0.083),
    inertia_of_the_rotor=(0.068, 0.028, 0.038, 0.051, 0.055, 0.078),
    physics_steps_of_the_delay=0,
)
# MuJoCo Playground 1.1.1의 robots/so101/sim/constant.py: 다른 SO-101의 조종 기록에서 찾은 값이라고 적혀 있다.
# 모터의 설정은 여기와 같다(P 16, I 0, D 32).
MOTORS_OF_MUJOCO_PLAYGROUND = MotorValues(
    stiffness=(251.5896, 265.0958, 243.9844, 223.2804, 218.4066, 223.3508),
    damping_of_the_controller=(17.5096, 28.0620, 25.6669, 25.4543, 23.1058, 34.1633),
    damping_of_the_joint=(0.0,) * NUMBER_OF_MOTORS,
    friction=(0.0001, 0.0, 0.0, 0.0, 0.0, 0.2517),
    inertia_of_the_rotor=(0.1088, 0.1472, 0.1224, 0.1133, 0.1146, 0.1985),
    physics_steps_of_the_delay=0,
)


@dataclass(frozen=True)
class MotorsOfTheTraining:
    """학습용 환경의 모터. 폭이 1이면 모든 에피소드가 같은 모터로 한다.

    폭이 1보다 크면(도메인 랜덤화) 에피소드마다, 관절마다, 값마다 따로 뽑는다.
    폭이 2이면 가운데 값의 절반에서 두 배 사이다.
    지연은 0에서 가장 긴 지연 사이의 정수로 뽑는다.
    """

    center: MotorValues
    spread: float = 1.0
    longest_delay_in_physics_steps: int = 0

    def __post_init__(self) -> None:
        if self.spread < 1.0:
            raise ValueError(f"폭은 1보다 작을 수 없습니다: {self.spread}")

    def are_random(self) -> bool:
        return self.spread > 1.0

    def random_motors(self, random_numbers: numpy.random.Generator) -> MotorValues:
        """에피소드 하나의 모터. 배수는 로그로 고르게 뽑아, 절반이 되는 일과 두 배가 되는 일이 똑같이 잦다."""
        values = {}
        for name in NAMES_OF_THE_VALUES:
            logarithms = random_numbers.uniform(-1.0, 1.0, NUMBER_OF_MOTORS) * numpy.log(self.spread)
            values[name] = tuple(numpy.asarray(getattr(self.center, name)) * numpy.exp(logarithms))
        delay = int(random_numbers.integers(0, self.longest_delay_in_physics_steps, endpoint=True))
        return MotorValues(**values, physics_steps_of_the_delay=delay)


TRAINING_WITH_THE_ROBOT_FILE = MotorsOfTheTraining(MOTORS_OF_THE_ROBOT_FILE)


def save_the_motors(motors: MotorValues, path: Path, facts: dict[str, object]) -> None:
    contents = {"joints": NAMES_OF_THE_ARM_JOINTS, "motors": asdict(motors), "facts": facts}
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_the_motors(path: Path) -> MotorValues:
    values = json.loads(path.read_text(encoding="utf-8"))["motors"]
    for name in NAMES_OF_THE_VALUES:
        values[name] = tuple(values[name])
    return MotorValues(**values)


def add_the_arguments_of_the_motors(parser: argparse.ArgumentParser) -> None:
    """학습 스크립트의 명령에 모터의 값을 고르는 인자 셋을 더한다."""
    parser.add_argument("--motors", type=Path, default=None, help="모터 값의 json. 없으면 로봇 파일의 모터")
    parser.add_argument(
        "--spread-of-the-motors",
        type=float,
        default=DEFAULT_SPREAD_OF_THE_MOTORS,
        help="에피소드마다 값을 바꾸는 폭. 1이면 바꾸지 않고, 2이면 절반에서 두 배 사이다",
    )
    parser.add_argument(
        "--longest-delay",
        type=int,
        default=DEFAULT_LONGEST_DELAY_IN_PHYSICS_STEPS,
        help="값을 바꿀 때 가장 긴 지연(물리 계산의 수, 한 번이 1/300초)",
    )


def motors_asked_by(arguments: argparse.Namespace) -> MotorsOfTheTraining:
    center = MOTORS_OF_THE_ROBOT_FILE
    if arguments.motors is not None:
        center = load_the_motors(arguments.motors)
    return MotorsOfTheTraining(center, arguments.spread_of_the_motors, arguments.longest_delay)


def longest_delay_of(motors: MotorsOfTheTraining) -> int:
    """이 학습에서 나올 수 있는 가장 긴 지연. 모터를 바꾸지 않으면 가운데 값의 지연 하나뿐이다."""
    if motors.are_random():
        return motors.longest_delay_in_physics_steps
    return motors.center.physics_steps_of_the_delay


def facts_about_the_motors(motors: MotorsOfTheTraining) -> dict[str, object]:
    """정책 파일에 함께 적어 둘 것: 어느 모터로 배웠는가."""
    return {
        KEY_OF_THE_MOTORS_IN_THE_FACTS: asdict(motors.center),
        "stiffness_of_the_motors": list(motors.center.stiffness),
        "spread_of_the_motors": motors.spread,
        "longest_delay_in_physics_steps": longest_delay_of(motors),
    }


def motors_that_the_policy_learned_with(facts_of_the_training: dict[str, object]) -> MotorsOfTheTraining:
    """정책이 배운 팔의 모터(가운데 값). 적혀 있지 않으면 로봇 파일의 모터로 배운 것이다."""
    if KEY_OF_THE_MOTORS_IN_THE_FACTS not in facts_of_the_training:
        return TRAINING_WITH_THE_ROBOT_FILE
    return MotorsOfTheTraining(MotorValues(**facts_of_the_training[KEY_OF_THE_MOTORS_IN_THE_FACTS]))


def move_with_a_delay(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    indices_of_the_actuators: list[int],
    targets: numpy.ndarray,
    physics_steps_of_the_delay: int,
    number_of_physics_steps: int,
) -> None:
    """새 목표를 주고 물리를 계산한다. 새 목표는 지연만큼 늦게 닿고, 그동안은 앞의 목표를 따라간다."""
    if not 0 <= physics_steps_of_the_delay < number_of_physics_steps:
        raise ValueError(f"지연이 명령 하나의 시간보다 깁니다: {physics_steps_of_the_delay}")
    if physics_steps_of_the_delay > 0:
        mujoco.mj_step(model, data, nstep=physics_steps_of_the_delay)
    data.ctrl[indices_of_the_actuators] = targets
    mujoco.mj_step(model, data, nstep=number_of_physics_steps - physics_steps_of_the_delay)


def put_the_motors_into(model: mujoco.MjModel, motors: MotorValues) -> None:
    """모델의 팔 관절 여섯 개와 구동기 여섯 개의 값을 바꾼다. 지연은 모델이 아니라 명령을 주는 쪽에서 다룬다."""
    indices_of_the_actuators = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
    indices_of_the_joints = [int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
    model.actuator_gainprm[indices_of_the_actuators, COLUMN_OF_THE_STIFFNESS_IN_THE_GAIN] = motors.stiffness
    model.actuator_biasprm[indices_of_the_actuators, COLUMN_OF_THE_STIFFNESS_IN_THE_BIAS] = -numpy.asarray(
        motors.stiffness
    )
    model.actuator_biasprm[indices_of_the_actuators, COLUMN_OF_THE_DAMPING_IN_THE_BIAS] = -numpy.asarray(
        motors.damping_of_the_controller
    )
    model.dof_damping[indices_of_the_joints] = motors.damping_of_the_joint
    model.dof_frictionloss[indices_of_the_joints] = motors.friction
    model.dof_armature[indices_of_the_joints] = motors.inertia_of_the_rotor
    model.dof_solref[indices_of_the_joints] = (
        PHYSICS_STEPS_FOR_THE_FRICTION_TO_ACT * model.opt.timestep,
        DAMPING_RATIO_OF_THE_FRICTION,
    )
    model.dof_solimp[indices_of_the_joints] = HARDNESS_OF_THE_FRICTION
