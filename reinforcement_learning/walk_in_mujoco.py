"""Isaac Lab에서 배운 보행 정책을 MuJoCo(CPU)의 다른 모델에서 걷게 한다.

정책은 다시 배우지 않는다. 배울 때와 같은 것(몸통의 빠르기와 기울기, 명령, 관절의 각도와 빠르기, 앞의 행동)을 같은
차례로 보여 주고, 정책이 낸 것을 배울 때와 같은 모터의 값으로 관절에 준다. 정책은 1/50초마다, 물리는 1/200초마다
계산한다(바닥을 단단하게 할 때는 1/400초).

명령도 배울 때와 같다. 10초마다 앞과 옆의 빠르기를 새로 뽑고, 도는 빠르기는 바라볼 방향까지 남은 각도의 절반이다. 50번에
한 번은 서 있으라고 한다. 넘어짐은 몸통이 바닥에 닿거나, 몸통이 시작한 높이의 35%보다 낮아진 것이다.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy
import torch
from walking_robots import WalkingRobot

SECONDS_OF_A_CONTROL_STEP = 0.02
SECONDS_OF_A_PHYSICS_STEP = 0.005
# MuJoCo의 기본값에서 바닥은 닿은 것을 0.02초에 걸쳐 밀어낸다. 그동안 발이 조금 눌려 들어간다. 배울 때의 바닥은 훨씬
# 단단했고(버티는 힘 160,000, 늦추는 힘 1,100), 물리는 2.5ms마다 셈했다(params/env.yaml). 그 값을 그대로 넣으면 여기서는
# 셈이 흔들려 로봇이 튄다. 흔들리지 않는 0.005초를 쓰고, 물리의 스텝은 배울 때와 같게 한다.
SECONDS_A_FIRM_FLOOR_TAKES = 0.005
SECONDS_OF_A_FINER_PHYSICS_STEP = 0.0025
SECONDS_OF_A_WALK = 20.0
SECONDS_OF_A_COMMAND = 10.0
SHARE_OF_STANDING_STILL = 0.02
SPEED_OF_TURNING_FOR_AN_ANGLE = 0.5
FASTEST_TURNING = 1.0
SPREAD_OF_THE_SPEEDS_AT_THE_START = 0.5
SHORTEST_TIME_TO_A_PUSH, LONGEST_TIME_TO_A_PUSH = 10.0, 15.0
SHARE_OF_THE_HEIGHT_OF_A_FALL = 0.35
NUMBER_OF_BASE_SPEEDS = 6
BODY_OF_THE_FLOOR = 0
DOWNWARD = numpy.array([0.0, 0.0, -1.0])

# 배울 때 관측에 섞은 잡음의 폭(고른 분포의 끝): 몸통의 빠르기, 도는 빠르기, 기울기, 관절의 각도, 관절의 빠르기.
NOISE_OF_THE_SPEED, NOISE_OF_THE_TURNING, NOISE_OF_THE_TILT = 0.1, 0.2, 0.05
NOISE_OF_THE_ANGLES, NOISE_OF_THE_JOINT_SPEEDS = 0.01, 1.5


@dataclass(frozen=True)
class ThingsThatAreChanged:
    """모델이나 시험에서 바꾸는 것. 아무것도 적지 않으면 모델 그대로다."""

    speed_of_a_push: float = 0.0  # m/s. 앞뒤와 옆으로 이만큼까지 갑자기 밀린다
    friction_of_the_floor: float | None = None
    times_heavier_trunk: float = 1.0
    damping_of_the_joints: float | None = None  # N·m·s/rad
    has_a_firm_floor: bool = False
    steps_of_delay: int = 0  # 정책의 행동이 늦게 닿는 스텝
    has_noisy_sensors: bool = False


NOTHING_IS_CHANGED = ThingsThatAreChanged()


@dataclass(frozen=True)
class EndOfAWalk:
    has_fallen: bool
    seconds: float
    miss_of_the_speed: float  # m/s. 명령한 빠르기와 몸통의 빠르기의 차이의 평균
    miss_of_the_turning: float  # rad/s


@dataclass(frozen=True)
class MomentOfAWalk:
    """영상을 그릴 때 쓰는 한 스텝의 모습."""

    positions: numpy.ndarray
    command: numpy.ndarray
    speed: numpy.ndarray
    was_just_pushed: bool


def model_of(robot: WalkingRobot, changes: ThingsThatAreChanged) -> mujoco.MjModel:
    """Menagerie의 모델에서 모터만 배울 때의 것으로 바꾼다. 모터의 힘은 두 모델이 적은 것 가운데 약한 쪽을 쓴다."""
    specification = mujoco.MjSpec.from_file(str(robot.file_of_the_scene))
    limits = strongest_torques_in(specification.compile())
    for actuator in list(specification.actuators):
        specification.delete(actuator)
    values = zip(robot.joints, robot.stiffness, robot.damping, robot.strongest_torques, strict=True)
    for joint, stiffness, damping, strongest in values:
        limit = min(strongest, limits[joint])
        motor = specification.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        motor.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        motor.gainprm[0] = stiffness
        motor.biasprm[1] = -stiffness
        motor.biasprm[2] = -damping
        motor.forcelimited = True
        motor.forcerange = [-limit, limit]
    specification.option.timestep = SECONDS_OF_A_PHYSICS_STEP
    specification.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model = specification.compile()
    change_the_model(model, robot, changes)
    return model


def strongest_torques_in(model: mujoco.MjModel) -> dict[str, float]:
    """모델에 적힌 모터마다의 가장 큰 힘(N·m). 모터의 종류에 따라 적힌 곳이 다르다."""
    limits = {}
    for number in range(model.nu):
        joint = model.joint(model.actuator_trnid[number, 0]).name
        limits[joint] = float(model.actuator_ctrlrange[number, 1])
        if model.actuator_forcelimited[number]:
            limits[joint] = float(model.actuator_forcerange[number, 1])
    return limits


def change_the_model(model: mujoco.MjModel, robot: WalkingRobot, changes: ThingsThatAreChanged) -> None:
    if changes.friction_of_the_floor is not None:
        # 닿은 두 물건 가운데 큰 마찰이 쓰이므로 로봇과 바닥을 함께 바꾼다.
        model.geom_friction[:, 0] = changes.friction_of_the_floor
    if changes.damping_of_the_joints is not None:
        model.dof_damping[NUMBER_OF_BASE_SPEEDS:] = changes.damping_of_the_joints
    if changes.has_a_firm_floor:
        model.geom_solref[:, 0] = SECONDS_A_FIRM_FLOOR_TAKES
        model.opt.timestep = SECONDS_OF_A_FINER_PHYSICS_STEP
    if changes.times_heavier_trunk != 1.0:
        trunk = model.body(robot.body_that_must_not_touch).id
        model.body_mass[trunk] *= changes.times_heavier_trunk
        model.body_inertia[trunk] *= changes.times_heavier_trunk
        # 무게에서 미리 셈해 둔 값들을 다시 셈한다.
        mujoco.mj_setConst(model, mujoco.MjData(model))


class CommandToWalk:
    """Isaac Lab의 명령: 앞과 옆의 빠르기, 바라볼 방향, 서 있으라는 것."""

    def __init__(self, robot: WalkingRobot, random_numbers: numpy.random.Generator) -> None:
        self.robot = robot
        self.random_numbers = random_numbers
        self.choose()

    def choose(self) -> None:
        forward = self.random_numbers.uniform(*self.robot.speeds_forward)
        sideways = self.random_numbers.uniform(*self.robot.speeds_sideways)
        self.speeds = numpy.array([forward, sideways])
        self.heading = float(self.random_numbers.uniform(-math.pi, math.pi))
        self.is_standing_still = bool(self.random_numbers.random() < SHARE_OF_STANDING_STILL)

    def seen_from(self, heading_now: float) -> numpy.ndarray:
        """앞, 옆, 도는 빠르기."""
        if self.is_standing_still:
            return numpy.zeros(3)
        left_to_turn = (self.heading - heading_now + math.pi) % (2.0 * math.pi) - math.pi
        turning = numpy.clip(SPEED_OF_TURNING_FOR_AN_ANGLE * left_to_turn, -FASTEST_TURNING, FASTEST_TURNING)
        return numpy.array([*self.speeds, turning])


class RobotInMujoco:
    """MuJoCo의 로봇 한 대. 정책이 보는 것을 만들고, 정책이 낸 것을 관절에 준다."""

    def __init__(self, robot: WalkingRobot, changes: ThingsThatAreChanged) -> None:
        self.robot = robot
        self.changes = changes
        self.model = model_of(robot, changes)
        self.data = mujoco.MjData(self.model)
        self.physics_steps_of_a_control_step = round(SECONDS_OF_A_CONTROL_STEP / self.model.opt.timestep)
        self.start_angles = numpy.array(robot.start_angles)
        joints = [self.model.joint(name) for name in robot.joints]
        self.places_of_the_angles = numpy.array([joint.qposadr[0] for joint in joints])
        self.places_of_the_speeds = numpy.array([joint.dofadr[0] for joint in joints])
        self.base = self.model.body(robot.body_of_the_base).id
        self.trunk = self.model.body(robot.body_that_must_not_touch).id

    def stand_up(self, random_numbers: numpy.random.Generator) -> None:
        """배울 때처럼 아무 방향이나 보고, 조금 흔들리는 채로 시작한다."""
        mujoco.mj_resetData(self.model, self.data)
        heading = random_numbers.uniform(-math.pi, math.pi)
        self.data.qpos[2] = self.robot.height_at_the_start
        self.data.qpos[3:7] = (math.cos(heading / 2.0), 0.0, 0.0, math.sin(heading / 2.0))
        self.data.qpos[self.places_of_the_angles] = self.start_angles
        self.data.qvel[:NUMBER_OF_BASE_SPEEDS] = random_numbers.uniform(
            -SPREAD_OF_THE_SPEEDS_AT_THE_START, SPREAD_OF_THE_SPEEDS_AT_THE_START, NUMBER_OF_BASE_SPEEDS
        )
        mujoco.mj_forward(self.model, self.data)

    def axes_of_the_base(self) -> numpy.ndarray:
        return self.data.xmat[self.base].reshape(3, 3)

    def heading(self) -> float:
        axes = self.axes_of_the_base()
        return math.atan2(axes[1, 0], axes[0, 0])

    def speeds_of_the_base(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """몸통이 가는 빠르기와 도는 빠르기. 몸통에서 본 값이다."""
        speeds = numpy.zeros(NUMBER_OF_BASE_SPEEDS)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base, speeds, 0)
        axes = self.axes_of_the_base()
        return axes.T @ speeds[3:], axes.T @ speeds[:3]

    def what_the_policy_sees(self, command: numpy.ndarray, last_action: numpy.ndarray) -> list[numpy.ndarray]:
        speed, turning = self.speeds_of_the_base()
        angles = self.data.qpos[self.places_of_the_angles] - self.start_angles
        joint_speeds = self.data.qvel[self.places_of_the_speeds]
        tilt = self.axes_of_the_base().T @ DOWNWARD
        return [speed, turning, tilt, command, angles, joint_speeds, last_action]

    def move(self, action: numpy.ndarray) -> None:
        self.data.ctrl[:] = self.start_angles + self.robot.size_of_an_action * action
        for _ in range(self.physics_steps_of_a_control_step):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def push(self, random_numbers: numpy.random.Generator) -> None:
        strongest = self.changes.speed_of_a_push
        self.data.qvel[:2] += random_numbers.uniform(-strongest, strongest, 2)
        mujoco.mj_forward(self.model, self.data)

    def has_fallen(self) -> bool:
        if self.data.qpos[2] < SHARE_OF_THE_HEIGHT_OF_A_FALL * self.robot.height_at_the_start:
            return True
        for contact in self.data.contact:
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            if self.trunk in bodies and BODY_OF_THE_FLOOR in bodies:
                return True
        return False


def with_the_noise_of_the_training(
    parts: list[numpy.ndarray], random_numbers: numpy.random.Generator
) -> list[numpy.ndarray]:
    """명령과 앞의 행동에는 잡음이 없다."""
    widths = (
        NOISE_OF_THE_SPEED,
        NOISE_OF_THE_TURNING,
        NOISE_OF_THE_TILT,
        0.0,
        NOISE_OF_THE_ANGLES,
        NOISE_OF_THE_JOINT_SPEEDS,
        0.0,
    )
    noisy = []
    for part, width in zip(parts, widths, strict=True):
        noisy.append(part + random_numbers.uniform(-width, width, len(part)))
    return noisy


def walk_once(
    body: RobotInMujoco,
    policy: torch.jit.ScriptModule,
    seed: int,
    look_at: Callable[[MomentOfAWalk], None] | None = None,
) -> EndOfAWalk:
    """20초 동안 명령대로 걷게 한다. 넘어지면 거기서 끝난다."""
    random_numbers = numpy.random.default_rng(seed)
    body.stand_up(random_numbers)
    command = CommandToWalk(body.robot, random_numbers)
    changes = body.changes
    action = numpy.zeros(len(body.robot.joints), dtype=numpy.float32)
    waiting = [action] * changes.steps_of_delay
    second_of_the_push = random_numbers.uniform(SHORTEST_TIME_TO_A_PUSH, LONGEST_TIME_TO_A_PUSH)
    misses = []
    steps_of_a_command = round(SECONDS_OF_A_COMMAND / SECONDS_OF_A_CONTROL_STEP)
    has_fallen = False
    for step in range(round(SECONDS_OF_A_WALK / SECONDS_OF_A_CONTROL_STEP)):
        if step > 0 and step % steps_of_a_command == 0:
            command.choose()
        is_pushed = changes.speed_of_a_push > 0.0 and step * SECONDS_OF_A_CONTROL_STEP >= second_of_the_push
        if is_pushed:
            body.push(random_numbers)
            second_of_the_push += random_numbers.uniform(SHORTEST_TIME_TO_A_PUSH, LONGEST_TIME_TO_A_PUSH)
        wanted = command.seen_from(body.heading())
        parts = body.what_the_policy_sees(wanted, action)
        speed, turning = parts[0], parts[1]
        misses.append((float(numpy.linalg.norm(wanted[:2] - speed[:2])), abs(float(wanted[2] - turning[2]))))
        if look_at is not None:
            look_at(MomentOfAWalk(body.data.qpos.copy(), wanted, speed.copy(), is_pushed))
        if changes.has_noisy_sensors:
            parts = with_the_noise_of_the_training(parts, random_numbers)
        seen = numpy.concatenate(parts).astype(numpy.float32)
        with torch.no_grad():
            action = policy(torch.from_numpy(seen[None]))[0].numpy()
        waiting.append(action)
        body.move(waiting.pop(0))
        has_fallen = body.has_fallen()
        if has_fallen:
            break
    miss_of_the_speed, miss_of_the_turning = numpy.mean(misses, axis=0).tolist()
    seconds = len(misses) * SECONDS_OF_A_CONTROL_STEP
    return EndOfAWalk(has_fallen, round(seconds, 2), miss_of_the_speed, miss_of_the_turning)


def load_the_policy_of(robot: WalkingRobot) -> torch.jit.ScriptModule:
    return torch.jit.load(str(robot.file_of_the_policy), map_location="cpu").eval()
