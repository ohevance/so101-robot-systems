"""책상 장면의 물리를 실제 시간에 맞춰 계산하고, 팔의 모터를 가짜 모터 버스에 잇는다.

과제 환경(So101TableEnvironment)은 정책이 행동을 줄 때마다 1/30초를 계산하고 멈춘다. 정책이 아무리 늦어도 세계가
기다려 준다. 실제 로봇은 그렇지 않다. 여기서는 스레드 하나가 1초에 300번 물리를 계산하며 누구도 기다리지 않는다.

  드라이버 → (가짜 포트) → 모터의 목표 → 물리 한 스텝 → 모터의 자리 → (가짜 포트) → 드라이버
                                          └→ copy_into: 그 순간의 복사본(카메라와 판정이 쓴다)
"""

import threading
import time
from dataclasses import dataclass

import mujoco
import numpy
from calibration_of_the_arm import CalibrationOfTheArm
from numpy.typing import NDArray
from so101_table_environment import (
    SECONDS_OF_ONE_PHYSICS_STEP,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from so101_table_judgment import JudgmentOfTheBlock
from so101_table_scene import (
    NAME_OF_THE_BLOCK,
    NUMBER_OF_POSITION_VALUES,
    NUMBER_OF_QUATERNION_VALUES,
    NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY,
    SIDE_OF_THE_BLOCK,
)
from stand_in_motors import OrdersToTheMotors, StandInMotors

# 계산이 이보다 많이 밀리면(100ms) 따라잡지 않고 그만큼의 시간을 버린다. 버린 수는 세어 둔다.
MOST_STEPS_TO_CATCH_UP = 30
FULL_LOAD_IN_THOUSANDTHS = 1000


@dataclass(frozen=True)
class PlaceForTheBlock:
    """책상 위의 자리(m)와 방향(rad)."""

    forward: float
    left: float
    turn: float


@dataclass(frozen=True)
class StepsToDo:
    """지금 계산할 스텝의 수와, 너무 밀려서 버릴 스텝의 수."""

    to_compute: int
    to_give_up: int


def steps_due(seconds_since_the_start: float, steps_done: int) -> StepsToDo:
    """실제 시간을 따라가려면 지금 몇 스텝을 계산해야 하는가."""
    steps_behind = int(seconds_since_the_start / SECONDS_OF_ONE_PHYSICS_STEP) - steps_done
    if steps_behind <= 0:
        return StepsToDo(0, 0)
    steps_to_give_up = max(0, steps_behind - MOST_STEPS_TO_CATCH_UP)
    return StepsToDo(steps_behind - steps_to_give_up, steps_to_give_up)


class MomentOfTheScene:
    """어느 한 순간의 장면을 복사한 것. 물리가 계속 나아가도 이것은 그대로다. 한 스레드에서만 쓴다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.environment = So101TableEnvironment(model)
        self.number_of_the_placement = 0

    @property
    def data(self) -> mujoco.MjData:
        return self.environment.data

    @property
    def seconds_of_the_physics(self) -> float:
        return float(self.environment.data.time)

    def judgment(self) -> JudgmentOfTheBlock:
        return self.environment.judgment_of_the_block()


class ArmInRealTime:
    """팔, 책상, 블록, 상자가 있는 세계. start 뒤로 스스로 흐른다."""

    def __init__(self, calibration: CalibrationOfTheArm, motors: StandInMotors) -> None:
        self.model = build_the_model_of_the_environment()
        self.steps_given_up = 0
        self._calibration = calibration
        self._motors = motors
        self._world = So101TableEnvironment(self.model)
        self._number_of_the_placement = 0
        self._largest_forces = self.model.actuator_forcerange[self._world.indices_of_the_actuators, 1].copy()
        self._give_every_motor_a_group_of_its_own()
        self._lock = threading.Lock()
        self._should_stop = threading.Event()
        self._thread = threading.Thread(target=self._keep_up_with_the_clock, name="physics", daemon=True)

    def start(self) -> None:
        self._show_the_motors()
        self._thread.start()

    def stop(self) -> None:
        self._should_stop.set()
        self._thread.join()

    def copy_into(self, moment: MomentOfTheScene) -> None:
        """지금의 장면을 복사한다. 그리는 데 걸리는 시간 동안 물리가 멈추지 않게 하려는 것이다."""
        with self._lock:
            mujoco.mj_copyData(moment.data, self.model, self._world.data)
            moment.number_of_the_placement = self._number_of_the_placement

    def place_the_block(self, place: PlaceForTheBlock) -> int:
        """블록을 그 자리에 멈춘 채로 놓고, 몇 번째로 놓은 것인지 돌려준다. 팔은 그대로 둔다."""
        block = self.model.joint(NAME_OF_THE_BLOCK)
        first_position = int(block.qposadr[0])
        first_quaternion = first_position + NUMBER_OF_POSITION_VALUES
        first_velocity = int(block.dofadr[0])
        half_turn = place.turn / 2
        with self._lock:
            data = self._world.data
            data.qpos[first_position:first_quaternion] = (place.forward, place.left, SIDE_OF_THE_BLOCK / 2)
            data.qpos[first_quaternion : first_quaternion + NUMBER_OF_QUATERNION_VALUES] = (
                numpy.cos(half_turn),
                0.0,
                0.0,
                numpy.sin(half_turn),
            )
            data.qvel[first_velocity : first_velocity + NUMBER_OF_VELOCITY_VALUES_OF_A_FREE_BODY] = 0.0
            self._number_of_the_placement += 1
            return self._number_of_the_placement

    def _keep_up_with_the_clock(self) -> None:
        start = time.monotonic()
        steps_done = 0
        while not self._should_stop.is_set():
            due = steps_due(time.monotonic() - start, steps_done)
            for _ in range(due.to_compute):
                self._do_one_step()
            steps_done += due.to_compute + due.to_give_up
            self.steps_given_up += due.to_give_up
            time_of_the_next_step = start + (steps_done + 1) * SECONDS_OF_ONE_PHYSICS_STEP
            time.sleep(max(0.0, time_of_the_next_step - time.monotonic()))

    def _do_one_step(self) -> None:
        orders = self._motors.orders()
        with self._lock:
            self._obey(orders)
            mujoco.mj_step(self.model, self._world.data)
            self._show_the_motors()

    def _obey(self, orders: OrdersToTheMotors) -> None:
        """힘을 준 모터는 목표로 가고, 힘을 뺀 모터는 아무 힘도 내지 않는다."""
        self._world.data.ctrl[self._world.indices_of_the_actuators] = self._calibration.angles_of(orders.goals_in_ticks)
        groups_without_force = 0
        for i, holds in enumerate(orders.holds_its_place):
            if not holds:
                groups_without_force |= 1 << i
        self.model.opt.disableactuator = groups_without_force

    def _show_the_motors(self) -> None:
        data = self._world.data
        angles = data.qpos[self._world.addresses_of_the_joint_positions]
        speeds = data.qvel[self._world.addresses_of_the_joint_velocities]
        shares_of_the_force = data.actuator_force[self._world.indices_of_the_actuators] / self._largest_forces
        self._motors.show(
            self._calibration.nearest_ticks_of(angles),
            self._calibration.ticks_per_second_of(speeds),
            self._loads_from(shares_of_the_force),
        )

    def _loads_from(self, shares_of_the_force: NDArray[numpy.float64]) -> NDArray[numpy.int64]:
        return numpy.rint(shares_of_the_force * FULL_LOAD_IN_THOUSANDTHS).astype(numpy.int64)

    def _give_every_motor_a_group_of_its_own(self) -> None:
        """MuJoCo는 구동기를 묶음(group)으로 끈다. 모터 하나만 끌 수 있게 저마다 다른 묶음에 넣는다."""
        for number, index in enumerate(self._world.indices_of_the_actuators):
            self.model.actuator_group[index] = number
