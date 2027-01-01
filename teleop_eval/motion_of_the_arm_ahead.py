"""팔이 조금 뒤에 어디에 있을지를 팔의 모형으로 셈한다.

정책이 지금의 장면을 보고 낸 목표는 시간이 지나야 모터에 닿는다. 그동안 팔은 앞에서 받은 목표를 따라간다. 어디로 가라고
했는지 알고 팔의 무게와 모터의 힘도 알므로, 목표가 닿을 때 팔이 있을 자리를 미리 셈할 수 있다.

셈은 MuJoCo의 물리다. 1/300초씩 나아가고, 제어기처럼 1초에 100번 목표를 정한 폭까지 옮긴다. 팔이 빈 곳에서 움직인다고
본다(닿는 것을 셈하지 않는다). 20ms 앞을 셈하는 데 0.3ms쯤 걸린다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy
from motors_of_the_so101 import MotorValues, put_the_motors_into
from numpy.typing import NDArray
from so101_table_environment import SECONDS_OF_ONE_PHYSICS_STEP, build_the_model_of_the_environment
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

NANOSECONDS_IN_A_SECOND = 1_000_000_000
NANOSECONDS_OF_ONE_PHYSICS_STEP = round(SECONDS_OF_ONE_PHYSICS_STEP * NANOSECONDS_IN_A_SECOND)
# 제어기는 1초에 100번 돈다. 물리 스텝 셋이 한 주기다.
PHYSICS_STEPS_OF_ONE_CYCLE = 3
# 셈이 끝없이 길어지지 않게 한다. 찍힌 지 0.1초가 넘은 장면의 목표는 제어기도 받지 않는다.
LONGEST_LOOK_AHEAD_NS = 200_000_000


@dataclass(frozen=True)
class ArmAtAMoment:
    """한 순간의 팔. 각도는 rad, 속도는 rad/s다."""

    time_ns: int
    angles: NDArray[numpy.float64]
    speeds: NDArray[numpy.float64]
    # 모터에 보내고 있는 목표와, 제어기가 향해 가는 목표.
    commanded: NDArray[numpy.float64]
    destination: NDArray[numpy.float64]
    # 지금 팔을 쥔 정책이 보낸 목표 가운데 제어기가 마지막으로 받은 것의 번호. 아직 없으면 0이다.
    number_of_the_last_targets: int


@dataclass(frozen=True)
class TargetsOnTheirWay:
    """보냈지만 제어기가 아직 받지 않은 목표와, 닿을 시각."""

    time_of_the_arrival_ns: int
    targets: NDArray[numpy.float64]


class MotionOfTheArmAhead:
    def __init__(self, largest_speeds: Sequence[float], motors: MotorValues | None) -> None:
        """largest_speeds는 제어기가 목표를 옮기는 가장 빠른 속도(rad/s)다. motors를 주지 않으면 로봇 파일의 모터다."""
        self._largest_steps = numpy.asarray(largest_speeds) * PHYSICS_STEPS_OF_ONE_CYCLE * SECONDS_OF_ONE_PHYSICS_STEP
        self._model = build_the_model_of_the_environment()
        self._model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        if motors is not None:
            put_the_motors_into(self._model, motors)
        self._data = mujoco.MjData(self._model)
        self._positions = [int(self._model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self._speeds = [int(self._model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self._actuators = [int(self._model.actuator(name).id) for name in NAMES_OF_THE_ARM_JOINTS]

    def arm_at(self, time_ns: int, arm: ArmAtAMoment, on_their_way: Sequence[TargetsOnTheirWay]) -> ArmAtAMoment:
        """그 시각의 팔. arm은 앞서 잰 팔이고, on_their_way는 보낸 차례로 놓는다."""
        time_ahead_ns = min(time_ns - arm.time_ns, LONGEST_LOOK_AHEAD_NS)
        steps_ahead = max(0, round(time_ahead_ns / NANOSECONDS_OF_ONE_PHYSICS_STEP))
        destination = arm.destination
        commanded = arm.commanded
        number_that_arrived = 0
        self._put_the_arm_at(arm)
        for step in range(steps_ahead):
            time_of_the_step_ns = arm.time_ns + step * NANOSECONDS_OF_ONE_PHYSICS_STEP
            for coming in on_their_way[number_that_arrived:]:
                if coming.time_of_the_arrival_ns > time_of_the_step_ns:
                    break
                destination = coming.targets
                number_that_arrived += 1
            if step % PHYSICS_STEPS_OF_ONE_CYCLE == 0:
                change = numpy.clip(destination - commanded, -self._largest_steps, self._largest_steps)
                commanded = commanded + change
                self._data.ctrl[self._actuators] = commanded
            mujoco.mj_step(self._model, self._data)
        return ArmAtAMoment(
            time_ns=arm.time_ns + steps_ahead * NANOSECONDS_OF_ONE_PHYSICS_STEP,
            angles=self._data.qpos[self._positions].copy(),
            speeds=self._data.qvel[self._speeds].copy(),
            commanded=commanded,
            destination=destination,
            number_of_the_last_targets=arm.number_of_the_last_targets + number_that_arrived,
        )

    def _put_the_arm_at(self, arm: ArmAtAMoment) -> None:
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[self._positions] = arm.angles
        self._data.qvel[self._speeds] = arm.speeds
        self._data.ctrl[self._actuators] = arm.commanded
