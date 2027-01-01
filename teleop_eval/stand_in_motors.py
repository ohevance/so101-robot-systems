"""가짜 모터 버스를 Python에서 쓴다. C++ 라이브러리(teleop_eval/motor_bus의 stand_in)를 부른다.

드라이버는 이 가짜 포트를 실제 팔의 포트처럼 열고, 실제 모터와 같은 바이트로 묻고 답을 받는다. 시뮬레이션은 물리를
계산할 때마다 모터의 상태를 보여 주고(show), 드라이버가 시킨 목표를 읽는다(orders).

    with StandInMotors("/tmp/so101_follower", (1, 2, 3, 4, 5, 6)) as motors:
        motors.show(positions_in_ticks, speeds_in_ticks_per_second, loads_in_thousandths)
        orders = motors.orders()

라이브러리는 CMake로 먼저 빌드한다(cmake --preset release). 다른 폴더에 빌드했으면 환경 변수 MOTOR_BUS_BUILD에 그
폴더를 적는다.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import TracebackType

import numpy
from numpy.typing import NDArray

NAME_OF_THE_LIBRARY = "libmotor_bus_stand_in_c.so"
USUAL_FOLDER_OF_THE_BUILD = Path(__file__).resolve().parent / "motor_bus" / "build" / "release"
VARIABLE_WITH_THE_FOLDER = "MOTOR_BUS_BUILD"

DONE = 0
# 실제 팔로워에서 읽은 값에 맞춘 것이다(2026-12-12: 12.4V, 30~32도).
VOLTAGE_OF_THE_SUPPLY = 12.4
TEMPERATURE_IN_CELSIUS = 31
# 멈춘 채 온 힘을 낼 때의 전류다(제작사의 값, 12V).
CURRENT_AT_FULL_LOAD_IN_MILLIAMPERES = 2700
THOUSANDTHS_IN_ONE = 1000


class StandInMotorError(RuntimeError):
    """가짜 모터를 만들거나 쓰지 못했다. 까닭은 C++ 쪽이 적은 글이다."""


@dataclass(frozen=True)
class OrdersToTheMotors:
    """드라이버가 시킨 것. 순서는 모터의 번호를 준 순서다."""

    goals_in_ticks: NDArray[numpy.int64]
    # 거짓인 모터는 힘을 빼고 있다.
    holds_its_place: NDArray[numpy.bool_]


class StandInMotors:
    """가짜 포트 하나에 이어진 가짜 모터들. with로 쓰거나 close를 부른다."""

    def __init__(self, path_of_the_port: str, ids: tuple[int, ...]) -> None:
        self.ids = ids
        self._library = library_of_the_stand_in()
        self._bus = ctypes.c_void_p()
        ids_in_c = (ctypes.c_uint8 * len(ids))(*ids)
        outcome = self._library.stand_in_bus_open(
            path_of_the_port.encode(), ids_in_c, len(ids), ctypes.byref(self._bus)
        )
        self._refuse_a_failure(outcome)
        self._states = (StateInC * len(ids))()
        self._orders = (OrderInC * len(ids))()
        # 시험하는 쪽이 바꾸고 show가 읽는다. 값 하나라 잠그지 않는다.
        self._temperatures = [TEMPERATURE_IN_CELSIUS] * len(ids)

    def __enter__(self) -> StandInMotors:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, failure: BaseException | None, place: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._bus.value is not None:
            self._library.stand_in_bus_close(self._bus)
            self._bus = ctypes.c_void_p()

    def show(
        self,
        positions_in_ticks: NDArray[numpy.int64],
        speeds_in_ticks_per_second: NDArray[numpy.int64],
        loads_in_thousandths: NDArray[numpy.int64],
    ) -> None:
        """모터마다의 지금 상태. 드라이버가 다음에 물으면 이 값으로 답한다."""
        for i, state in enumerate(self._states):
            load = int(loads_in_thousandths[i])
            state.position_in_ticks = int(positions_in_ticks[i])
            state.speed_in_ticks_per_second = int(speeds_in_ticks_per_second[i])
            state.load_in_thousandths = load
            state.voltage_in_volts = VOLTAGE_OF_THE_SUPPLY
            state.temperature_in_celsius = self._temperatures[i]
            state.current_in_milliamperes = abs(load) * CURRENT_AT_FULL_LOAD_IN_MILLIAMPERES // THOUSANDTHS_IN_ONE
            state.alarms = 0
        self._refuse_a_failure(self._library.stand_in_bus_show(self._bus, self._states, len(self.ids)))

    def orders(self) -> OrdersToTheMotors:
        self._refuse_a_failure(self._library.stand_in_bus_orders(self._bus, self._orders, len(self.ids)))
        goals = [order.goal_in_ticks for order in self._orders]
        holds = [order.holds_its_place != 0 for order in self._orders]
        return OrdersToTheMotors(numpy.array(goals, dtype=numpy.int64), numpy.array(holds, dtype=numpy.bool_))

    def silence(self, id_of_the_motor: int) -> None:
        """그 모터가 답하지 않게 한다."""
        self._refuse_a_failure(self._library.stand_in_bus_silence(self._bus, id_of_the_motor))

    def let_it_answer_again(self, id_of_the_motor: int) -> None:
        self._refuse_a_failure(self._library.stand_in_bus_let_it_answer_again(self._bus, id_of_the_motor))

    def spoil_one_answer_in(self, number_of_answers: int) -> None:
        """답을 이만큼 보낼 때마다 하나를 깨뜨린다. 0이면 깨뜨리지 않는다."""
        self._refuse_a_failure(self._library.stand_in_bus_spoil_one_answer_in(self._bus, number_of_answers))

    def change_the_temperature(self, id_of_the_motor: int, celsius: int) -> None:
        """다음 show부터 그 모터는 이 온도라고 답한다."""
        self._temperatures[self.ids.index(id_of_the_motor)] = celsius

    def unplug(self) -> None:
        """케이블을 뺀다. 드라이버가 연 포트는 끊긴다."""
        self._refuse_a_failure(self._library.stand_in_bus_unplug(self._bus))

    def plug_in(self) -> None:
        self._refuse_a_failure(self._library.stand_in_bus_plug_in(self._bus))

    def _refuse_a_failure(self, outcome: int) -> None:
        if outcome != DONE:
            raise StandInMotorError(self._library.stand_in_bus_last_failure().decode())


class StateInC(ctypes.Structure):
    """c_interface.h의 StandInBusState."""

    _fields_ = (
        ("position_in_ticks", ctypes.c_int32),
        ("speed_in_ticks_per_second", ctypes.c_int32),
        ("load_in_thousandths", ctypes.c_int32),
        ("voltage_in_volts", ctypes.c_double),
        ("temperature_in_celsius", ctypes.c_int32),
        ("current_in_milliamperes", ctypes.c_int32),
        ("alarms", ctypes.c_uint8),
    )


class OrderInC(ctypes.Structure):
    """c_interface.h의 StandInBusOrder."""

    _fields_ = (
        ("goal_in_ticks", ctypes.c_int32),
        ("holds_its_place", ctypes.c_uint8),
    )


def path_of_the_library() -> Path:
    folder_given = os.environ.get(VARIABLE_WITH_THE_FOLDER)
    if folder_given is not None:
        return Path(folder_given) / NAME_OF_THE_LIBRARY
    return USUAL_FOLDER_OF_THE_BUILD / NAME_OF_THE_LIBRARY


@cache
def library_of_the_stand_in() -> ctypes.CDLL:
    """라이브러리를 한 번만 불러, 함수마다 인자와 반환값의 형을 적어 둔다. 적지 않으면 ctypes가 64비트 주소를 자른다."""
    path = path_of_the_library()
    if not path.is_file():
        raise StandInMotorError(f"{path}이 없다. teleop_eval/motor_bus를 CMake로 먼저 빌드한다")
    library = ctypes.CDLL(str(path))
    bus = ctypes.c_void_p
    arguments_of_the_functions = {
        "stand_in_bus_open": (
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ),
        "stand_in_bus_show": (bus, ctypes.POINTER(StateInC), ctypes.c_size_t),
        "stand_in_bus_orders": (bus, ctypes.POINTER(OrderInC), ctypes.c_size_t),
        "stand_in_bus_silence": (bus, ctypes.c_uint8),
        "stand_in_bus_let_it_answer_again": (bus, ctypes.c_uint8),
        "stand_in_bus_spoil_one_answer_in": (bus, ctypes.c_uint32),
        "stand_in_bus_unplug": (bus,),
        "stand_in_bus_plug_in": (bus,),
    }
    for name, arguments in arguments_of_the_functions.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = ctypes.c_int
    library.stand_in_bus_close.argtypes = (bus,)
    library.stand_in_bus_close.restype = None
    library.stand_in_bus_last_failure.argtypes = ()
    library.stand_in_bus_last_failure.restype = ctypes.c_char_p
    return library
