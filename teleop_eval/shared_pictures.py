"""공유 메모리의 링으로 카메라 장면을 주고받는다. C++ 라이브러리(teleop_eval/picture_ring)를 Python에서 부른다.

장면은 numpy 배열로 보이지만 복사한 것이 아니다. 쓰는 쪽이 받은 배열은 공유 메모리의 슬롯 그 자체라, 렌더러가 그 자리에
바로 그리게 할 수 있다(renderer.render(out=pixels)). 읽는 쪽이 받은 배열도 같은 메모리이고 읽기만 된다.

    writer = PictureWriter(plan)
    pixels = writer.take_a_slot()
    renderer.render(out=pixels)
    writer.publish(time.monotonic_ns())

    reader = PictureReader("/camera_top")
    with reader.borrowed_newest_after(last_sequence) as picture:
        if picture is not None:
            action = policy(picture.pixels)

라이브러리는 CMake로 먼저 빌드한다(cmake --preset release). 다른 폴더에 빌드했으면 환경 변수 PICTURE_RING_BUILD에
그 폴더를 적는다.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import cache
from pathlib import Path

import numpy
from numpy.typing import NDArray

NAME_OF_THE_LIBRARY = "libpicture_ring_c.so"
USUAL_FOLDER_OF_THE_BUILD = Path(__file__).resolve().parent / "picture_ring" / "build" / "release"
VARIABLE_WITH_THE_FOLDER = "PICTURE_RING_BUILD"
NO_PICTURE_YET = 0
NANOSECONDS_IN_A_SECOND = 1_000_000_000


class SharedPictureError(RuntimeError):
    """링을 만들거나 열거나 쓰지 못했다. 까닭은 C++ 쪽이 적은 글이다."""


@dataclass(frozen=True)
class ShapeOfAPicture:
    height: int
    width: int
    bytes_per_pixel: int


@dataclass(frozen=True)
class RingPlan:
    """만들 링. 이름은 '/'로 시작한다. 슬롯은 읽는 쪽의 자리보다 2 이상 많아야 한다."""

    name: str
    shape: ShapeOfAPicture
    largest_number_of_readers: int
    number_of_slots: int


@dataclass(frozen=True)
class BorrowedPicture:
    """빌린 장면 한 장. pixels는 공유 메모리 그대로이고 읽기만 된다. 돌려준 뒤에는 쓰지 않는다."""

    pixels: NDArray[numpy.uint8]
    sequence: int
    time_of_the_capture_ns: int


class OutcomeOfWaiting(Enum):
    NEW_PICTURE = "새 장면이 나왔다"
    TIME_IS_UP = "시간이 다 됐다"
    WRITER_HAS_CLOSED = "쓰는 쪽이 닫았다"


class PictureWriter:
    """링을 만들고 장면을 쓰는 쪽. 링 하나에 하나만 있다."""

    def __init__(self, plan: RingPlan) -> None:
        self._library = library_of_the_ring()
        self._shape = plan.shape
        plan_in_c = PlanInC(
            name=plan.name.encode(),
            shape=ShapeInC(plan.shape.height, plan.shape.width, plan.shape.bytes_per_pixel),
            largest_number_of_readers=plan.largest_number_of_readers,
            number_of_slots=plan.number_of_slots,
        )
        self._writer = ctypes.c_void_p()
        outcome = self._library.picture_ring_open_a_writer(ctypes.byref(plan_in_c), ctypes.byref(self._writer))
        refuse_a_failure(outcome, self._library)

    def take_a_slot(self) -> NDArray[numpy.uint8] | None:
        """다음 장면을 쓸 배열. 읽는 쪽들과 계속 겹쳐 슬롯을 얻지 못하면 None이고, 그때는 이번 장면을 버린다."""
        pixels = ctypes.c_void_p()
        outcome = self._library.picture_ring_take_a_slot(self._writer, ctypes.byref(pixels))
        refuse_a_failure(outcome, self._library)
        if outcome == OutcomeInC.NOTHING:
            return None
        return array_over_the_memory(pixels.value, self._shape, self)

    def publish(self, time_of_the_capture_ns: int) -> int:
        """다 쓴 장면을 읽는 쪽에 보이고 그 순번을 돌려준다. 이 뒤로는 받은 배열에 쓰지 않는다."""
        sequence = ctypes.c_uint64()
        outcome = self._library.picture_ring_publish(self._writer, time_of_the_capture_ns, ctypes.byref(sequence))
        refuse_a_failure(outcome, self._library)
        if outcome == OutcomeInC.NOTHING:
            raise SharedPictureError("쓸 슬롯을 받지 않고 공개하려 했다")
        return sequence.value

    def __del__(self) -> None:
        # 배열이 이 객체를 붙들고 있으므로(array_over_the_memory), 쓰던 배열이 모두 없어진 뒤에야 닫힌다.
        writer = getattr(self, "_writer", None)
        if writer is not None and writer.value is not None:
            self._library.picture_ring_close_the_writer(writer)


class PictureReader:
    """링을 열어 장면을 읽는 쪽. 한 번에 한 장만 빌린다."""

    def __init__(self, name_of_the_ring: str) -> None:
        self._library = library_of_the_ring()
        self._reader = ctypes.c_void_p()
        outcome = self._library.picture_ring_open_a_reader(name_of_the_ring.encode(), ctypes.byref(self._reader))
        refuse_a_failure(outcome, self._library)
        shape = self._library.picture_ring_shape_of(self._reader)
        self.shape = ShapeOfAPicture(shape.height_in_pixels, shape.width_in_pixels, shape.bytes_per_pixel)

    @contextmanager
    def borrowed_newest_after(self, last_sequence: int) -> Iterator[BorrowedPicture | None]:
        """가장 새 장면을 with 블록 동안 빌린다. last_sequence보다 새것이 없으면 None이다."""
        with self._borrowed_by(self._library.picture_ring_borrow_the_newest_after, last_sequence) as picture:
            yield picture

    @contextmanager
    def borrowed_next_after(self, last_sequence: int) -> Iterator[BorrowedPicture | None]:
        """바로 다음 장면을 with 블록 동안 빌린다. 이미 덮였으면 남은 것 가운데 가장 오래된 것이다."""
        with self._borrowed_by(self._library.picture_ring_borrow_the_next_after, last_sequence) as picture:
            yield picture

    def wait_for_a_picture_after(self, last_sequence: int, longest_wait_s: float) -> OutcomeOfWaiting:
        """새 장면이 나오거나, 쓰는 쪽이 닫거나, 시간이 다 될 때까지 잠든다. 그동안 다른 스레드는 돈다."""
        longest_wait_ns = int(longest_wait_s * NANOSECONDS_IN_A_SECOND)
        outcome = self._library.picture_ring_wait_for_a_picture_after(self._reader, last_sequence, longest_wait_ns)
        refuse_a_failure(outcome, self._library)
        if outcome == OutcomeInC.CLOSED:
            return OutcomeOfWaiting.WRITER_HAS_CLOSED
        if outcome == OutcomeInC.NOTHING:
            return OutcomeOfWaiting.TIME_IS_UP
        return OutcomeOfWaiting.NEW_PICTURE

    def has_a_living_writer(self) -> bool:
        outcome = self._library.picture_ring_look_for_a_living_writer(self._reader)
        refuse_a_failure(outcome, self._library)
        return outcome == OutcomeInC.DONE

    @contextmanager
    def _borrowed_by(self, borrow: ctypes._CFuncPtr, last_sequence: int) -> Iterator[BorrowedPicture | None]:
        picture = PictureInC()
        outcome = borrow(self._reader, last_sequence, ctypes.byref(picture))
        refuse_a_failure(outcome, self._library)
        if outcome == OutcomeInC.NOTHING:
            yield None
            return
        pixels = array_over_the_memory(picture.pixels, self.shape, self)
        pixels.flags.writeable = False
        try:
            yield BorrowedPicture(pixels, picture.sequence, picture.nanoseconds_of_the_capture)
        finally:
            self._library.picture_ring_give_back_the_picture(self._reader)

    def __del__(self) -> None:
        reader = getattr(self, "_reader", None)
        if reader is not None and reader.value is not None:
            self._library.picture_ring_close_the_reader(reader)


class OutcomeInC(IntEnum):
    """c_interface.h의 PictureRingOutcome."""

    FAILED = -1
    DONE = 0
    NOTHING = 1
    CLOSED = 2


class ShapeInC(ctypes.Structure):
    _fields_ = (
        ("height_in_pixels", ctypes.c_uint32),
        ("width_in_pixels", ctypes.c_uint32),
        ("bytes_per_pixel", ctypes.c_uint32),
    )


class PlanInC(ctypes.Structure):
    _fields_ = (
        ("name", ctypes.c_char_p),
        ("shape", ShapeInC),
        ("largest_number_of_readers", ctypes.c_uint32),
        ("number_of_slots", ctypes.c_uint32),
    )


class PictureInC(ctypes.Structure):
    _fields_ = (
        ("pixels", ctypes.c_void_p),
        ("sequence", ctypes.c_uint64),
        ("nanoseconds_of_the_capture", ctypes.c_int64),
    )


def folder_of_the_build() -> Path:
    folder_given = os.environ.get(VARIABLE_WITH_THE_FOLDER)
    if folder_given is not None:
        return Path(folder_given)
    return USUAL_FOLDER_OF_THE_BUILD


@cache
def library_of_the_ring() -> ctypes.CDLL:
    """라이브러리를 한 번만 불러, 함수마다 인자와 반환값의 형을 적어 둔다. 적지 않으면 ctypes가 64비트 주소를 자른다."""
    path = folder_of_the_build() / NAME_OF_THE_LIBRARY
    if not path.is_file():
        raise SharedPictureError(f"{path}이 없다. teleop_eval/picture_ring을 CMake로 먼저 빌드한다")
    library = ctypes.CDLL(str(path))
    handle = ctypes.c_void_p
    picture = ctypes.POINTER(PictureInC)
    arguments_of_the_functions = {
        "picture_ring_open_a_writer": (ctypes.POINTER(PlanInC), ctypes.POINTER(handle)),
        "picture_ring_take_a_slot": (handle, ctypes.POINTER(ctypes.c_void_p)),
        "picture_ring_publish": (handle, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64)),
        "picture_ring_open_a_reader": (ctypes.c_char_p, ctypes.POINTER(handle)),
        "picture_ring_borrow_the_newest_after": (handle, ctypes.c_uint64, picture),
        "picture_ring_borrow_the_next_after": (handle, ctypes.c_uint64, picture),
        "picture_ring_wait_for_a_picture_after": (handle, ctypes.c_uint64, ctypes.c_int64),
        "picture_ring_look_for_a_living_writer": (handle,),
    }
    for name, arguments in arguments_of_the_functions.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = ctypes.c_int
    for name in (
        "picture_ring_close_the_writer",
        "picture_ring_put_down_the_slot",
        "picture_ring_close_the_reader",
        "picture_ring_give_back_the_picture",
    ):
        function = getattr(library, name)
        function.argtypes = (handle,)
        function.restype = None
    library.picture_ring_shape_of.argtypes = (handle,)
    library.picture_ring_shape_of.restype = ShapeInC
    library.picture_ring_last_failure.argtypes = ()
    library.picture_ring_last_failure.restype = ctypes.c_char_p
    return library


def refuse_a_failure(outcome: int, library: ctypes.CDLL) -> None:
    if outcome == OutcomeInC.FAILED:
        raise SharedPictureError(library.picture_ring_last_failure().decode())


def array_over_the_memory(address: int, shape: ShapeOfAPicture, owner: object) -> NDArray[numpy.uint8]:
    """그 주소의 화소를 복사하지 않고 보는 배열. 배열이 있는 동안 owner도 살아 있어 메모리가 떼어지지 않는다."""
    number_of_bytes = shape.height * shape.width * shape.bytes_per_pixel
    memory = (ctypes.c_uint8 * number_of_bytes).from_address(address)
    memory.owner = owner
    return numpy.frombuffer(memory, dtype=numpy.uint8).reshape(shape.height, shape.width, shape.bytes_per_pixel)
