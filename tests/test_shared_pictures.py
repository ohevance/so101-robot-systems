"""공유 메모리의 링을 Python에서 쓰는 부분의 테스트.

C++ 라이브러리를 빌드하지 않았으면 건너뛴다. CI에서는 cpp 작업이 빌드해서 돌린다.
"""

from __future__ import annotations

import gc
import multiprocessing
import os
from itertools import count

import numpy
import pytest
from shared_pictures import (
    NO_PICTURE_YET,
    OutcomeOfWaiting,
    PictureReader,
    PictureWriter,
    RingPlan,
    ShapeOfAPicture,
    SharedPictureError,
)
from the_ring_was_built import REASON_TO_SKIP, may_skip_the_ring

pytestmark = pytest.mark.skipif(may_skip_the_ring(), reason=REASON_TO_SKIP)

SHAPE = ShapeOfAPicture(height=4, width=6, bytes_per_pixel=3)
numbers_for_names = count()


def plan_for_a_test() -> RingPlan:
    name = f"/shared_pictures_test_{os.getpid()}_{next(numbers_for_names)}"
    return RingPlan(name=name, shape=SHAPE, largest_number_of_readers=1, number_of_slots=3)


def write_a_picture_of(value: int, writer: PictureWriter) -> int:
    pixels = writer.take_a_slot()
    pixels[:] = value
    return writer.publish(time_of_the_capture_ns=value * 1000)


def test_a_picture_arrives_with_its_number_and_time() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    assert write_a_picture_of(7, writer) == 1
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture:
        assert picture.sequence == 1
        assert picture.time_of_the_capture_ns == 7000
        assert picture.pixels.shape == (4, 6, 3)
        assert numpy.all(picture.pixels == 7)


def test_the_reader_opens_the_shape_the_writer_planned() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    assert PictureReader(plan.name).shape == SHAPE
    assert writer is not None


def test_the_pixels_are_not_a_copy() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    pixels_of_the_writer = writer.take_a_slot()
    pixels_of_the_writer[:] = 1
    writer.publish(0)
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture:
        # 공개한 뒤에 쓰는 것은 해서는 안 되는 일이다. 같은 메모리라는 것을 보이려고 한 번 한다.
        pixels_of_the_writer[0, 0, 0] = 200
        assert picture.pixels[0, 0, 0] == 200


def test_the_reader_cannot_write_into_the_pixels() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    write_a_picture_of(1, writer)
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture, pytest.raises(ValueError, match="read-only"):
        picture.pixels[0, 0, 0] = 2


def test_nothing_is_borrowed_when_nothing_is_new() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    write_a_picture_of(1, writer)
    with reader.borrowed_newest_after(1) as picture:
        assert picture is None
    write_a_picture_of(2, writer)
    with reader.borrowed_newest_after(1) as picture:
        assert picture.sequence == 2


def test_the_newest_skips_and_the_next_does_not() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    write_a_picture_of(1, writer)
    write_a_picture_of(2, writer)
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture:
        assert picture.sequence == 2
    with reader.borrowed_next_after(NO_PICTURE_YET) as picture:
        assert picture.sequence == 1


def test_the_picture_goes_back_even_when_the_block_fails() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    write_a_picture_of(1, writer)
    with pytest.raises(ZeroDivisionError), reader.borrowed_newest_after(NO_PICTURE_YET):
        raise ZeroDivisionError
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture:
        assert picture is not None


def test_waiting_tells_why_it_ended() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    assert reader.wait_for_a_picture_after(NO_PICTURE_YET, 0.0) == OutcomeOfWaiting.TIME_IS_UP
    write_a_picture_of(1, writer)
    assert reader.wait_for_a_picture_after(NO_PICTURE_YET, 0.0) == OutcomeOfWaiting.NEW_PICTURE
    assert reader.has_a_living_writer()
    del writer
    gc.collect()
    assert reader.wait_for_a_picture_after(1, 0.0) == OutcomeOfWaiting.WRITER_HAS_CLOSED
    assert not reader.has_a_living_writer()


def test_an_array_that_is_kept_does_not_lose_its_memory() -> None:
    plan = plan_for_a_test()
    writer = PictureWriter(plan)
    reader = PictureReader(plan.name)
    write_a_picture_of(5, writer)
    with reader.borrowed_newest_after(NO_PICTURE_YET) as picture:
        kept = picture.pixels
    del reader, picture
    gc.collect()
    # 읽는 쪽의 객체를 버려도, 배열이 남아 있는 동안 메모리는 붙어 있다. 떼어졌다면 여기서 프로세스가 죽는다.
    assert int(kept.sum()) == 5 * kept.size


def test_failures_come_with_the_reason() -> None:
    with pytest.raises(SharedPictureError, match="공유 메모리를 열지 못했다"):
        PictureReader("/no_such_ring_for_a_test")
    with pytest.raises(SharedPictureError, match="링의 크기가 틀렸다"):
        PictureWriter(RingPlan("/ring_with_too_few_slots", SHAPE, largest_number_of_readers=1, number_of_slots=2))


def test_publishing_without_a_slot_is_refused() -> None:
    writer = PictureWriter(plan_for_a_test())
    with pytest.raises(SharedPictureError, match="쓸 슬롯을 받지 않고"):
        writer.publish(0)


def write_three_pictures_and_close(plan: RingPlan, reader_is_open: multiprocessing.Event) -> None:
    writer = PictureWriter(plan)
    reader_is_open.wait()
    for value in (1, 2, 3):
        write_a_picture_of(value, writer)


def test_pictures_pass_between_two_processes() -> None:
    plan = plan_for_a_test()
    context = multiprocessing.get_context("spawn")
    reader_is_open = context.Event()
    process = context.Process(target=write_three_pictures_and_close, args=(plan, reader_is_open))
    process.start()
    reader = reader_when_the_ring_is_there(plan.name)
    reader_is_open.set()
    last_sequence = NO_PICTURE_YET
    values = []
    while reader.wait_for_a_picture_after(last_sequence, 20.0) == OutcomeOfWaiting.NEW_PICTURE:
        with reader.borrowed_next_after(last_sequence) as picture:
            last_sequence = picture.sequence
            values.append(int(picture.pixels[0, 0, 0]))
    process.join()
    assert values == [1, 2, 3]


def reader_when_the_ring_is_there(name: str) -> PictureReader:
    """다른 프로세스가 링을 만들 때까지 되풀이해 연다."""
    waiting = multiprocessing.get_context("spawn").Event()
    for _ in range(2000):
        try:
            return PictureReader(name)
        except SharedPictureError:
            waiting.wait(0.01)
    raise AssertionError("다른 프로세스가 링을 만들지 않았다")
