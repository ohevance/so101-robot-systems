"""메모리를 함께 보기만 하고 지키지 않으면 장면이 깨지는지 본다. 읽는 쪽 둘을 같은 카메라에 나란히 붙인다.

  보호 없이  장면 한 장 크기의 공유 메모리 하나를 쓴다. 카메라는 새 장면으로 덮고, 읽는 쪽은 아무 때나 읽는다.
  빌려서     링(picture_ring)을 쓴다. 읽는 쪽이 빌린 슬롯은 카메라가 건드리지 않는다.

카메라는 시뮬레이션의 장면을 1초에 30장씩 두 곳에 쓴다. 읽는 쪽은 추론처럼 장면 하나를 100ms 동안 위에서 아래로 본다.
줄마다 맨 앞 화소에 장면의 번호를 적어 두어, 본 줄이 몇 번째 장면의 것인지 안다. 한 장에 번호가 둘 이상이면 찢어진
것이다.

실행: MUJOCO_GL=egl PYTHONPATH=reinforcement_learning python teleop_eval/read_pictures_with_and_without_borrowing.py
          --folder <결과 폴더>
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy
from numpy.typing import NDArray
from pictures_of_the_swinging_arm import NUMBER_OF_COLORS, PICTURES_PER_SECOND, pictures_of_the_swinging_arm
from shared_pictures import NO_PICTURE_YET, OutcomeOfWaiting, PictureReader, PictureWriter, RingPlan, ShapeOfAPicture

SHAPE = ShapeOfAPicture(height=480, width=640, bytes_per_pixel=NUMBER_OF_COLORS)
# 팔이 한 번 오가는 데 48장이 든다. 그만큼만 그려 되풀이한다.
PICTURES_OF_A_SWING = 48
PICTURES_TO_WRITE = 300
SECONDS_TO_LOOK_AT_A_PICTURE = 0.1
STRIPS_OF_A_PICTURE = 24
LONGEST_WAIT_S = 5.0
TIME_BETWEEN_LOOKS_S = 0.001
WITHOUT_PROTECTION = "without_protection"
BORROWING = "borrowing"
NUMBER_THAT_ENDS_THE_READING = 0
VALUES_OF_A_BYTE = 256


@dataclass(frozen=True)
class PicturesSeen:
    """읽는 쪽이 본 장면들과, 줄마다 그 줄이 몇 번째 장면의 것인지."""

    pictures: NDArray[numpy.uint8]
    numbers_of_the_rows: NDArray[numpy.int64]


def write_the_number(number: int, picture: NDArray[numpy.uint8]) -> None:
    """줄마다 맨 앞 화소의 세 색에 장면의 번호를 적는다(작은 자리부터)."""
    for color in range(NUMBER_OF_COLORS):
        picture[:, 0, color] = number // VALUES_OF_A_BYTE**color % VALUES_OF_A_BYTE


def numbers_written_in(picture: NDArray[numpy.uint8]) -> NDArray[numpy.int64]:
    weights = numpy.array([VALUES_OF_A_BYTE**color for color in range(NUMBER_OF_COLORS)], dtype=numpy.int64)
    return picture[:, 0].astype(numpy.int64) @ weights


def look_from_top_to_bottom(picture: NDArray[numpy.uint8]) -> NDArray[numpy.uint8]:
    """장면을 띠로 나눠 위에서부터 차례로 본다. 보는 동안 원래의 메모리가 바뀌면 바뀐 것을 보게 된다."""
    seen = numpy.empty_like(picture)
    for rows in numpy.array_split(numpy.arange(len(picture)), STRIPS_OF_A_PICTURE):
        seen[rows] = picture[rows]
        time.sleep(SECONDS_TO_LOOK_AT_A_PICTURE / STRIPS_OF_A_PICTURE)
    return seen


@contextmanager
def picture_in_the_plain_memory(name: str) -> Iterator[NDArray[numpy.uint8]]:
    """보호가 없는 공유 메모리를 장면 한 장으로 본다."""
    memory = SharedMemory(name=name)
    picture = numpy.ndarray((SHAPE.height, SHAPE.width, SHAPE.bytes_per_pixel), dtype=numpy.uint8, buffer=memory.buf)
    try:
        yield picture
    finally:
        del picture
        memory.close()


def read_without_protection(name: str, is_ready: multiprocessing.Event, file: Path) -> None:
    seen = []
    last_number = 0
    with picture_in_the_plain_memory(name) as picture:
        is_ready.set()
        while True:
            number = int(numbers_written_in(picture[:1])[0])
            if number == NUMBER_THAT_ENDS_THE_READING and last_number > 0:
                break
            if number == last_number:
                time.sleep(TIME_BETWEEN_LOOKS_S)
                continue
            seen.append(look_from_top_to_bottom(picture))
            last_number = number
    save_what_was_seen(seen, file)


def read_by_borrowing(name: str, is_ready: multiprocessing.Event, file: Path) -> None:
    seen = []
    last_sequence = NO_PICTURE_YET
    reader = PictureReader(name)
    is_ready.set()
    while reader.wait_for_a_picture_after(last_sequence, LONGEST_WAIT_S) == OutcomeOfWaiting.NEW_PICTURE:
        with reader.borrowed_newest_after(last_sequence) as picture:
            if picture is not None:
                seen.append(look_from_top_to_bottom(picture.pixels))
                last_sequence = picture.sequence
    save_what_was_seen(seen, file)


def save_what_was_seen(seen: list[NDArray[numpy.uint8]], file: Path) -> None:
    numbers = [numbers_written_in(picture) for picture in seen]
    numpy.savez_compressed(file, pictures=numpy.stack(seen), numbers_of_the_rows=numpy.stack(numbers))


def pictures_seen_in(file: Path) -> PicturesSeen:
    with numpy.load(file) as arrays:
        return PicturesSeen(arrays["pictures"], arrays["numbers_of_the_rows"])


def play_the_camera(pictures: NDArray[numpy.uint8], plain_memory: SharedMemory, writer: PictureWriter) -> None:
    """같은 장면을 같은 때에 두 곳에 쓴다."""
    plain_picture = numpy.ndarray(pictures[0].shape, dtype=numpy.uint8, buffer=plain_memory.buf)
    start = time.monotonic()
    for number in range(1, PICTURES_TO_WRITE + 1):
        picture = pictures[number % len(pictures)].copy()
        write_the_number(number, picture)
        time.sleep(max(0.0, start + number / PICTURES_PER_SECOND - time.monotonic()))
        plain_picture[:] = picture
        slot = writer.take_a_slot()
        if slot is not None:
            slot[:] = picture
            writer.publish(time.monotonic_ns())
    time.sleep(SECONDS_TO_LOOK_AT_A_PICTURE * 2)
    write_the_number(NUMBER_THAT_ENDS_THE_READING, plain_picture)


def look_with_both_readers(pictures: NDArray[numpy.uint8], folder: Path) -> dict[str, PicturesSeen]:
    context = multiprocessing.get_context("spawn")
    name = f"pictures_with_and_without_borrowing_{os.getpid()}"
    files = {WITHOUT_PROTECTION: folder / "without_protection.npz", BORROWING: folder / "borrowing.npz"}
    plain_memory = SharedMemory(name=f"{name}_plain", create=True, size=pictures[0].nbytes)
    writer = PictureWriter(RingPlan(f"/{name}", SHAPE, largest_number_of_readers=1, number_of_slots=3))
    processes = []
    readers = (
        (read_without_protection, plain_memory.name, WITHOUT_PROTECTION),
        (read_by_borrowing, f"/{name}", BORROWING),
    )
    for read, name_of_the_memory, way in readers:
        is_ready = context.Event()
        process = context.Process(target=read, args=(name_of_the_memory, is_ready, files[way]))
        process.start()
        is_ready.wait()
        processes.append(process)
    play_the_camera(pictures, plain_memory, writer)
    del writer
    for process in processes:
        process.join()
    plain_memory.close()
    plain_memory.unlink()
    return {way: pictures_seen_in(file) for way, file in files.items()}


def write_the_table(seen: dict[str, PicturesSeen], file: Path) -> None:
    with file.open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["way", "picture", "number_at_the_top", "number_at_the_bottom", "different_numbers"])
        for way, pictures in seen.items():
            for index, numbers in enumerate(pictures.numbers_of_the_rows, start=1):
                writer.writerow([way, index, numbers[0], numbers[-1], len(numpy.unique(numbers))])


def number_of_torn_pictures(seen: PicturesSeen) -> int:
    count = 0
    for numbers in seen.numbers_of_the_rows:
        if len(numpy.unique(numbers)) > 1:
            count += 1
    return count


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="보호 없이 읽기와 빌려 읽기를 나란히 돌린다.")
    parser.add_argument("--folder", type=Path, required=True, help="본 장면과 표를 남길 폴더. 없으면 만든다")
    return parser.parse_args()


def main() -> None:
    folder = parsed_arguments().folder
    folder.mkdir(parents=True, exist_ok=True)
    print(f"시뮬레이션의 카메라로 장면 {PICTURES_OF_A_SWING}장을 그립니다.")
    pictures = pictures_of_the_swinging_arm(PICTURES_OF_A_SWING, SHAPE.height, SHAPE.width)
    print(f"그 장면을 되풀이해 {PICTURES_TO_WRITE}장을 1초에 {PICTURES_PER_SECOND}장씩 두 곳에 씁니다.")
    seen = look_with_both_readers(pictures, folder)
    write_the_table(seen, folder / "pictures_seen.csv")
    for way, pictures_seen in seen.items():
        torn = number_of_torn_pictures(pictures_seen)
        print(f"  {way}: 본 장면 {len(pictures_seen.pictures)}장 가운데 찢어진 것 {torn}장")


if __name__ == "__main__":
    main()
