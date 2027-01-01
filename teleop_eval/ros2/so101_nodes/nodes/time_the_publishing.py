#!/usr/bin/env python3
"""노드들이 갑자기 죽고 새로 켜지기를 되풀이하는 동안, 그림을 내는 쪽의 publish()가 얼마나 걸리는지 잰다.

publish()는 보내기만 하고 바로 돌아와야 한다. 돌아오지 않는 동안 카메라의 노드는 다음 그림을 찍지 못한다.
미들웨어(메시지를 실제로 나르는 부분)를 바꿔 가며 견준다.

도는 팔과 비슷하게 노드들을 켠다. 모두 따로따로의 프로세스다.
  재는 노드 하나    그림 셋을 1초에 30번 내고 걸린 시간을 잰다
  곁의 노드 다섯    그림을 듣고, 저마다 짧은 글을 1초에 30번 낸다. 끝까지 돈다
  죽는 노드 하나    모든 토픽을 듣다가 1초 만에 갑자기 죽는다. 1초 뒤에 새로 켠다

publish()가 영영 돌아오지 않는 일도 있다. 그래서 이 프로그램은 노드들을 켜기만 하고 밖에서 지켜본다. 표에 새 줄이
30초(seconds_to_wait) 동안 없으면 노드를 끄고, 기다린 시간을 표의 마지막 줄에 적는다.

실행: ros2 run so101_nodes time_the_publishing.py --ros-args -p seconds:=120 -p table:=<새 표.csv>
      앞에 RMW_IMPLEMENTATION=rmw_fastrtps_cpp를 붙이면 Fast DDS로 잰다.
"""

import array
import csv
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

PICTURES_PER_SECOND = 30
# 위쪽 카메라의 그림과 같은 크기.
HEIGHT_OF_THE_PICTURE = 96
WIDTH_OF_THE_PICTURE = 96
BYTES_OF_A_PIXEL = 3
TOPICS_OF_THE_PICTURES = ("first", "second", "third")
BYSTANDERS = 5
MESSAGES_KEPT = 10
SECONDS_A_LISTENER_LIVES = 1.0
SECONDS_BEFORE_THE_NEXT_ONE = 1.0
SECONDS_BETWEEN_TWO_LOOKS = 0.05
MILLISECONDS_IN_A_SECOND = 1000.0
# 한 장면의 시간보다 길면 그림 한 장이 늦는다.
LONGEST_TIME_TO_PUBLISH_MS = MILLISECONDS_IN_A_SECOND / PICTURES_PER_SECOND
PART_OF_THE_CAMERA = "publish_pictures"
PART_OF_A_BYSTANDER = "stand_by"
PART_OF_A_LISTENER = "listen_and_die"


@dataclass(frozen=True)
class WhatToTime:
    seconds: float
    table: Path
    seconds_to_wait: float


class NodeThatListens(Node):
    """그림들을 모두 듣고, 이름을 적은 토픽들의 글도 듣는다. 들은 것으로 하는 일은 없다."""

    def __init__(self, name: str, topics_of_the_words: list[str]) -> None:
        super().__init__(name, namespace="time_the_publishing")
        for topic in TOPICS_OF_THE_PICTURES:
            self.create_subscription(Image, topic, do_nothing_with, MESSAGES_KEPT)
        for topic in topics_of_the_words:
            self.create_subscription(String, topic, do_nothing_with, MESSAGES_KEPT)


class CameraThatIsTimed(Node):
    def __init__(self) -> None:
        super().__init__("camera", namespace="time_the_publishing")
        self._pictures = [self.create_publisher(Image, topic, MESSAGES_KEPT) for topic in TOPICS_OF_THE_PICTURES]
        self._picture = Image(height=HEIGHT_OF_THE_PICTURE, width=WIDTH_OF_THE_PICTURE, encoding="rgb8")
        self._picture.step = WIDTH_OF_THE_PICTURE * BYTES_OF_A_PIXEL
        self._picture.data = array.array("B", bytes(self._picture.step * HEIGHT_OF_THE_PICTURE))

    def publish_and_time(self) -> Iterator[float]:
        """그림 하나를 낼 때마다 걸린 시간(ms)."""
        for publisher in self._pictures:
            started_at = time.monotonic()
            publisher.publish(self._picture)
            yield (time.monotonic() - started_at) * MILLISECONDS_IN_A_SECOND


def do_nothing_with(_message: Image | String) -> None:
    return


def topic_of_a_bystander(number: int) -> str:
    return f"words_{number}"


def stand_by(number: int) -> None:
    rclpy.init()
    node = NodeThatListens(f"bystander_{number}", topics_of_the_words=[])
    words = node.create_publisher(String, topic_of_a_bystander(number), MESSAGES_KEPT)

    def say_something() -> None:
        words.publish(String(data=node.get_name()))

    node.create_timer(1.0 / PICTURES_PER_SECOND, say_something)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        # 재는 노드가 끝낼 때다.
        return


def listen_and_die() -> None:
    """노드가 고장으로 죽은 것과 같다. 떠난다는 말을 남기지 않는다."""
    time.sleep(SECONDS_BEFORE_THE_NEXT_ONE)
    rclpy.init()
    node = NodeThatListens(f"listener_{os.getpid()}", [topic_of_a_bystander(number) for number in range(BYSTANDERS)])
    end = time.monotonic() + SECONDS_A_LISTENER_LIVES
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    os.kill(os.getpid(), signal.SIGKILL)


def start_a_node(*words: str) -> "subprocess.Popen[bytes]":
    return subprocess.Popen([sys.executable, __file__, *words])


def publish_pictures(seconds: float, table: Path) -> None:
    """낼 때마다 표에 한 줄씩 적는다. 도중에 멈춰도 그때까지 잰 것은 남는다."""
    rclpy.init()
    camera = CameraThatIsTimed()
    number = 0
    end = time.monotonic() + seconds
    time_of_the_next_picture = time.monotonic()
    with table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["number", "publish_ms"])
        while time.monotonic() < end:
            for milliseconds in camera.publish_and_time():
                number += 1
                writer.writerow([number, round(milliseconds, 3)])
            file.flush()
            time_of_the_next_picture = max(time_of_the_next_picture + 1.0 / PICTURES_PER_SECOND, time.monotonic())
            time.sleep(max(0.0, time_of_the_next_picture - time.monotonic()))


def time_the_publishing(plan: WhatToTime) -> None:
    plan.table.unlink(missing_ok=True)
    camera = start_a_node(PART_OF_THE_CAMERA, str(plan.seconds), str(plan.table))
    bystanders = [start_a_node(PART_OF_A_BYSTANDER, str(number)) for number in range(BYSTANDERS)]
    try:
        seconds_without_a_row, listeners = watch_while_listeners_die(camera, plan)
    finally:
        for node in [camera, *bystanders]:
            node.kill()
            node.wait()
    if not plan.table.exists():
        raise SystemExit("그림을 내는 노드가 켜지지 않았다")
    milliseconds = milliseconds_in(plan.table)
    never_came_back = seconds_without_a_row >= plan.seconds_to_wait
    if never_came_back:
        milliseconds.append(seconds_without_a_row * MILLISECONDS_IN_A_SECOND)
        with plan.table.open("a", encoding="utf-8") as file:
            file.write(f"{len(milliseconds)},{milliseconds[-1]:.3f}\n")
    print(text_about(milliseconds, listeners))
    if never_came_back:
        print(f"  마지막 것은 {seconds_without_a_row:.0f}초를 기다려도 돌아오지 않아 노드를 껐다")


def watch_while_listeners_die(camera: "subprocess.Popen[bytes]", plan: WhatToTime) -> tuple[float, int]:
    """듣다가 죽는 노드를 되풀이해 켜며, 재는 노드가 끝나거나 표에 새 줄이 없을 때까지 본다.
    (새 줄이 없던 시간, 켠 노드의 수)."""
    listener = start_a_node(PART_OF_A_LISTENER)
    listeners = 1
    size, time_of_the_last_row = 0, time.monotonic()
    try:
        while camera.poll() is None and time.monotonic() - time_of_the_last_row < plan.seconds_to_wait:
            if listener.poll() is not None:
                listener = start_a_node(PART_OF_A_LISTENER)
                listeners += 1
            if plan.table.exists() and plan.table.stat().st_size != size:
                size, time_of_the_last_row = plan.table.stat().st_size, time.monotonic()
            time.sleep(SECONDS_BETWEEN_TWO_LOOKS)
        return time.monotonic() - time_of_the_last_row, listeners
    finally:
        listener.kill()
        listener.wait()


def milliseconds_in(table: Path) -> list[float]:
    with table.open(encoding="utf-8", newline="") as file:
        return [float(row["publish_ms"]) for row in csv.DictReader(file)]


def text_about(milliseconds: list[float], listeners: int) -> str:
    stalls = [duration for duration in milliseconds if duration > LONGEST_TIME_TO_PUBLISH_MS]
    middleware = rclpy.get_rmw_implementation_identifier()
    return "\n".join(
        [
            f"{middleware}: 노드가 {listeners}번 켜졌다 죽는 동안 그림을 {len(milliseconds)}번 냄",
            f"  한 번 내는 데: 가운데 {numpy.median(milliseconds):.3f}ms, 가장 긴 것 {max(milliseconds):.0f}ms",
            f"  한 장면의 시간({LONGEST_TIME_TO_PUBLISH_MS:.0f}ms)보다 오래 선 것: {len(stalls)}번",
        ]
    )


def plan_given() -> WhatToTime:
    rclpy.init()
    node = Node("time_the_publishing")
    plan = WhatToTime(
        seconds=float(node.declare_parameter("seconds", 120.0).value),
        table=Path(node.declare_parameter("table", "/tmp/so101_publishing.csv").value),
        seconds_to_wait=float(node.declare_parameter("seconds_to_wait", 30.0).value),
    )
    node.destroy_node()
    rclpy.shutdown()
    return plan


def main() -> None:
    part = sys.argv[1:]
    if part[:1] == [PART_OF_THE_CAMERA]:
        publish_pictures(float(part[1]), Path(part[2]))
    elif part[:1] == [PART_OF_A_BYSTANDER]:
        stand_by(int(part[1]))
    elif part == [PART_OF_A_LISTENER]:
        listen_and_die()
    else:
        time_the_publishing(plan_given())


if __name__ == "__main__":
    main()
