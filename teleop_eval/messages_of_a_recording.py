"""기록(rosbag2의 MCAP)을 열어 메시지를 하나씩 꺼낸다. ROS 2가 있어야 한다. 도구들이 부르는 모듈이다."""

from collections.abc import Collection, Iterator
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def messages_in(recording: Path, topics: Collection[str]) -> Iterator[tuple[str, object]]:
    """그 토픽들의 메시지를 기록에 남은 차례로. 기록에 없는 토픽은 지나친다."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(recording), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    kinds = {}
    for topic in reader.get_all_topics_and_types():
        if topic.name in topics:
            kinds[topic.name] = get_message(topic.type)
    # 읽지 않을 토픽은 풀지도 않는다. 장면이 든 기록에서 팔의 보고만 읽을 때 빨라진다.
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(kinds)))
    while reader.has_next():
        name, contents, _ = reader.read_next()
        yield name, deserialize_message(contents, kinds[name])
