#!/usr/bin/env python3
"""카메라 두 대의 시각이 팔의 시각보다 얼마나 늦은지를 기록(MCAP)에서 찾아, 추론 노드가 읽을 파일로 쓴다.

실행: ros2 run so101_nodes find_the_delays_of_the_cameras.py --recording <기록의 폴더> [--settings <쓸 파일.yaml>]

팔이 움직이는 동안의 기록이면 된다. 정책이 블록을 집는 기록 10초면 충분하다. 쓴 파일은 launch의
delays_of_the_cameras로 준다.
"""

import argparse
import sys
from pathlib import Path

import numpy
from decisions_of_a_recording import REPORTS, TOP_PICTURES, WRIST_PICTURES
from delay_of_a_camera import DelayOfACamera, PicturesThatChange, delay_between
from messages_of_a_recording import messages_in
from what_the_messages_say import nanoseconds_of, picture_from

NAMES = {TOP_PICTURES: "위쪽 카메라", WRIST_PICTURES: "손목 카메라"}
# 이보다 적게 설명되면 팔이 거의 움직이지 않았거나 카메라가 팔을 보지 못한 것이다.
LEAST_SHARE_EXPLAINED = 0.2


def delays_in(recording: Path) -> dict[str, DelayOfACamera]:
    pictures = {TOP_PICTURES: PicturesThatChange(), WRIST_PICTURES: PicturesThatChange()}
    times_of_the_joints_ns = []
    angles = []
    for topic, message in messages_in(recording, (*pictures, REPORTS)):
        if topic == REPORTS:
            times_of_the_joints_ns.append(nanoseconds_of(message.header.stamp))
            angles.append(message.positions.copy())
        else:
            pictures[topic].add(nanoseconds_of(message.header.stamp), picture_from(message))
    delays = {}
    for topic, changes in pictures.items():
        delays[topic] = delay_between(changes, times_of_the_joints_ns, numpy.array(angles))
    return delays


def text_of_the_settings(delays: dict[str, DelayOfACamera], recording: Path) -> str:
    return (
        f"# {recording.name} 기록에서 찾은 카메라의 지연: 찍힌 때부터 드라이버가 시각을 적은 때까지.\n"
        "inference_of_the_policy:\n"
        "  ros__parameters:\n"
        f"    delay_of_the_top_camera_ms: {delays[TOP_PICTURES].delay_ms:.1f}\n"
        f"    delay_of_the_wrist_camera_ms: {delays[WRIST_PICTURES].delay_ms:.1f}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="카메라의 지연을 기록에서 찾는다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    arguments = parser.parse_args()
    delays = delays_in(arguments.recording)
    is_certain = True
    for topic, delay in delays.items():
        print(
            f"{NAMES[topic]}: 지연 {delay.delay_ms:.1f}ms"
            f" (그림의 변화 가운데 {delay.share_explained:.2f}이 팔의 움직임으로 설명됨, 간격 {delay.intervals}개)"
        )
        is_certain = is_certain and delay.share_explained >= LEAST_SHARE_EXPLAINED
    if not is_certain:
        print(f"설명되는 몫이 {LEAST_SHARE_EXPLAINED}보다 작은 것이 있어 쓰지 않습니다. 팔이 더 움직인 기록을 주십시오")
        return 1
    if arguments.settings is not None:
        arguments.settings.write_text(text_of_the_settings(delays, arguments.recording), encoding="utf-8")
        print(f"썼습니다: {arguments.settings}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
