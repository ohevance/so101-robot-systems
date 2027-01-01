#!/usr/bin/env python3
"""기록(MCAP)이 온전한지, 팔이 도는 동안 제어기가 제 규칙을 지켰는지 본다. 어긋난 것이 있으면 종료 코드 1로 끝난다.

실행: ros2 run so101_nodes check_the_recording.py --recording <기록의 폴더>
"""

import argparse
import sys
from pathlib import Path

import numpy
import yaml
from ament_index_python.packages import get_package_share_directory
from check_of_a_recording import LimitsOfTheControl, RulesTheControlKept, WholenessOfARecording, text_of
from decisions_of_a_recording import REPORTS, TARGETS, TOP_PICTURES, WRIST_PICTURES
from messages_of_a_recording import messages_in
from what_the_messages_say import NANOSECONDS_IN_A_SECOND


def limits_in(settings_of_the_controllers: Path) -> LimitsOfTheControl:
    settings = yaml.safe_load(settings_of_the_controllers.read_text(encoding="utf-8"))
    cycles_per_second = settings["controller_manager"]["ros__parameters"]["update_rate"]
    speeds = settings["/**"]["ros__parameters"]["largest_speeds_rad_per_s"]
    gate = settings["arm_controller"]["ros__parameters"]
    return LimitsOfTheControl(
        largest_steps_of_a_cycle=numpy.asarray(speeds) / cycles_per_second,
        longest_age_of_the_observation_ns=round(gate["longest_age_of_the_observation_s"] * NANOSECONDS_IN_A_SECOND),
        longest_silence_ns=round(gate["longest_silence_s"] * NANOSECONDS_IN_A_SECOND),
    )


def arguments_from_the_command() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="기록이 온전한지, 제어기가 규칙을 지켰는지 본다")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--settings", type=Path, help="제어기의 설정. 주지 않으면 so101_bringup의 controllers.yaml")
    return parser.parse_args()


def main() -> int:
    arguments = arguments_from_the_command()
    settings = arguments.settings
    if settings is None:
        settings = Path(get_package_share_directory("so101_bringup")) / "config" / "controllers.yaml"
    wholeness = WholenessOfARecording()
    rules = RulesTheControlKept(limits_in(settings))
    for topic, message in messages_in(arguments.recording, (TOP_PICTURES, WRIST_PICTURES, REPORTS, TARGETS)):
        wholeness.look_at(topic, message)
        rules.look_at(topic, message)
    print("기록이 온전한가")
    print(text_of(wholeness.findings()))
    print("제어기가 규칙을 지켰는가")
    print(text_of(rules.findings()))
    everything_is_kept = all(finding.is_kept() for finding in [*wholeness.findings(), *rules.findings()])
    return int(not everything_is_kept)


if __name__ == "__main__":
    sys.exit(main())
