"""모터의 눈금과 관절의 각도를 바꾸는 셈의 테스트.

기대값은 LeRobot 0.7.0의 식으로 따로 셈해 숫자로 적은 것이다.
  팔의 관절: 도 = (눈금 - 두 끝의 가운데) × 360 ÷ 4095
  집게: % = (눈금 - 닫힌 끝) ÷ (열린 끝 - 닫힌 끝) × 100
"""

import json
import math
from pathlib import Path

import numpy
import pytest
from calibration_of_the_arm import (
    CalibrationOfAJoint,
    CalibrationOfTheArm,
    calibration_of_an_arm_joint,
    calibration_of_the_jaw,
    load_the_calibration,
    text_of_the_calibration,
)
from follower_of_the_so101 import UnitsOfTheFollower
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from scene_in_the_pictures import load_the_scene
from so101_table_environment import build_the_model_of_the_environment
from write_the_calibration_of_the_follower import (
    FILE_FOR_THE_REAL_ARM,
    FILE_OF_THE_CALIBRATION,
    FILE_OF_THE_ZEROS,
    calibration_of_the_follower,
    calibration_of_the_real_arm,
)

# 2026-12-12에 실제 팔로워에서 읽은 눈금(results/2026-12-12/01_state_and_bus_reads.txt)과, 위의 식으로 셈한 값.
TICKS_OF_THE_RECORD = (1983, 592, 3041, 2755, 2012, 2052)
DEGREES_OF_THE_RECORD = (-5.05, -95.82, 93.63, 66.81, -3.12)
PERCENT_OF_THE_JAW_IN_THE_RECORD = 1.37
# 사진에서 찾은, 읽은 각도에 더할 각도(results/2026-12-31/camera_and_zeros/scene_of_the_pictures.json).
DEGREES_TO_ADD = (0.0, 5.674, -3.537, 3.628, -87.76)


def test_the_angles_are_those_of_lerobot() -> None:
    angles = calibration_of_the_follower().angles_of(numpy.array(TICKS_OF_THE_RECORD))
    assert numpy.rad2deg(angles[:5]) == pytest.approx(DEGREES_OF_THE_RECORD, abs=0.01)


def test_the_jaw_is_closed_at_the_lowest_and_open_at_the_highest_ticks() -> None:
    calibration = calibration_of_the_follower()
    closed = calibration.angles_of(numpy.array([2040, 1682, 1976, 1995, 2047, 2032]))[5]
    opened = calibration.angles_of(numpy.array([2040, 1682, 1976, 1995, 2047, 3497]))[5]
    assert numpy.rad2deg(closed) == pytest.approx(-10.0, abs=1e-3)
    assert numpy.rad2deg(opened) == pytest.approx(100.0, abs=1e-3)
    in_the_record = calibration.angles_of(numpy.array(TICKS_OF_THE_RECORD))[5]
    percent = (in_the_record - closed) / (opened - closed) * 100
    assert percent == pytest.approx(PERCENT_OF_THE_JAW_IN_THE_RECORD, abs=0.01)


def test_the_real_arm_adds_the_zeros_that_were_found_in_the_pictures() -> None:
    angles = numpy.rad2deg(calibration_of_the_real_arm().angles_of(numpy.array(TICKS_OF_THE_RECORD)))
    assert angles[:5] == pytest.approx(numpy.add(DEGREES_OF_THE_RECORD, DEGREES_TO_ADD), abs=0.01)


def test_the_driver_and_the_program_that_runs_the_policies_see_the_same_arm() -> None:
    """강화학습 쪽의 실행 프로그램은 LeRobot이 읽은 값을 거쳐 각도를 셈한다. 같은 눈금이면 같은 각도여야 한다."""
    model = build_the_model_of_the_environment()
    units = UnitsOfTheFollower(model, load_the_scene(FILE_OF_THE_ZEROS).zeros, LIMITS_OF_THE_REAL_JAW)
    in_lerobot = {}
    for joint, degrees in zip(calibration_of_the_follower().names, DEGREES_OF_THE_RECORD, strict=False):
        in_lerobot[f"{joint}.pos"] = degrees
    in_lerobot["gripper.pos"] = PERCENT_OF_THE_JAW_IN_THE_RECORD
    in_the_driver = calibration_of_the_real_arm().angles_of(numpy.array(TICKS_OF_THE_RECORD))
    assert in_the_driver == pytest.approx(units.convert_to_radians(in_lerobot), abs=2e-4)


def test_going_to_ticks_and_back_loses_at_most_half_a_tick() -> None:
    calibration = calibration_of_the_follower()
    angles = numpy.array([0.3, -0.7, 1.1, 0.2, -2.0, 0.9])
    there_and_back = calibration.angles_of(calibration.nearest_ticks_of(angles))
    half_a_tick = math.pi / 4095
    assert numpy.max(numpy.abs(there_and_back - angles)) <= half_a_tick


def test_a_full_turn_in_a_second_is_all_the_ticks_in_a_second() -> None:
    joint = calibration_of_an_arm_joint("shoulder_pan", 1, 0, 4095)
    speeds = CalibrationOfTheArm((joint,)).ticks_per_second_of(numpy.array([-2.0 * math.pi]))
    assert speeds.tolist() == [-4095]


@pytest.mark.parametrize(("lowest", "highest"), [(-1, 100), (100, 100), (100, 4096)])
def test_ends_that_cannot_be_right_are_refused(lowest: int, highest: int) -> None:
    with pytest.raises(ValueError, match="눈금의 끝"):
        calibration_of_an_arm_joint("elbow_flex", 3, lowest, highest)


def test_a_tick_without_an_angle_is_refused() -> None:
    with pytest.raises(ValueError, match="한 눈금의 각도"):
        CalibrationOfAJoint("elbow_flex", 3, 0, 4095, 2047.5, 0.0)


def test_what_is_written_can_be_read_again(tmp_path: Path) -> None:
    calibration = CalibrationOfTheArm(
        (calibration_of_an_arm_joint("shoulder_pan", 1, 765, 3316), calibration_of_the_jaw(6, 2032, 3497, (-0.2, 1.7)))
    )
    file = tmp_path / "calibration.json"
    file.write_text(text_of_the_calibration(calibration), encoding="utf-8")
    assert load_the_calibration(file).joints == calibration.joints


def test_the_files_in_the_repository_are_the_ones_that_are_computed() -> None:
    assert FILE_OF_THE_CALIBRATION.read_text(encoding="utf-8") == text_of_the_calibration(calibration_of_the_follower())
    assert FILE_FOR_THE_REAL_ARM.read_text(encoding="utf-8") == text_of_the_calibration(calibration_of_the_real_arm())
    assert list(json.loads(FILE_OF_THE_CALIBRATION.read_text(encoding="utf-8"))) == list(
        calibration_of_the_follower().names
    )
