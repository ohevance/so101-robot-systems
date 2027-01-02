"""팔로워의 보정 값을 파일 둘로 쓴다. 2026-12-11에 LeRobot으로 보정한 값(range_min, range_max)에서 셈한다.

  follower_calibration.json    LeRobot의 0도 그대로. 시뮬레이션이 쓴다
  real_arm_calibration.json    로봇 파일의 0도에 맞춘 것. 실제 팔이 쓴다

두 0도는 다르다(어깨 +5.7도, 손목 회전 -87.8도 등). 그대로 쓰면 정책도 계획도 손끝이 몇 cm 어긋난다. 차이는 책상을 찍은
카메라의 이미지로 추정한 것이다(reinforcement_learning/estimate_camera_and_joint_zeros.py, 결정 기록 0022).
집게의 폭도 실제로 도는 각도로 바꾼다.

값은 results/2026-12-12/01_state_and_bus_reads.txt의 follower.json 줄에 있다. 팔을 다시 보정하면 아래의 표를 고치고,
영점도 다시 찾은 뒤에 다시 돌린다.

실행: PYTHONPATH=reinforcement_learning python teleop_eval/write_the_calibration_of_the_follower.py
"""

from pathlib import Path

from calibration_of_the_arm import (
    NAME_OF_THE_JAW,
    CalibrationOfTheArm,
    calibration_of_an_arm_joint,
    calibration_of_the_jaw,
    text_of_the_calibration,
    with_the_zero,
)
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW
from scene_in_the_pictures import load_the_scene
from so101_table_environment import build_the_model_of_the_environment

TELEOP_EVAL = Path(__file__).resolve().parent
FOLDER_OF_THE_CALIBRATIONS = TELEOP_EVAL / "ros2" / "so101_description" / "config"
FILE_OF_THE_CALIBRATION = FOLDER_OF_THE_CALIBRATIONS / "follower_calibration.json"
FILE_FOR_THE_REAL_ARM = FOLDER_OF_THE_CALIBRATIONS / "real_arm_calibration.json"
FILE_OF_THE_ZEROS = TELEOP_EVAL.parent / "results/2026-12-31/camera_and_zeros/scene_of_the_pictures.json"
# 관절, 모터의 번호, range_min, range_max.
RANGES_OF_THE_FOLLOWER = (
    ("shoulder_pan", 1, 765, 3316),
    ("shoulder_lift", 2, 525, 2839),
    ("elbow_flex", 3, 919, 3033),
    ("wrist_flex", 4, 888, 3102),
    ("wrist_roll", 5, 0, 4095),
    (NAME_OF_THE_JAW, 6, 2032, 3497),
)


def calibration_of_the_follower() -> CalibrationOfTheArm:
    closed, opened = build_the_model_of_the_environment().actuator(NAME_OF_THE_JAW).ctrlrange
    return calibration_with_the_jaw((float(closed), float(opened)))


def calibration_of_the_real_arm() -> CalibrationOfTheArm:
    zeros = load_the_scene(FILE_OF_THE_ZEROS).zeros
    joints = []
    for joint, zero in zip(calibration_with_the_jaw(LIMITS_OF_THE_REAL_JAW).joints, zeros, strict=True):
        joints.append(with_the_zero(joint, zero))
    return CalibrationOfTheArm(tuple(joints))


def calibration_with_the_jaw(closed_and_open: tuple[float, float]) -> CalibrationOfTheArm:
    joints = []
    for name, id_of_the_motor, range_min, range_max in RANGES_OF_THE_FOLLOWER:
        if name == NAME_OF_THE_JAW:
            joints.append(calibration_of_the_jaw(id_of_the_motor, range_min, range_max, closed_and_open))
        else:
            joints.append(calibration_of_an_arm_joint(name, id_of_the_motor, range_min, range_max))
    return CalibrationOfTheArm(tuple(joints))


def main() -> None:
    FOLDER_OF_THE_CALIBRATIONS.mkdir(parents=True, exist_ok=True)
    FILE_OF_THE_CALIBRATION.write_text(text_of_the_calibration(calibration_of_the_follower()), encoding="utf-8")
    FILE_FOR_THE_REAL_ARM.write_text(text_of_the_calibration(calibration_of_the_real_arm()), encoding="utf-8")
    print(f"썼습니다: {FILE_OF_THE_CALIBRATION.name}, {FILE_FOR_THE_REAL_ARM.name}")


if __name__ == "__main__":
    main()
