"""실제 팔(SO-101 팔로워)의 관절 기록: 스텝마다 보낸 명령과 측정한 각도.

2026년 12월 12일에 사람이 리더 팔로 조종해 기록한 데이터셋(so101_block_in_box_v1)의 값이다. 1초에 30번 기록했다.
한 스텝에서 각도를 먼저 읽고 명령을 나중에 보냈다. 그래서 스텝 t의 명령으로 생긴 움직임은 스텝 t+1의 각도부터
나타난다.

모터의 설정(2026-12-12에 읽음): STS3215 6개, 12.4V, 위치 제어의 P 16, I 0, D 32.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
from motors_of_the_so101 import MOTOR_COUNT

RECORDS_FILE = Path(__file__).resolve().parents[1] / "results/2026-12-12/joint_records/so101_block_in_box_v1_joints.npz"
# 모방학습에서도 뺀 에피소드다. 연습으로 기록했거나 중간에 끊긴 것이다.
EPISODES_LEFT_OUT = (0, 1, 2, 3, 4, 5, 16)
JAW_INDEX = MOTOR_COUNT - 1
ARM_JOINT_COUNT = MOTOR_COUNT - 1
MAX_JAW_VALUE = 100.0

# 실제 집게를 다 닫은 각도와 다 벌린 각도(로봇 모델의 각도, rad).
# 닫은 각도는 로봇 모델에서 집게의 두 턱 끝이 맞닿는 각도다. 벌린 각도는 거기에, 실제 집게를 다 닫은 위치에서 다 벌린
# 위치까지 모터가 회전한 각도를 더한 것이다(모터의 눈금 2032에서 3497까지, 한 바퀴가 4096눈금. results/2026-12-12/의
# 01번 파일).
CLOSED_JAW_ANGLE_RAD = float(numpy.deg2rad(-11.0))
REAL_JAW_RANGE_RAD = 2.0 * float(numpy.pi) * (3497 - 2032) / 4096
LIMITS_OF_THE_REAL_JAW = (CLOSED_JAW_ANGLE_RAD, CLOSED_JAW_ANGLE_RAD + REAL_JAW_RANGE_RAD)


@dataclass(frozen=True)
class JointRecord:
    """에피소드 하나의 기록. 두 배열의 형태(shape)는 (스텝, 관절 6개)이고 단위는 rad다."""

    episode_index: int
    commands: numpy.ndarray
    measured: numpy.ndarray


def convert_to_radians(values: numpy.ndarray, jaw_limits: tuple[float, float]) -> numpy.ndarray:
    """LeRobot의 값을 rad로 바꾼다. 팔의 관절은 도이고, 집게는 0(닫힘)에서 100(열림)까지의 값이다."""
    joint_positions_rad = numpy.deg2rad(values.astype(numpy.float64))
    closed, opened = jaw_limits
    opening_fraction = values[:, JAW_INDEX] / MAX_JAW_VALUE
    joint_positions_rad[:, JAW_INDEX] = closed + (opened - closed) * opening_fraction
    return joint_positions_rad


def load_real_arm_records(jaw_limits: tuple[float, float], records_file: Path = RECORDS_FILE) -> list[JointRecord]:
    """사용하는 에피소드 49개를 번호 순서로 돌려준다."""
    contents = numpy.load(records_file)
    numbers = contents["episode_indices"]
    commands = convert_to_radians(contents["commands"], jaw_limits)
    measured = convert_to_radians(contents["measured"], jaw_limits)
    records = []
    for episode_index in sorted(set(numbers.tolist()) - set(EPISODES_LEFT_OUT)):
        is_in_episode = numbers == episode_index
        records.append(JointRecord(episode_index, commands[is_in_episode], measured[is_in_episode]))
    return records


def split_records(records: list[JointRecord]) -> tuple[list[JointRecord], list[JointRecord]]:
    """기록을 번갈아 둘로 나눈다. 앞의 것은 모터의 값을 찾는 데, 뒤의 것은 찾은 값을 확인하는 데 쓴다."""
    return records[0::2], records[1::2]
