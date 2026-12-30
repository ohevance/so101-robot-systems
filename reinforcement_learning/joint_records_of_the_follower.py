"""실제 팔(SO-101 팔로워)의 관절 기록: 스텝마다 받은 명령과 잰 각도.

2026년 12월 12일에 사람이 리더 팔로 조종해 기록한 데이터셋(so101_block_in_box_v1)의 숫자다. 1초에 30번 기록했다.
한 스텝에서 각도를 먼저 읽고 명령을 나중에 보냈다. 그래서 스텝 t의 명령이 만든 움직임은 스텝 t+1의 각도부터 보인다.

모터의 설정(2026-12-12에 읽음): STS3215 여섯 개, 12.4V, 위치 제어의 P 16, I 0, D 32.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy
from motors_of_the_so101 import NUMBER_OF_MOTORS

FILE_OF_THE_RECORDS = (
    Path(__file__).resolve().parents[1] / "results/2026-12-12/joint_records/so101_block_in_box_v1_joints.npz"
)
# 모방학습에서도 뺀 에피소드다. 연습이거나 중간에 끊긴 것이다.
EPISODES_LEFT_OUT = (0, 1, 2, 3, 4, 5, 16)
INDEX_OF_THE_JAW = NUMBER_OF_MOTORS - 1
NUMBER_OF_ARM_JOINTS = NUMBER_OF_MOTORS - 1
LARGEST_VALUE_OF_THE_JAW = 100.0

# 실제 집게가 다 닫힌 각도와 다 벌린 각도(로봇 파일의 각도, rad).
# 닫은 자리는 로봇 파일에서 두 턱의 끝이 맞닿는 각도다. 폭은 실제 집게를 다 닫은 자리에서 다 벌린 자리까지 모터가 도는
# 각도다(모터의 눈금 2032에서 3497까지, 한 바퀴가 4096눈금. results/2026-12-12/의 01번 파일).
ANGLE_OF_THE_CLOSED_JAW = float(numpy.deg2rad(-11.0))
WIDTH_OF_THE_REAL_JAW = 2.0 * float(numpy.pi) * (3497 - 2032) / 4096
LIMITS_OF_THE_REAL_JAW = (ANGLE_OF_THE_CLOSED_JAW, ANGLE_OF_THE_CLOSED_JAW + WIDTH_OF_THE_REAL_JAW)


@dataclass(frozen=True)
class JointRecord:
    """에피소드 하나. 두 배열의 모양은 (스텝, 관절 여섯)이고 단위는 rad다."""

    number_of_the_episode: int
    commands: numpy.ndarray
    measured: numpy.ndarray


def radians_of(values: numpy.ndarray, limits_of_the_jaw: tuple[float, float]) -> numpy.ndarray:
    """LeRobot의 값을 rad로 바꾼다. 팔의 관절은 도이고, 집게는 0(닫힘)에서 100(열림) 사이다."""
    radians = numpy.deg2rad(values.astype(numpy.float64))
    closed, opened = limits_of_the_jaw
    share_of_the_opening = values[:, INDEX_OF_THE_JAW] / LARGEST_VALUE_OF_THE_JAW
    radians[:, INDEX_OF_THE_JAW] = closed + (opened - closed) * share_of_the_opening
    return radians


def records_of_the_real_arm(
    limits_of_the_jaw: tuple[float, float], file_of_the_records: Path = FILE_OF_THE_RECORDS
) -> list[JointRecord]:
    """쓰는 에피소드 49개를 번호의 순서로 돌려준다."""
    contents = numpy.load(file_of_the_records)
    numbers = contents["numbers_of_the_episodes"]
    commands = radians_of(contents["commands"], limits_of_the_jaw)
    measured = radians_of(contents["measured"], limits_of_the_jaw)
    records = []
    for number in sorted(set(numbers.tolist()) - set(EPISODES_LEFT_OUT)):
        is_of_the_episode = numbers == number
        records.append(JointRecord(number, commands[is_of_the_episode], measured[is_of_the_episode]))
    return records


def halves_of(records: list[JointRecord]) -> tuple[list[JointRecord], list[JointRecord]]:
    """번갈아 둘로 나눈다. 앞의 것은 모터의 값을 찾는 데, 뒤의 것은 찾은 값을 확인하는 데 쓴다."""
    return records[0::2], records[1::2]
