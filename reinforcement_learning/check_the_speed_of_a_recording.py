"""모션 캡처 파일의 빠르기가 맞는지, 동작을 한 사람의 몸으로 확인한다. 로봇으로 옮기기 전에 본다.

왜: 살사 춤의 정책은 두 배로 더 배워도 기준에 못 미쳤다. 로봇의 동작이 마찰 1.35를 요구해서였다. 그런데 춤을 춘
사람의 무게중심으로 셈해도 1.49였다. 가장 힘찬 운동에도 0.8이면 충분하다고 보므로(E. C. Frederick, Optimal Frictional
Properties for Sport Shoes and Sport Surfaces), 사람이 출 수 없는 춤이다. 파일의 빠르기가 두 배로 적혀 있었다.
빠르기가 두 배면 가속도는 네 배다.

사람의 무게중심은 몸의 마디 열둘의 무게로 셈한다. 마디마다의 무게와 무게중심의 자리는 D. A. Winter, Biomechanics and
Motor Control of Human Movement의 표에 있는 값이다.

실행: python check_the_speed_of_a_recording.py --motions 36_02.bvh 13_29.bvh 61_01.bvh
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from footsteps_of_a_person import FRAMES_IN_A_SECOND, at_even_times
from friction_of_a_moving_body import friction_needed
from motion_capture_file import MotionOfAPerson, read_the_motion

# 가장 힘찬 운동에도 이만큼이면 충분하다고 보는 마찰이다(위의 논문). 이보다 큰 마찰이 드는 동작은 빠르기부터 의심한다.
FRICTION_OF_THE_HARDEST_SPORT = 0.8
PICTURES_IN_A_SECOND_TO_TRY = (120.0, 60.0, 30.0)


@dataclass(frozen=True)
class PartOfTheBody:
    """몸의 마디 하나. place는 처음 관절에서 끝 관절까지를 1로 볼 때 무게중심의 자리다."""

    first_joint: str
    last_joint: str
    share_of_the_weight: float
    place: float


PARTS_OF_THE_BODY = (
    PartOfTheBody("Hips", "Neck", 0.497, 0.5),
    PartOfTheBody("Neck", "Head", 0.081, 1.0),
    PartOfTheBody("LeftArm", "LeftForeArm", 0.028, 0.436),
    PartOfTheBody("LeftForeArm", "LeftHand", 0.022, 0.682),
    PartOfTheBody("RightArm", "RightForeArm", 0.028, 0.436),
    PartOfTheBody("RightForeArm", "RightHand", 0.022, 0.682),
    PartOfTheBody("LeftUpLeg", "LeftLeg", 0.1, 0.433),
    PartOfTheBody("LeftLeg", "LeftFoot", 0.0465, 0.433),
    PartOfTheBody("LeftFoot", "LeftToeBase", 0.0145, 0.5),
    PartOfTheBody("RightUpLeg", "RightLeg", 0.1, 0.433),
    PartOfTheBody("RightLeg", "RightFoot", 0.0465, 0.433),
    PartOfTheBody("RightFoot", "RightToeBase", 0.0145, 0.5),
)


def centers_of_mass_of_the_person(motion: MotionOfAPerson) -> numpy.ndarray:
    """[프레임, 3]의 무게중심의 자리(m)."""
    centers = numpy.zeros((len(motion.places), 3))
    for part in PARTS_OF_THE_BODY:
        first, last = motion.place_of(part.first_joint), motion.place_of(part.last_joint)
        centers += part.share_of_the_weight * (first + part.place * (last - first))
    return centers


def friction_the_person_needed(motion: MotionOfAPerson) -> float:
    """그 빠르기로 움직였다면 바닥의 마찰이 가장 많이 든 때의 값."""
    evenly = at_even_times(motion, FRAMES_IN_A_SECOND)
    return float(friction_needed(centers_of_mass_of_the_person(evenly), evenly.seconds_of_a_frame).max())


def fastest_speed_a_person_can_do(motion: MotionOfAPerson) -> float:
    """사람이 할 수 있는 빠르기 가운데 가장 빠른 것(1초의 장수). 모두 할 수 없으면 0이다."""
    for pictures_in_a_second in PICTURES_IN_A_SECOND_TO_TRY:
        slower = replace(motion, seconds_of_a_frame=1.0 / pictures_in_a_second)
        if friction_the_person_needed(slower) <= FRICTION_OF_THE_HARDEST_SPORT:
            return pictures_in_a_second
    return 0.0


def verdict_on_the_speed(motion: MotionOfAPerson) -> str:
    """지금 쓰는 빠르기를 사람이 할 수 있는지, 없다면 어느 빠르기가 의심스러운지."""
    fastest = fastest_speed_a_person_can_do(motion)
    if friction_the_person_needed(motion) <= FRICTION_OF_THE_HARDEST_SPORT:
        return "사람이 할 수 있음"
    if fastest == 0.0:
        return "사람이 할 수 없음. 빠르기만으로는 설명되지 않습니다"
    return f"사람이 할 수 없음. 1초에 {fastest:.0f}장으로 찍은 것이 아닌지 확인하세요"


def main() -> None:
    parser = argparse.ArgumentParser(description="모션 캡처 파일의 빠르기가 맞는지 사람의 몸으로 확인한다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    arguments = parser.parse_args()
    for path in arguments.motions:
        motion = read_the_motion(path)
        words = []
        for pictures_in_a_second in PICTURES_IN_A_SECOND_TO_TRY:
            needed = friction_the_person_needed(replace(motion, seconds_of_a_frame=1.0 / pictures_in_a_second))
            words.append(f"{pictures_in_a_second:.0f}장이면 {needed:.2f}")
        print(f"[사람] {path.stem} | 드는 마찰: {', '.join(words)}")
        print(f"  쓰는 빠르기: 1초에 {1.0 / motion.seconds_of_a_frame:.0f}장 | {verdict_on_the_speed(motion)}")


if __name__ == "__main__":
    main()
