"""모션 캡처 파일의 재생 속도가 맞는지 확인한다. 로봇의 동작으로 바꾸기 전에, 사람이 할 수 있는 동작인지 계산해서
확인한다.

이유: 살사 춤을 따라 하는 정책은 2배로 더 학습해도 기준에 못 미쳤다. 로봇의 동작에 마찰 계수 1.35가 필요했기 때문이다.
그런데 춤을 춘 사람의 무게중심으로 계산해도 1.49였다. 가장 격렬한 운동에도 0.8이면 충분하다고 하므로(E. C. Frederick,
Optimal Frictional Properties for Sport Shoes and Sport Surfaces), 사람이 출 수 없는 춤이다. 파일에 재생 속도가 2배로
잘못 적혀 있었다. 속도가 2배면 가속도는 4배다.

사람의 무게중심은 몸을 12개 부분으로 나눠서 계산한다. 부분마다의 무게와 무게중심의 위치는 D. A. Winter, Biomechanics
and Motor Control of Human Movement의 표에 있는 값이다.

실행: python check_recording_frame_rate.py --motions 36_02.bvh 13_29.bvh 61_01.bvh
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from footstep_retargeting import FRAME_RATE_HZ, resample_motion
from motion_capture_file import HumanMotion, read_motion_file
from required_friction import compute_required_friction

# 가장 격렬한 운동에도 이만큼이면 충분하다고 하는 마찰 계수(위의 논문). 이보다 큰 마찰이 필요한 동작은 재생 속도부터
# 의심한다.
HARDEST_SPORT_FRICTION = 0.8
CANDIDATE_FRAME_RATES_HZ = (120.0, 60.0, 30.0)


@dataclass(frozen=True)
class BodySegment:
    """몸의 한 부분. center_position_ratio는 첫 관절에서 끝 관절까지의 길이를 1로 볼 때 무게중심의 위치다."""

    first_joint: str
    last_joint: str
    mass_fraction: float
    center_position_ratio: float


BODY_SEGMENTS = (
    BodySegment("Hips", "Neck", 0.497, 0.5),
    BodySegment("Neck", "Head", 0.081, 1.0),
    BodySegment("LeftArm", "LeftForeArm", 0.028, 0.436),
    BodySegment("LeftForeArm", "LeftHand", 0.022, 0.682),
    BodySegment("RightArm", "RightForeArm", 0.028, 0.436),
    BodySegment("RightForeArm", "RightHand", 0.022, 0.682),
    BodySegment("LeftUpLeg", "LeftLeg", 0.1, 0.433),
    BodySegment("LeftLeg", "LeftFoot", 0.0465, 0.433),
    BodySegment("LeftFoot", "LeftToeBase", 0.0145, 0.5),
    BodySegment("RightUpLeg", "RightLeg", 0.1, 0.433),
    BodySegment("RightLeg", "RightFoot", 0.0465, 0.433),
    BodySegment("RightFoot", "RightToeBase", 0.0145, 0.5),
)


def compute_human_center_of_mass_m(motion: HumanMotion) -> numpy.ndarray:
    """프레임마다 사람의 무게중심의 위치를 계산한다."""
    center_of_mass_m = numpy.zeros((len(motion.positions_m), 3))
    for segment in BODY_SEGMENTS:
        first_positions_m, last_positions_m = (
            motion.get_position_m(segment.first_joint),
            motion.get_position_m(segment.last_joint),
        )
        center_of_mass_m += segment.mass_fraction * (
            first_positions_m + segment.center_position_ratio * (last_positions_m - first_positions_m)
        )
    return center_of_mass_m


def compute_max_required_friction(motion: HumanMotion) -> float:
    """지금의 재생 속도로 움직였을 때 필요한 마찰 계수의 최댓값을 계산한다."""
    resampled_motion = resample_motion(motion, FRAME_RATE_HZ)
    return float(
        compute_required_friction(
            compute_human_center_of_mass_m(resampled_motion), resampled_motion.frame_period_s
        ).max()
    )


def find_fastest_feasible_frame_rate_hz(motion: HumanMotion) -> float:
    """사람이 할 수 있는 재생 속도 가운데 가장 빠른 것(1초의 프레임 수)을 찾는다. 모두 할 수 없으면 0이다."""
    for frame_rate_hz in CANDIDATE_FRAME_RATES_HZ:
        slower_motion = replace(motion, frame_period_s=1.0 / frame_rate_hz)
        if compute_max_required_friction(slower_motion) <= HARDEST_SPORT_FRICTION:
            return frame_rate_hz
    return 0.0


def describe_frame_rate_verdict(motion: HumanMotion) -> str:
    """지금의 재생 속도로 사람이 할 수 있는 동작인지 글로 설명한다. 할 수 없으면 어떤 재생 속도가 맞을지도 알려
    준다."""
    fastest_frame_rate_hz = find_fastest_feasible_frame_rate_hz(motion)
    if compute_max_required_friction(motion) <= HARDEST_SPORT_FRICTION:
        return "사람이 할 수 있음"
    if fastest_frame_rate_hz == 0.0:
        return "사람이 할 수 없음. 재생 속도를 바꿔도 마찬가지입니다"
    return f"사람이 할 수 없음. 1초에 {fastest_frame_rate_hz:.0f}프레임으로 찍은 것인지 확인하세요"


def main() -> None:
    parser = argparse.ArgumentParser(description="모션 캡처 파일의 재생 속도로 사람이 할 수 있는 동작인지 확인한다.")
    parser.add_argument("--motions", type=Path, nargs="+", required=True)
    arguments = parser.parse_args()
    for path in arguments.motions:
        motion = read_motion_file(path)
        friction_texts = []
        for frame_rate_hz in CANDIDATE_FRAME_RATES_HZ:
            max_friction = compute_max_required_friction(replace(motion, frame_period_s=1.0 / frame_rate_hz))
            friction_texts.append(f"1초에 {frame_rate_hz:.0f}프레임이면 {max_friction:.2f}")
        print(f"[사람] {path.stem} | 필요한 마찰 계수: {', '.join(friction_texts)}")
        print(f"  지금 쓰는 값: 1초에 {1.0 / motion.frame_period_s:.0f}프레임 | {describe_frame_rate_verdict(motion)}")


if __name__ == "__main__":
    main()
