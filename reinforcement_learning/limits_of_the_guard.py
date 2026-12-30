"""안전 장치의 한계와, 판단의 까닭을 적는 말."""

from dataclasses import dataclass

GOES_AS_ASKED = "그대로"
GAPS_WERE_KEPT = "틈을 지키게 고침"
GAP_IS_TOO_SMALL = "틈이 너무 좁음"
ANGLES_THAT_CANNOT_BE = "각도를 믿을 수 없음"
STEP_TOOK_TOO_LONG = "제어가 늦음"
ARM_DOES_NOT_FOLLOW = "팔이 목표를 따라오지 못함"
ASKED_BY_THE_PERSON = "사람이 멈춤"


@dataclass(frozen=True)
class LimitsOfTheGuard:
    """각도의 단위는 rad, 거리는 m, 시간은 초다."""

    # 학습할 때 행동 1이 옮기는 폭과 같다.
    largest_change_of_a_target: float = 0.05
    # 실제 팔의 기록에서 가장 빠른 관절은 한 스텝에 0.117rad를 움직였다.
    largest_change_of_an_angle: float = 0.15
    # 팔이 가서 설 자세와 지금의 각도 사이. 막힌 관절을 이만큼에서 밀면 모터가 1.6N·m을 낸다(한도는 2.94N·m).
    largest_distance_without_progress: float = 0.10
    # 각도 센서의 두 칸. 이보다 적게 움직였으면 움직이지 않은 것으로 본다.
    least_progress: float = 0.003
    # 팔과 책상 사이, 그리고 팔의 두 부분 사이에 남겨 두는 틈.
    smallest_gap: float = 0.005
    # 지금의 빠르기로 이만큼 더 간 자세에서도 틈을 본다. 새 목표를 주어도 팔은 한 스텝 안에 그 1~19%만 움직이고, 두 스텝
    # 뒤에야 20~45%를 움직인다(기록에 맞춘 팔, 지연 0~27ms에서 잰 것). 0이면 빠르기를 보지 않는다.
    steps_to_look_ahead: int = 2
    # 한 스텝은 33ms다. 그 두 배다.
    longest_step: float = 0.066
    steps_in_a_row_before_a_stop: int = 5
