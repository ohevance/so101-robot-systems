"""안전 장치의 한계값과, 판단한 이유를 적는 글."""

from dataclasses import dataclass

GAP_UNCHANGED = "그대로"
HOLD_GAP_KEEPING = "틈이 남도록 목표를 고침"
STOP_GAP_TOO_SMALL = "틈이 너무 좁음"
STOP_ABNORMAL_POSITIONS = "각도를 믿을 수 없음"
STOP_LATE_STEP = "제어가 늦음"
STOP_NOT_FOLLOWING = "팔이 목표를 따라오지 못함"
STOP_REQUESTED_BY_PERSON = "사람이 멈춤"


@dataclass(frozen=True)
class GuardLimits:
    """각도의 단위는 rad, 거리는 m, 시간은 초다."""

    # 학습할 때 명령의 값 1이 관절 목표를 옮기는 폭과 같다.
    max_target_change_rad: float = 0.05
    # 실제 팔의 기록에서 가장 빠른 관절은 한 스텝에 0.117rad를 움직였다.
    max_position_change_rad: float = 0.15
    # 도달할 자세와 지금 각도의 차이. 막힌 관절을 이만큼 떨어진 목표로 밀면 모터가 1.6N·m을 낸다(한도는 2.94N·m).
    max_stalled_distance_rad: float = 0.10
    # 각도 센서의 최소 단위의 2배. 이보다 적게 움직였으면 움직이지 않은 것으로 본다.
    min_progress_rad: float = 0.003
    # 팔과 책상 사이, 그리고 팔의 두 부분 사이에 남겨 두는 틈.
    min_gap_m: float = 0.005
    # 지금 속도로 이만큼 더 움직인 자세에서도 틈을 계산한다. 새 목표를 보내도 팔은 한 스텝 안에 그 1~19%만 움직이고,
    # 두 스텝 뒤에야 20~45%를 움직인다(기록에 맞춘 팔, 지연 0~27ms에서 측정). 0이면 속도를 고려하지 않는다.
    look_ahead_steps: int = 2
    # 한 스텝은 33ms다. 그 2배다.
    max_step_duration_s: float = 0.066
    stop_step_count: int = 5
