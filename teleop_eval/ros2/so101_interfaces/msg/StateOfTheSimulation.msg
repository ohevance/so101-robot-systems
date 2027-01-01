# 시뮬레이션의 자세 전부. 기록에서 장면을 다시 그릴 때만 쓴다. 정책도 제어기도 이것을 보지 않는다.

# 같은 시각의 카메라 장면과 stamp가 같다.
std_msgs/Header header

# MuJoCo의 qpos: 팔의 관절 여섯 개의 각도(rad), 블록의 자리(m)와 방향(쿼터니언).
float64[] positions

# BlockJudgment의 것과 같다.
uint64 number_of_the_placement
