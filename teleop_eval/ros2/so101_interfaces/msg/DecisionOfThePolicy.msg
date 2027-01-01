# 정책이 한 번 판단할 때 무엇을 보았는지. 기록을 다시 돌려 같은 목표가 나오는지 볼 때만 쓴다. 제어에는 쓰지 않는다.
#
# 노드마다 메시지가 도착하는 차례가 달라, 기록에 남은 차례만으로는 추론 노드가 어느 것을 보고 판단했는지 알 수 없다.
# 그래서 무엇을 보았는지를 판단한 쪽이 적는다. 그림과 보고는 다시 싣지 않고 그것의 시각만 적는다.

# 판단을 마친 시각.
std_msgs/Header header

# 이 판단으로 낸 목표(JointTargets)의 session, sequence와 같다.
uint64 session
uint64 sequence

# 위쪽 카메라의 그림이 끊겨 판단하지 못하고, 그 자리에 서라는 목표를 보냈다. 정책이 낸 목표가 아니다.
bool only_told_the_arm_to_stay

# 본 그림과 팔의 보고에 적혀 있던 시각(header.stamp). 위쪽 그림의 것은 판단했을 때만 뜻이 있다.
builtin_interfaces/Time stamp_of_the_top_picture
builtin_interfaces/Time stamp_of_the_wrist_picture
builtin_interfaces/Time stamp_of_the_report

# 그림이 찍힌 때부터 새 목표가 모터로 나갈 때까지 걸린다고 본 시간(ns).
int64 expected_delay_ns
