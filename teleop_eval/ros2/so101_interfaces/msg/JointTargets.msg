# 관절 여섯 개의 목표. 정책이나 조종하는 쪽이 제어기에 보낸다. 제어기는 그대로 믿지 않고 검사한 뒤에 따른다.

# 목표를 계산한 시각.
std_msgs/Header header

# 보내는 쪽이 팔을 넘겨받은 시각(ns). 번호가 큰 쪽, 곧 나중에 넘겨받은 쪽의 목표만 따른다.
# 보내는 쪽이 죽었다 다시 시작하면 sequence가 1로 돌아가므로, 둘을 함께 봐야 새것인지 안다.
uint64 session

# 넘겨받은 뒤로 1부터 센 번호. 이미 받은 번호와 그보다 작은 번호는 버린다.
uint64 sequence

# 이 목표를 계산할 때 본 카메라 장면이 찍힌 시각. 카메라를 보지 않았으면 header.stamp와 같다. 드라이버가 도착한 때를
# 적는 카메라면, 도착하는 데 걸린 시간을 뺀 것이다.
# 제어기는 계산한 시각이 아니라 이 시각으로 목표가 오래된 것인지 본다.
builtin_interfaces/Time time_of_the_observation

# rad. 순서는 shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
float64[6] positions

# 참이면 positions로 가지 않고 지금 자리에 선다. 어떻게 서는지는 제어기 한 곳에서 정한다(joint_target_gate.hpp).
bool stay_where_you_are
