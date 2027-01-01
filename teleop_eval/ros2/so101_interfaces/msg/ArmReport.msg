# 제어기가 제어 주기마다 내는 보고. 잰 각도와 모터에 보낸 목표가 같은 주기의 것이라, 정책은 이것 하나만 읽으면 된다.

# 모터의 상태를 읽은 시각.
std_msgs/Header header

# 제어기를 켠 뒤로 센 제어 주기의 번호. 제어 주기는 보고가 나가기를 기다리지 않아 가끔 보고를 거른다. 번호가 1보다 많이
# 뛰었으면 주기가 늦은 것이 아니라 보고가 빠진 것이다.
uint64 cycle

# 아직 목표를 받지 않아, 켤 때 모터가 지키던 목표를 지킨다.
uint8 WAITING=0
# 받은 목표를 따른다.
uint8 FOLLOWING=1
# 목표가 끊겨 그 자리에 섰다.
uint8 HOLDING=2
uint8 state

# rad, rad/s. 순서는 JointTargets와 같다.
float64[6] positions
float64[6] velocities
# 이번 주기에 모터에 보낸 목표(rad).
float64[6] targets
# 마지막으로 따른 목표(rad). 멀리 있는 목표는 여러 주기에 나눠 보내므로, 가는 동안에는 targets와 다르다.
float64[6] destination
# targets를 모터에 보낸 시각.
builtin_interfaces/Time time_the_targets_were_sent

# 마지막으로 따른 목표의 번호와, 그 목표가 본 장면의 시각.
uint64 session
uint64 sequence
builtin_interfaces/Time time_of_the_observation

# 처음부터 센 수: 따른 목표와, 버린 목표를 까닭마다 나눈 것.
uint64 accepted
uint64 refused_as_too_old
uint64 refused_as_from_the_future
uint64 refused_as_not_newer
uint64 refused_as_not_finite
# 한 주기에 옮길 수 있는 폭을 넘어 나눠서 옮긴 주기의 수.
uint64 cycles_with_a_limited_step
# 목표가 끊겨 멈춘 횟수.
uint64 times_it_stopped_following
