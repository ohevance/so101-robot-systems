# 시스템 전체의 상태. 바뀔 때마다 내고, 바뀌지 않아도 0.5초마다 낸다. 나중에 온 쪽도 마지막 것을 받는다(transient local).

# 이 상태가 된 시각이 아니라 이 메시지를 낸 시각이다.
std_msgs/Header header

# 부분들이 켜지기를 기다린다.
uint8 STARTING=0
# 모두 멀쩡하다. 정책은 쉰다. 다른 쪽이 팔을 움직여도 된다.
uint8 READY=1
# 정책이 팔을 움직인다.
uint8 RUNNING=2
# 고장 난 부분을 되살린다. 팔은 움직이지 않는다.
uint8 RECOVERING=3
# 사람이 멈췄거나 되살리지 못했다. reset을 부를 때까지 움직이지 않는다.
uint8 STOPPED=4
uint8 state

# 이 상태가 된 까닭과, 이 상태로 지낸 시간(s).
string why
float64 seconds_in_this_state

# 지금 멀쩡하지 않은 것. 하나에 한 줄이다.
string[] troubles

# 켠 뒤로 되살리기를 시작한 횟수.
uint32 recoveries
