# 지금 쓰는 정책이 무엇인지. 추론 노드가 정책을 읽을 때 한 번 내고, 나중에 온 쪽도 받는다(transient local).
# 기록에 함께 남아, 어느 정책의 기록인지와 다시 돌릴 때 같은 정책을 쓰는지 알 수 있다.

std_msgs/Header header

# 정책 파일이 있던 폴더의 이름과, 파일의 SHA-256.
string name
string sha256

# 새 목표가 모터에 닿을 때의 팔을 셈해서 보는가. 거짓이면 그림이 찍힌 순간의 팔을 본다.
bool looks_ahead
# 셈에 쓰는 모터 값의 파일의 SHA-256. 로봇 파일의 모터를 그대로 쓰면 비어 있다.
string sha256_of_the_motors
# 제어기가 목표를 옮기는 가장 빠른 속도(rad/s).
float64[6] largest_speeds_rad_per_s
