# 시뮬레이션이 아는 블록의 자리와 판정. 평가에만 쓴다. 정책은 이것을 보지 않는다.

std_msgs/Header header

# 세 조건이 모두 참이면 블록이 상자 안에 있다(reinforcement_learning/so101_table_judgment.py).
bool is_in_the_box
bool is_between_the_walls
bool is_below_the_rim
bool is_released_by_the_arm

# 상자 안에 이어서 있은 시간(s). 1초가 되면 성공으로 본다.
float64 seconds_in_the_box

# 블록의 가운데가 있는 자리(m). x는 팔의 앞, y는 팔의 왼쪽, z는 위다.
geometry_msgs/Point place_of_the_block

# 블록을 새로 놓을 때마다 1씩 는다. 앞 시도의 판정을 이번 것으로 잘못 읽지 않으려고 쓴다.
uint64 number_of_the_placement
