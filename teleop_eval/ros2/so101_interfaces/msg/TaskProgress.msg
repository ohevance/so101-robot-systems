# 블록을 상자에 넣는 일이 어디까지 왔는지. 트리의 잎이 바뀔 때마다 낸다.
# 화면에 글을 달거나, 정한 때에 고장을 내 보는 노드가 받는다.

std_msgs/Header header

# 몇 번째 블록의 몇 번째 시도인가. 둘 다 1부터 센다. 정책이 아직 움직이지 않았으면 시도는 0이다.
uint32 block
uint32 attempt

# 지금 하는 잎의 이름. so101_task/trees의 파일에 적힌 이름이다. 예: PolicyPutsTheBlockIntoTheBox
string leaf
