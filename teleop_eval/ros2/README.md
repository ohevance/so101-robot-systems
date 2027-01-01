# SO-101을 ROS 2로 움직이기

학습한 정책이 카메라를 보며 팔을 움직이는 일을 ROS 2 Jazzy의 노드로 나눠 돌린다. 모터 드라이버와 제어기(ros2_control), 감독(상태 머신), 행동 트리는 C++이고, 추론은 Python(PyTorch)이다. 실제 팔 대신 시뮬레이션으로 돌려 보았다. 실제 팔에서는 아직 돌리지 않았다.

과제 환경(`reinforcement_learning/so101_table_environment.py`)과 다른 점은 둘이다. **세계가 정책을 기다려 주지 않는다.** 물리는 실제 시간으로 흐르고, 카메라는 1초에 30번 찍고, 제어는 1초에 100번 돈다. 그리고 **고장이 난다.** 프로그램이 죽고, 카메라가 끊기고, 케이블이 빠진다. 그때 팔이 그 자리에 서고, 스스로 되살아나, 하던 일을 끝내게 했다.

영상은 첫 화면에 정상과 문제를 가리는 법이 적혀 있다. 초록은 정상, 빨강은 문제, 파랑은 정책이 움직이는 중이다.

| 영상 | 볼 것 |
|---|---|
| [노드와 메시지](../../results/2026-12-30/arm_on_ros2/videos/nodes_and_messages.mp4) | 정책이 죽으면 '목표' 화살표만 빨강이 되고 나머지는 그대로 온다 |
| [모터와 주고받는 바이트](../../results/2026-12-30/arm_on_ros2/videos/bytes_of_the_motors.mp4) | 한 주기에 묻고, 여섯 답을 받고, 목표를 보낸다. 답이 깨지거나 오지 않으면 그 칸이 빨강이 된다 |
| [정책이 보는 것](../../results/2026-12-30/arm_on_ros2/videos/what_the_policy_sees.mp4) | 작은 그림 두 장만 보고 블록을 집는다 |
| [그림과 관절 각도의 짝](../../results/2026-12-30/arm_on_ros2/videos/delay_of_the_camera.mp4) | 지연을 모르면 테두리가 팔보다 앞서 가고, 찾은 지연을 빼면 겹친다 |
| [판단을 다시 하기](../../results/2026-12-30/arm_on_ros2/videos/decisions_made_again.mp4) | 같은 정책이면 차이가 모두 0이고, 다른 정책이면 빨강이 된다 |
| [다섯 상태](../../results/2026-12-30/arm_on_ros2/videos/every_state_of_the_system.mp4) | 되살리는 중(빨강)과 사람을 기다림(주황)에서는 팔이 서 있다 |
| [행동 트리](../../results/2026-12-30/arm_on_ros2/videos/tree_after_a_fault.mp4) | 고장이 나면 준비하는 잎부터 다시 하고 두 번째에 넣는다 |
| 고장 일곱: [정책이 죽음](../../results/2026-12-30/arm_on_ros2/videos/policy_dies.mp4), [정책이 굳음](../../results/2026-12-30/arm_on_ros2/videos/policy_freezes.mp4), [위쪽 카메라](../../results/2026-12-30/arm_on_ros2/videos/top_camera_stops.mp4), [손목 카메라](../../results/2026-12-30/arm_on_ros2/videos/wrist_camera_stops.mp4), [모터 하나](../../results/2026-12-30/arm_on_ros2/videos/motor_falls_silent.mp4), [케이블](../../results/2026-12-30/arm_on_ros2/videos/cable_is_pulled.mp4), [뜨거운 모터](../../results/2026-12-30/arm_on_ros2/videos/motor_gets_hot.mp4) | 고장 난 순간 팔이 그 자리에 서고(아래의 흰 줄이 평평해진다), 사람 없이 되살아나 블록을 마저 넣는다 |

## 구성

```mermaid
flowchart LR
  task["행동 트리 so101_task<br/>C++, 일의 차례"]
  mover["mover_of_the_arm<br/>Python, 시작 자세로 옮긴다"]
  supervisor["감독 so101_supervisor<br/>C++, 1초에 50번 둘러본다"]
  control["ros2_control_node<br/>C++, 1초에 100번<br/>드라이버와 제어기"]
  policy["inference_of_the_policy<br/>Python, 1초에 30번"]
  simulation["simulation_of_the_arm<br/>물리, 가짜 모터, 카메라 두 대"]
  task -->|맡긴다, 쉬게 한다| supervisor
  task -->|action| mover
  mover -->|목표| control
  supervisor -->|켠다, 선다| control
  supervisor -->|읽힌다, 깨운다| policy
  control -->|보고, 모터의 온도| supervisor
  control -->|보고| policy
  policy -->|목표| control
  simulation -->|그림| policy
  simulation <-->|가짜 직렬 포트의 바이트| control
```

실제 팔을 쓸 때는 시뮬레이션이 빠지고, 드라이버가 여는 포트와 읽는 보정 파일이 바뀐다. 가짜 모터는 드라이버와 바이트로 이야기하므로, 요청을 만들고 답을 읽는 코드는 시뮬레이션에서도 실제 팔에서와 똑같이 돈다.

실제 팔의 보정 파일(`so101_description/config/real_arm_calibration.json`)에는 관절마다의 영점이 더해져 있다. LeRobot의 0도와 로봇 파일의 0도가 다르기 때문이다(어깨 +5.7도, 팔꿈치 -3.5도, 손목 굽힘 +3.6도, 손목 회전 -87.8도). 영점은 책상을 찍은 사진에서 찾았다([결정 기록 0022](../../docs/decisions/0022-zeros-of-the-real-arm-from-pictures.md)). `is_simulated:=false`를 주면 이 파일을 쓴다.

| 꾸러미 | 하는 일 |
|---|---|
| [`../motor_bus/`](../motor_bus) | 모터(STS3215)와 직렬로 이야기하는 C++ 라이브러리와 가짜 모터. ROS를 모른다 |
| `so101_hardware` | 그 라이브러리를 ros2_control의 드라이버로 만든 것(SystemInterface) |
| `so101_controllers` | 정책의 목표를 검사해 모터로 넘기는 제어기(ControllerInterface) |
| `so101_supervisor` | 부분들이 멀쩡한지 보고, 시스템의 상태를 정하고, 고장 난 부분을 되살리는 감독 |
| `so101_task` | 블록 하나를 상자에 넣는 일의 차례(BehaviorTree.CPP). 나무는 [`trees/put_a_block_into_the_box.xml`](so101_task/trees/put_a_block_into_the_box.xml)에 있다 |
| `so101_interfaces` | 메시지, 서비스, action의 정의 |
| `so101_description` | 링크와 관절(URDF), 모터의 보정 값. URDF는 시뮬레이션의 로봇에서 셈한다 |
| `so101_nodes` | 추론, 시뮬레이션, 옮기기, 재기와 고장 내기, 기록을 살피고 다시 돌리는 도구 |
| `so101_bringup` | 모두 켜는 launch, 기록하는 launch, 설정, 모두 켜고 하는 시험 |

### 제어기가 목표를 검사하는 차례

정책의 출력은 틀릴 수 있어 모터 바로 앞에서 본다. 하나라도 어긋나면 버리고, 까닭마다 센 수를 보고에 적는다.

| 보는 것 | 버리는 때 | 막는 것 |
|---|---|---|
| 유한한 수인가 | NaN이나 무한대가 있다 | 신경망이 발산한 출력 |
| 누가 보냈나(session) | 나중에 팔을 넘겨받은 쪽이 따로 있다 | 두 프로그램이 함께 팔을 움직이는 일 |
| 새것인가(sequence) | 이미 받은 번호이거나 그 앞의 번호다 | 늦게 도착한 앞의 목표 |
| 본 장면이 오래되지 않았나 | 찍힌 지 0.1초가 넘었다 | 밀린 장면으로 움직이는 일 |
| 시계가 맞나 | 0.02초 넘게 앞선 시각이다 | 시계가 틀린 PC가 보낸 옛 목표 |

따르는 목표도 한 주기(0.01초)에 0.02rad(집게는 0.05rad)까지만 옮긴다. 0.1초 동안 새 목표가 없으면 가던 길을 그만두고 선다. 팔의 관절은 그 순간에 잰 자리에 서고, 집게는 주던 목표를 지켜 물고 있던 것을 놓치지 않는다.

## 앞을 내다보는 정책

정책은 과제 환경에서 배웠다. 거기서는 장면을 본 그 순간에 목표가 모터에 닿는다. 실제 시간으로 도는 팔에서는 장면이 찍히고 목표가 모터로 나갈 때까지 20ms쯤 걸리고, 그사이에도 팔은 앞의 목표를 따라 움직인다. 찍힌 순간의 팔을 보고 판단하면 손이 블록에 너무 빨리 다가가 밀어 버린다.

그래서 추론 노드는 **새 목표가 모터에 닿을 때의 팔**을 셈해서 정책에 준다. 어디로 가라고 했는지는 이미 알고 있으므로 셈할 수 있다.

```text
      장면이 찍힘       가장 새로 잰 팔      추론         새 목표가 모터에 닿음
───────────●───────────────────●───────────────●──────────────────●────────────> 시간
           │                   └── 팔의 모형으로 앞으로 굴린다 ──>│
           └──> 그림은 찍힌 때의 것             팔은 이때의 것 <──┘
                        └────────────> 정책 <────────────┘
```

| 차례 | 하는 일 |
|---|---|
| 1 | 가장 새로 온 팔의 보고에서 각도, 속도, 지금의 목표를 읽는다 |
| 2 | 보냈지만 제어기가 아직 받지 않은 목표를 모은다. 보고에 적힌 번호(sequence)로 가린다 |
| 3 | 팔의 모형(MuJoCo)을 그 목표대로, 새 목표가 닿을 시각까지 굴린다. 제어기처럼 한 주기에 옮기는 폭도 지킨다 |
| 4 | 그때의 팔을 그림과 함께 정책에 준다 |

새 목표가 닿을 시각은 앞선 목표 30개가 걸린 시간의 가운데값으로 짐작한다. 정책을 다시 배우지 않아도 된다. 그림은 옛것 그대로여서, 블록이 스스로 움직이거나 지연이 길면 다 메우지 못한다.

끄려면 launch에 `looks_ahead:=false`를 준다. 모터의 세기가 로봇 파일과 다른 팔에는 `motors:=<모터의 값을 적은 파일>`을 준다. 그 팔의 기록에서 값을 찾는 방법은 [결정 기록 0015](../../docs/decisions/0015-motors-of-the-simulated-arm-come-from-the-real-records.md)에 있다.

## 고장과 되살아남

멈추는 일은 모터에 가까운 쪽이 저마다 스스로 하고, 되살리는 일은 감독 한 곳에서 하고, 다시 하는 일은 행동 트리가 정한다. 까닭은 [결정 기록 0025](../../docs/decisions/0025-the-arm-stops-by-itself-and-a-supervisor-heals-it.md)에 있다.

| 고장 | 알아채는 법 | 팔이 서는 법 | 되살리는 법 |
|---|---|---|---|
| 정책이 갑자기 죽는다 | 감독: 0.3초 동안 새 목표가 없다 | 제어기: 목표가 0.1초 끊겼다 | 감시자가 다시 켜고, 감독이 정책을 읽힌다 |
| 정책이 굳는다 | 감시자: 2초 동안 소식이 없다 | 위와 같다 | 감시자가 죽이고 다시 켠다 |
| 위쪽 카메라가 끊긴다 | 추론 노드: 60ms 안의 그림이 없다 | 추론 노드가 서라고 한다 | 그림이 다시 0.5초 이어지면 준비된 것이다 |
| 손목 카메라가 끊긴다 | 감독: 0.2초 동안 그림이 없다 | 제어기: 목표가 0.1초 끊겼다 | 위와 같다 |
| 모터 하나가 조용하다 | 드라이버: 다섯 주기(0.05초)를 넘게 답이 없다 | 드라이버가 포트를 닫는다. 모터는 마지막 목표를 지킨다 | 감독이 포트를 다시 열고, 힘을 주고, 제어기를 켠다 |
| 케이블이 빠진다 | 드라이버: 포트가 없어졌다 | 위와 같다 | 위와 같다. 꽂힐 때까지 60초를 기다린다 |
| 모터가 뜨겁다 | 감독: 60도를 넘었다 | 감독이 서라고 한다 | 55도 아래로 식으면 준비된 것이다 |

### 감독의 상태

상태는 다섯이고 바뀌는 길은 [`state_machine.hpp`](so101_supervisor/include/so101_supervisor/state_machine.hpp)의 표에 적은 열셋뿐이다. 되살아난 뒤에는 `RUNNING`이 아니라 `READY`로 간다. 저절로 다시 움직이지 않는다.

```mermaid
stateDiagram-v2
  [*] --> STARTING
  STARTING --> READY: 모두 0.5초 멀쩡하다
  READY --> RUNNING: 정책에게 맡겨라
  RUNNING --> READY: 쉬게 해라
  READY --> RECOVERING: 고장
  RUNNING --> RECOVERING: 고장
  RECOVERING --> READY: 모두 0.5초 멀쩡하다
  STARTING --> STOPPED: 켜지 못했다, stop
  READY --> STOPPED: stop
  RUNNING --> STOPPED: stop
  RECOVERING --> STOPPED: 되살리지 못했다, stop
  STOPPED --> STARTING: reset
```

고장마다 순서를 적지 않는다. 보이는 모습과 있어야 할 모습의 차이를 줄이는 다음 일을 하나씩 고른다([`plan_of_the_recovery.cpp`](so101_supervisor/source/plan_of_the_recovery.cpp)). 되살리는 일이 세 번 이어서 되지 않거나, 90초가 지나거나, 1분에 다섯 번보다 많이 고장 나면 `STOPPED`로 가서 사람을 기다린다. 한계 값은 모두 [`supervisor.yaml`](so101_bringup/config/supervisor.yaml)에 있다.

### 일의 차례

```mermaid
flowchart TD
  root["Sequence: 차례로 모두"] --> ready1["GetReady"]
  root --> put["PutANewBlock"]
  root --> retry["RetryUntilSuccessful: 세 번까지"]
  retry --> try["Sequence: 차례로 모두"]
  try --> ready2["GetReady"]
  try --> either["Fallback: 하나라도 되면"]
  either --> inside["BlockIsInTheBox"]
  either --> drive["PolicyPutsTheBlockIntoTheBox"]
  getready["GetReady"] --> retry2["RetryUntilSuccessful: 세 번까지"]
  retry2 --> order["Sequence: 차례로 모두"]
  order --> well["SystemIsReady"]
  order --> move["MoveToTheStartPose"]
```

고장을 다루는 가지는 없다. 고장이 나면 맡긴 잎이 '안 되었다'고 하고, `GetReady`가 되살아날 때까지 기다린다. 물고 있던 블록은 놓지 않고 옮겨, 정책이 배운 자리의 한가운데에 내려놓은 뒤 다시 한다. 배운 자리에서 벗어난 블록은 정책이 세 번 해도 집지 못하는 것이 있기 때문이다. 팔이 상자에 걸리면 관절 하나를 조금씩 움직여 빼낸다.

## 기록과 재생

팔이 도는 동안의 메시지를 MCAP 하나로 남긴다. 추론 노드는 판단마다 어느 그림과 어느 보고를 보았는지를 적는다(`DecisionOfThePolicy`). 메시지가 도착하는 차례는 돌릴 때마다 달라, 이것이 없으면 같은 판단을 다시 할 수 없다.

```bash
recording=<기록의 폴더>
bash teleop_eval/ros2/run.sh ros2 run so101_nodes check_the_recording.py --recording "$recording"
bash teleop_eval/ros2/run.sh ros2 run so101_nodes replay_the_decisions.py --recording "$recording" --policy "$policy"
```

첫 줄은 기록이 온전한지, 제어기가 제 규칙을 지켰는지 본다. 둘째 줄은 그때 본 것을 그대로 보여 주며 정책이 다시 판단하게 하고, 그때의 목표와 견준다. CI는 저장소에 넣어 둔 기록 하나([`../baseline_of_the_running_arm/`](../baseline_of_the_running_arm))로 PR마다 둘 다 한다.

## 카메라의 지연

USB 카메라의 드라이버가 찍힌 때가 아니라 도착한 때를 시각으로 적으면, 그림과 짝지은 관절의 각도가 틀린다. 그 지연을 기록에서 찾는다. 이웃한 두 그림이 바뀐 양과 그동안 관절이 움직인 양을 견주며 시각을 밀어 보고, 가장 잘 맞는 만큼을 지연으로 본다. 무늬판 같은 것이 들지 않고, 정책이 블록을 집는 기록 10초면 된다.

```bash
bash teleop_eval/ros2/run.sh ros2 run so101_nodes find_the_delays_of_the_cameras.py --recording "$recording" --settings found.yaml
```

찾은 값은 launch에 `delays_of_the_cameras:="$PWD/found.yaml"`로 준다. 시뮬레이션의 카메라를 그렇게 늦추려면 `simulated_cameras:="$PWD/teleop_eval/ros2/so101_bringup/config/usb_cameras.yaml"`을 준다.

## 설치

ROS 2 Jazzy와 빌드 도구를 `~/.so101_ros2` 한 폴더에 설치한다. `sudo`가 필요 없고 시스템의 Python과 섞이지 않는다. 받는 양은 약 1GB, 설치한 크기는 약 4.7GB다. 지울 때는 그 폴더를 지운다. x86_64 리눅스(WSL2 포함)에서 된다.

```bash
bash teleop_eval/ros2/set_up.sh
bash reinforcement_learning/fetch_so101_model.sh
bash teleop_eval/ros2/build.sh
```

판은 [`environment/linux-64.lock`](environment/linux-64.lock)에 해시까지 적혀 있다. 무엇을 왜 설치하는지는 [`environment/wanted_packages.yml`](environment/wanted_packages.yml)에 있다. 메시지는 기본(Fast DDS) 대신 CycloneDDS로 나른다. 까닭은 [결정 기록 0024](../../docs/decisions/0024-cyclonedds-carries-the-messages.md)에 있다.

제어하는 스레드는 실시간 순위(SCHED_FIFO 50)를 쓴다. 권한이 없으면 경고를 내고 보통 순위로 돈다. 지금 터미널에만 권한을 주려면 먼저 아래를 돌린다.

```bash
sudo prlimit --rtprio=90 --pid $$
```

## 돌리기

터미널 하나에서 모두 켠다. 감독이 부분을 하나씩 켜고 정책을 읽힌 뒤 `준비됨`이라고 알린다.

```bash
policy="$PWD/results/2026-12-29/pick_student/students/both_seed_1/student.pt"
bash teleop_eval/ros2/run.sh ros2 launch so101_bringup arm.launch.py policy:="$policy"
```

다른 터미널에서 행동 트리로 블록 다섯 개를 하나씩 상자에 넣는다.

```bash
bash teleop_eval/ros2/run.sh python teleop_eval/places_for_the_blocks.py --blocks 5 --table /tmp/places.csv
bash teleop_eval/ros2/run.sh ros2 run so101_task put_the_blocks_into_the_box --ros-args -p blocks:=5 -p places:=/tmp/places.csv -p table:=/tmp/blocks.csv
```

손으로 하려면 감독에게 부탁한다. 차례로 맡기기, 멈추기, 멈춘 것을 풀기다.

```bash
bash teleop_eval/ros2/run.sh ros2 service call /supervisor_of_the_arm/let_the_policy_drive std_srvs/srv/SetBool "{data: true}"
bash teleop_eval/ros2/run.sh ros2 service call /supervisor_of_the_arm/stop std_srvs/srv/Trigger
bash teleop_eval/ros2/run.sh ros2 service call /supervisor_of_the_arm/reset std_srvs/srv/Trigger
```

## 재기

아래의 스크립트들은 모두 켜고, 기록하며 재고, 모두 끈다. 그동안 무거운 일을 함께 돌리지 않는다.

```bash
policy=results/2026-12-29/pick_student/students/both_seed_1/student.pt
usb="$PWD/teleop_eval/ros2/so101_bringup/config/usb_cameras.yaml"
# 다섯 자리에서 10번씩 집고, 목표를 40번 끊어 멈추는 시간을 잰다. 지연을 모르는 정책과 앞을 내다보는 정책
bash teleop_eval/ros2/measure_the_running_arm.sh outputs/ros2_arm/before "$policy" 10 looks_ahead:=false
SO101_RECORDS_PICTURES=true bash teleop_eval/ros2/measure_the_running_arm.sh outputs/ros2_arm/after "$policy" 10
# 일곱 가지 고장을 10번씩 내고, 멈춘 때와 되살아난 때를 잰다
bash teleop_eval/ros2/try_the_faults.sh outputs/ros2_arm/faults "$policy" 10
# 행동 트리로 블록 28개를 넣는다. 두 블록에 한 번씩 첫 시도의 도중에 고장을 낸다
SO101_BREAKS_SOMETHING=true bash teleop_eval/ros2/put_the_blocks_into_the_box.sh outputs/ros2_arm/task_with_faults "$policy" 28
# 지연을 모르는 정책과 USB 같은 카메라로 15개를 넣는다
bash teleop_eval/ros2/put_the_blocks_into_the_box.sh outputs/ros2_arm/task_of_the_weaker_policy "$policy" 15 looks_ahead:=false simulated_cameras:="$usb"
```

지연만 바꿔 가며 견줄 때는 ROS 없이 과제 환경에 지연을 넣는다. 물리와 판정이 같고 지연만 다르므로, 성공률이 달라진 까닭이 지연인지 가릴 수 있다. 코어 12개에서 10분쯤 걸린다.

```bash
MUJOCO_GL=egl bash teleop_eval/ros2/run.sh python teleop_eval/measure_the_delay_the_policy_bears.py --policy "$policy" --folder outputs/ros2_arm/delays --trials-on-each-place 60
```

기록에서 움직임을 꺼내고, 그림과 영상을 만든다. 그림과 영상은 저장소의 가상 환경으로 만든다.

```bash
for name in before after; do
  bash teleop_eval/ros2/run.sh ros2 run so101_nodes take_the_motion_out.py --recording outputs/ros2_arm/$name/recording --trial 16 --output outputs/ros2_arm/$name/motion_16.npz
done
for block in 2 12 14; do
  bash teleop_eval/ros2/run.sh ros2 run so101_nodes take_the_task_out.py --recording outputs/ros2_arm/task_with_faults/recording --block $block --output outputs/ros2_arm/task_with_faults/block_$block.npz
done
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
python teleop_eval/draw_the_running_arm.py --delays outputs/ros2_arm/delays --before outputs/ros2_arm/before --after outputs/ros2_arm/after --trial 16 --folder outputs/ros2_arm
python teleop_eval/make_the_video_of_the_running_arm.py --before outputs/ros2_arm/before --after outputs/ros2_arm/after --trial 16 --output outputs/ros2_arm/before_and_after.mp4
python teleop_eval/make_the_video_of_the_recovery.py --task outputs/ros2_arm/task_with_faults --blocks 2 12 14 --faults outputs/ros2_arm/faults/faults.csv --output outputs/ros2_arm/recovery.mp4
```

### 기록을 영상으로

위의 영상들은 기록에 남은 자세를 다시 그린 것이다. 기록에서 한 도막을 파일 하나로 꺼내고(`take_a_part_out.py`), 그 파일로 그린다. 꺼내는 일은 ROS 2에서, 그리는 일은 저장소의 가상 환경에서 한다. 카메라의 그림이 들어가는 영상은 그림까지 남긴 기록(`SO101_RECORDS_PICTURES=true`, `record_every_state.sh`)이 있어야 한다.

```bash
take="bash teleop_eval/ros2/run.sh ros2 run so101_nodes take_a_part_out.py"
again="bash teleop_eval/ros2/run.sh ros2 run so101_nodes replay_the_decisions.py"
students=results/2026-12-29/pick_student/students
every=outputs/ros2_arm/every_state
# 다섯 상태를 모두 지나게 하며 기록한다. 노드와 메시지, 정책이 보는 것, 다섯 상태의 영상에 쓴다
bash teleop_eval/ros2/record_every_state.sh "$every" "$policy"
$take --recording "$every/recording" --from-second 0 --to-second 100 --output "$every/states.npz"
$take --recording "$every/recording" --from-second 9 --to-second 27 --output "$every/nodes.npz"
$take --recording "$every/recording" --from-second 4.2 --to-second 8.6 --output "$every/eyes.npz"
python teleop_eval/make_the_video_of_the_system.py --part "$every/states.npz" --panel states --output "$every/every_state_of_the_system.mp4"
python teleop_eval/make_the_video_of_the_system.py --part "$every/nodes.npz" --panel nodes --output "$every/nodes_and_messages.mp4"
python teleop_eval/make_the_video_of_the_system.py --part "$every/eyes.npz" --panel eyes --times-slower 2 --output "$every/what_the_policy_sees.mp4"
# 같은 정책과 다른 정책으로 판단을 다시 해 견준다
$again --recording "$every/recording" --policy "$students/both_seed_1/student.pt" --table "$every/same.csv"
$again --recording "$every/recording" --policy "$students/both_seed_2/student.pt" --with-another-policy --table "$every/another.csv"
$take --recording "$every/recording" --from-second 4.5 --to-second 7.45 --output "$every/replay.npz"
python teleop_eval/make_the_video_of_the_replay.py --part "$every/replay.npz" --same "$every/same.csv" --another "$every/another.csv" --output "$every/decisions_made_again.mp4"
# 고장 하나. 번호는 faults.csv의 첫 열이다
$take --recording outputs/ros2_arm/faults/recording --faults outputs/ros2_arm/faults/faults.csv --number 15 --output outputs/ros2_arm/policy_dies.npz
python teleop_eval/make_the_video_of_a_fault.py --part outputs/ros2_arm/policy_dies.npz --faults outputs/ros2_arm/faults/faults.csv --number 15 --output outputs/ros2_arm/policy_dies.mp4
# 블록 하나의 일을 나무와 함께
$take --recording outputs/ros2_arm/task_with_faults/recording --block 2 --output outputs/ros2_arm/part_of_block_2.npz
python teleop_eval/make_the_video_of_the_system.py --part outputs/ros2_arm/part_of_block_2.npz --panel tree --output outputs/ros2_arm/tree_after_a_fault.mp4
# 드라이버와 모터 사이를 지나는 바이트를 적으며 돌린다. 모터 하나를 1초 조용하게 한다
bash teleop_eval/ros2/record_the_bytes_of_the_motors.sh outputs/ros2_arm/bytes "$policy"
$take --recording outputs/ros2_arm/bytes/recording --from-second 0 --to-second 60 --output outputs/ros2_arm/bytes/part.npz
python teleop_eval/make_the_video_of_the_bytes.py --bytes outputs/ros2_arm/bytes/bytes.npz --part outputs/ros2_arm/bytes/part.npz --output outputs/ros2_arm/bytes_of_the_motors.mp4
```

## 결과

원문은 [`results/2026-12-30/arm_on_ros2/`](../../results/2026-12-30/arm_on_ros2/)에 있다. 시뮬레이션의 팔로, 데스크톱(WSL2, CPU 코어 12개)과 다른 PC(CPU 코어 2개, GPU 없음)에서 쟀다. 기준은 재기 전에 정했다([0023](../../docs/decisions/0023-arm-on-ros2-control.md), [0025](../../docs/decisions/0025-the-arm-stops-by-itself-and-a-supervisor-heals-it.md)).

### 지연을 셈에 넣기 전과 뒤

ROS 없이 과제 환경에 지연만 넣고, 한 칸에 300번씩 돌렸다(데스크톱). 앞은 상자에 넣은 비율, 뒤는 넣은 시도에 걸린 시간의 평균이다.

| 지연 | 0ms | 10ms | 20ms | 30ms | 40ms | 60ms |
|---|---|---|---|---|---|---|
| 찍힌 순간의 팔을 본다 | 97.0%, 2.8초 | 91.0%, 3.0초 | 85.3%, 3.3초 | 68.3%, 4.0초 | 99.0%, 4.6초 | 87.7%, 5.1초 |
| 앞을 내다본다 | 97.0%, 2.8초 | 95.0%, 2.9초 | 97.3%, 3.0초 | 96.3%, 3.1초 | 90.7%, 3.2초 | 77.0%, 4.4초 |

찍힌 순간의 팔을 보는 정책이 40ms에서 다시 오른 것은 좋아져서가 아니라 느려져서다. 정책은 지금의 목표에 조금씩 더해 새 목표를 낸다. 지연이 한 장면의 간격(33.3ms)을 넘으면 앞에 보낸 목표가 아직 닿지 않아 옛 목표에 더하고, 팔의 속도가 반으로 준다. 천천히 다가가니 블록을 밀지 않는다.

![지연에 따른 성공률과 걸린 시간: 앞을 내다보면 덜 떨어진다](../../results/2026-12-30/arm_on_ros2/success_by_delay.png)

ROS 2로 실제 시간에 돌린 팔이다. 블록 자리 다섯 곳에서 10번씩 했다.

| 재는 것 | 기준 | 데스크톱: 찍힌 순간의 팔 | 데스크톱: 앞을 내다봄 | 다른 PC: 찍힌 순간의 팔 | 다른 PC: 앞을 내다봄 |
|---|---|---|---|---|---|
| 상자에 넣은 시도 | 85% 이상 | **42/50(84%)(지키지 못함)** | 49/50(98%) | 46/50(92%) | 48/50(96%) |
| 가장 낮은 자리 | 70% 이상 | **30%(지키지 못함)** | 90% | **60%(지키지 못함)** | 80% |
| 장면이 찍힌 때부터 목표가 모터로 나갈 때까지, 가운데 / 99% | 99%가 33.3ms 이하 | 12.3 / 19.0ms | 14.4 / 18.3ms | 17.8 / 24.8ms | 18.5 / 26.3ms |
| 12ms를 넘은 제어 주기 | 0.1% 이하 | **0.12%, 가장 긴 것 54.6ms(지키지 못함)** | **0.15%, 가장 긴 것 13.5ms(지키지 못함)** | **1.11%, 가장 긴 것 24.4ms(지키지 못함)** | **0.47%, 가장 긴 것 14.7ms(지키지 못함)** |
| 목표가 끊긴 뒤 멈추기까지, 40번 가운데 가장 긴 것 | 150ms 이하 | 121ms | 121ms | 121ms | 121ms |

늦은 주기는 두 PC 모두 기준을 넘었다. 일이 밀린 것이 아니라 제어하는 스레드가 늦게 깨어난 것이다. 데스크톱에서 움직임을 꺼내 둔 시도 여섯 개를 보면, 12\~15ms였던 주기 10개는 모두 그다음 주기가 그만큼 짧아 둘을 더하면 19.9\~20.1ms다. 데스크톱의 리눅스는 윈도우 안의 가상 머신(WSL2)이고, 늦게 깨어난 때는 0.53초의 박자를 따른다(40초짜리 시도 세 개에서 11ms를 넘은 23번 가운데 20번). 그런 박자로 도는 노드는 없고 다른 PC의 기록에도 그 박자가 없다. 바깥에서 온 것으로 보이지만 아직 가려내지 않았다. 늦은 주기에도 모터는 앞의 목표를 지키고, 앞을 내다보는 정책의 성공률과 장면에서 모터까지의 시간은 기준을 지켰다.

영상: [지연을 셈에 넣기 전과 뒤](../../results/2026-12-30/arm_on_ros2/videos/before_and_after.mp4)

### 고장이 난 뒤

일곱 가지 고장을 10번씩 냈다. 고장을 낸 때부터 잰 시간이고, 앞은 가운데값, 뒤는 가장 긴 것이다(데스크톱).

| 고장 | 명령이 멈춤(ms) | 팔이 멈춤(ms) | 손끝이 더 감(mm) | 감독이 알아챔(ms) | 다시 준비됨(초) |
|---|---|---|---|---|---|
| 정책이 갑자기 죽음 | 96 / 110 | 107 / 152 | 4.4 / 21.7 | 396 / 411 | 3.2 / 3.3 |
| 정책이 굳음 | 98 / 111 | 113 / 159 | 7.0 / 20.4 | 398 / 421 | 4.6 / 5.2 |
| 위쪽 카메라가 1초 끊김 | 58 / 75 | 124 / 157 | 12.8 / 18.8 | 197 / 206 | 1.5 / 1.6 |
| 손목 카메라가 1초 끊김 | 95 / 119 | 97 / 160 | 5.0 / 17.7 | 192 / 215 | 1.5 / 1.6 |
| 모터 하나가 1초 조용함 | 52 / 55 | 158 / 184 | 13.0 / 26.1 | 168 / 172 | 1.8 / 1.9 |
| 케이블이 2초 빠짐 | 0 / 0 | 93 / 131 | 5.0 / 11.3 | 111 / 120 | 2.7 / 2.8 |
| 모터가 2초 뜨거움 | 40 / 52 | 87 / 180 | 5.1 / 13.5 | 31 / 42 | 2.5 / 2.6 |

![고장마다 명령이 멈춘 때, 팔이 멈춘 때, 감독이 알아챈 때, 다시 준비된 때](../../results/2026-12-30/arm_on_ros2/times_after_a_fault.png)

행동 트리로 블록 28개를 넣으며 14개에서 첫 시도의 도중에 고장을 냈다. 세 번까지 다시 한다(데스크톱).

| | 블록 | 넣음 | 한 번에 | 다시 해서 | 넣은 블록에 걸린 시간의 가운데값 |
|---|---|---|---|---|---|
| 고장이 없던 블록 | 14개 | 14개 | 14개 | 0개 | 6.5초 |
| 첫 시도의 도중에 고장이 난 블록 | 14개 | 14개 | 3개 | 11개 | 14.5초 |
| 지연을 모르는 정책, USB처럼 늦게 오는 카메라 | 15개 | 12개 | 12개 | 0개 | 6.8초 |

| 재는 것(가장 긴 것) | 기준 | 데스크톱 | 다른 PC |
|---|---|---|---|
| 고장 뒤 모터에 보내는 목표가 멈추기까지 | 모두 150ms 이하 | 119ms | 115ms |
| 팔이 실제로 멈추기까지 | 모두 250ms 이하 | 184ms | 191ms |
| 저절로 되살아남 | 모두 | 70/70 | 70/70 |
| 블록 28개 가운데 상자에 넣은 것 | 95% 이상 | 28/28 | 28/28 |

영상: [고장이 나도 블록을 끝까지 넣기](../../results/2026-12-30/arm_on_ros2/videos/recovery.mp4)

### 기록, 카메라의 지연, 미들웨어

- 카메라의 그림까지 기록한 50번의 시도에서, 정책의 판단 5,590개를 다시 하니 모두 그때와 똑같았다(차이 0).
- 카메라의 그림을 세 가지로 늦추고, 그 시간을 기록에서 찾았다. 실제로 늦춘 시간과 찾은 지연의 차이는 가장 클 때 2.1ms다(데스크톱).

| | 위쪽: 늦춘 시간 | 찾은 지연 | 손목: 늦춘 시간 | 찾은 지연 |
|---|---|---|---|---|
| 1 | 40.3ms | 42.3ms | 25.3ms | 25.0ms |
| 2 | 33.3ms | 33.6ms | 60.4ms | 58.3ms |
| 3 | 55.4ms | 57.1ms | 15.3ms | 15.6ms |

- 노드가 죽고 새로 켜지는 동안, 그림을 내는 일이 한 장면의 시간(33ms)보다 오래 선 것이다.

| 미들웨어 | 데스크톱 | 다른 PC |
|---|---|---|
| Fast DDS(ROS 2의 기본) | 한 번 멈춘 뒤 돌아오지 않았다. 17시간 15분 뒤에 껐고, 그때도 보내는 스레드는 잠금(futex)을 기다리고 있었다 | 16,149번 가운데 2번(가장 긴 것 331ms) |
| CycloneDDS | 13,500번 가운데 0번(가장 긴 것 24ms) | 16,200번 가운데 0번(가장 긴 것 18ms) |

![그림 한 장을 내는 데 걸린 시간: 미들웨어 둘, 다른 PC](../../results/2026-12-30/arm_on_ros2/time_to_publish.png)

## 안 된 것과 고친 것

| 있었던 일 | 까닭 | 고친 것 |
|---|---|---|
| 밀린 장면을 보고 낸 목표가 검사를 지나갔다 | 목표의 나이를 계산한 시각으로 쟀다 | 본 장면이 찍힌 시각으로 잰다 |
| 정책이 죽고 켜지는 동안 멀쩡한 시뮬레이션이 1.3초까지 멈췄다 | Fast DDS가 받는 쪽의 공유 메모리 포트를 열며 기다렸다. gdb로 멈춘 자리를 찾았다 | CycloneDDS로 바꿨다(0024) |
| 미들웨어를 재는 프로그램이 데스크톱에서 17시간 동안 끝나지 않았다 | Fast DDS의 `publish()`가 끝내 돌아오지 않았다. 재는 일과 시간을 보는 일이 한 프로세스에 있어서, 멈추면 시간도 보지 못했다 | 재는 노드를 따로 띄우고 밖에서 지켜본다. 30초 동안 표에 새 줄이 없으면 끄고, 기다린 시간을 표에 적는다 |
| 고장이 난 블록 12개 가운데 3개를 세 번 모두 집지 못했다 | 고장 난 자리에서 놓아, 블록이 정책이 배운 자리의 밖에 떨어졌다 | 물고 있던 블록을 배운 자리로 옮겨 내려놓는다 |
| 케이블이 빠졌다 꽂히면 물고 있던 블록이 떨어졌다 | 드라이버가 다시 켜지며 잰 자리를 목표로 주어 무는 힘이 없어졌다 | 힘이 들어가 있던 모터는 지키던 목표를 읽어 잇는다 |
| 데스크톱에서만, 모터가 답하지 않아 닫은 포트를 다시 열지 못했다(EBUSY) | 포트를 혼자 쓰겠다는 표시(TIOCEXCL)는 다른 쪽이 그 포트를 열어 두고 있으면 닫아도 남는다. 관리자는 이 막힘에 걸리지 않아, 관리자로 돌린 시험에서는 드러나지 않았다 | 닫기 전에 표시를 지운다. 시험은 열리는지와 함께 표시도 본다 |
| 멈추라고 한 팔이 0.7초 동안 움직였다 | 블록을 누르고 있던 팔이, 보내던 목표에 서면서 계속 눌렀다 | 잰 자리에 선다 |
| 실패한 뒤 팔이 상자에 걸려 돌아가지 못했다 | 벌린 집게가 상자의 모서리를 감싼 채 끼었다 | 관절 하나를 조금씩 움직여 미는 방향을 바꾼다 |

## 한계

- 실제 팔에서는 아직 돌리지 않았다. 고장도 시뮬레이션이 낸 것이다.
- 첫 시도가 블록을 정책이 배운 자리의 밖으로 밀어 버리면, 다시 해도 집지 못하는 것이 있다. 블록의 자리를 카메라로 찾아 계획한 경로로 옮기는 일이 다음에 온다.
- 블록이 상자에 들어갔는지는 시뮬레이션이 알려 준다.
- 감독 자신을 지켜보는 쪽은 아직 없다.

## 검사

CI의 작업 `ros2`가 PR마다 같은 다섯 단계를 돌린다.

```bash
bash tools/check_the_ros2_code.sh
```

| 단계 | 보는 것 |
|---|---|
| `build` | 경고를 모두 오류로 본 빌드 |
| `static-checks` | clang-tidy |
| `tests` | 제어기와 감독의 판단, 행동 트리, 드라이버(googletest), 가짜 모터와 실제 시간으로 도는 세계(pytest) |
| `recording` | 저장소의 기록을 검사하고, 정책의 판단을 다시 해 그때와 견준다 |
| `arm` | 모두 켜고 행동 트리로 블록 셋을 넣는다. 정책을 죽이고 케이블을 빼도 되살아나는지 본다(launch_testing) |

모터 버스는 ROS 없이 빌드하므로 `tools/check_the_cpp_code.sh`가 본다(ASan과 UBSan, TSan 포함).
