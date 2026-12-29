# teleop_eval: 조종과 수집, 리타겟팅

이 폴더에는 두 가지 일이 있다. 모두 MuJoCo 시뮬레이션이고, 실제 로봇으로는 아직 돌리지 않았다.

| 일 | 하는 것 |
|---|---|
| [키보드 조종](#키보드-조종) | 시뮬레이션의 SO-101을 키보드로 움직여 시범을 모으고, 남긴 기록을 검사하고, 다시 돌려 같은지 본다 |
| [모션 리타겟팅](#모션-리타겟팅) | SO-101의 손이 간 길을 ALLEX 모델의 오른팔이 따라가게 한다 |

## 키보드 조종

과제 환경(블록을 집어 상자에 넣기. `reinforcement_learning/so101_table_environment.py`)의 팔을 키보드로 조종하는 창이다. 시도마다 기록을 남기고, 기록을 검사하고, 남긴 행동을 다시 돌려 같은 결과가 나오는지 본다.

**사람이 조종한 기록은 아직 없다.** 아래의 결과는 정해 둔 동작대로 키를 누르는 조종자와, 길잡이를 따르는 사람의 모형이 낸 것이다. 둘 다 사람이 조종할 때와 같은 코드(키 → 손의 명령 → 관절 목표 → 환경의 한 스텝 → 기록)를 지난다.

![길잡이를 켠 조종 창의 네 장면: 블록 위로 가기, 그리퍼 닫기, 상자 위로 가기, 성공](../results/2026-12-26/keyboard_teleop/on_another_pc/guide_in_the_window_moments.png)

영상: [키보드 조종의 창과 길잡이](../results/2026-12-26/keyboard_teleop/on_another_pc/guide_in_the_window.mp4), [남긴 기록만으로 다시 그린 시도](../results/2026-12-26/keyboard_teleop/on_another_pc/recorded_attempts_explained.mp4)

### 방법

한 스텝(1/30초)에 아래의 순서를 한 번 지난다.

1. 누르고 있는 키들을 손의 명령 하나로 바꾼다(`hand_command_from_keys.py`). 명령은 방향만 담는다(앞뒤, 좌우, 위아래, 돌리기, 그리퍼. 값은 -1, 0, 1).
2. 명령만큼 손의 목표를 옮기고, 그 자리에 맞는 관절 여섯 개의 목표 각도를 역기구학으로 찾는다(`so101_hand_follower.py`). 키를 누르고 있는 동안 손의 목표는 1초에 8cm, 한 스텝에 2.67mm 간다.
3. 목표 각도를 과제 환경의 행동으로 옮겨 한 스텝을 계산하고, 그 스텝의 값을 기록에 더한다(`teleoperation_of_the_table_task.py`).
4. 시도가 끝나면 파일과 표에 남기고 다음 자리를 정한다(`session_of_attempts.py`). 블록 자리는 다섯 곳이고, 성공해야 다음 자리로 넘어간다.

조종 장비를 바꿀 때는 1번과 2번만 바뀐다. 리더 팔을 붙이면 "리더 팔의 관절 각도를 읽어 목표 각도로 준다"가 되고, 3번부터는 그대로다. 명령과 기록을 이렇게 나눈 까닭은 [`docs/decisions/0012-teleoperation-record-and-hand-command.md`](../docs/decisions/0012-teleoperation-record-and-hand-command.md)에 있다.

| 키 | 하는 일 |
|---|---|
| 화살표 ↑ ↓ ← → | 손을 앞, 뒤, 왼쪽, 오른쪽으로 |
| W, S | 손을 위, 아래로 |
| A, D | 그리퍼를 시계 반대 방향, 시계 방향으로 돌리기 |
| Space | 그리퍼 열기. 한 번 더 누르면 닫기 |
| Enter, Backspace, Esc | 연습을 끝내고 모으기 시작, 이 시도를 버리고 다시, 끝내기 |

Shift와 Ctrl은 쓰지 않는다. Windows는 Shift를 다섯 번 이어 누르면 고정 키를 켜는 창을 띄우는데, 높이를 조금씩 맞출 때 그렇게 누르게 된다.

한 시도는 처음 키를 누른 때부터 40초다. 블록이 상자 안에 1초 동안 있으면 성공으로 끝난다(과제 환경의 자동 판정 그대로다).

### 길잡이

키보드로 손을 블록 위에 맞추기는 어렵다. 손의 목표는 한 스텝에 2.67mm씩 가는데, 손이 블록 가운데에서 8mm 어긋나면 집히지 않는 방향이 나온다(아래의 표). 그래서 사람이 조종할 때는 길잡이를 켠다(`guide_of_the_operator.py`. 끄려면 `--no-guide`).

- 알려 주기: 일곱 단계 가운데 지금 단계, 누를 키, 방향마다 남은 거리(cm)를 창의 왼쪽 아래에 찍는다. 손이 갈 자리는 노란 공으로 그리고, 손의 목표가 그 자리의 위 5mm 안에 오면 공과 선이 초록이 된다.
- 마저 맞추기: 어느 방향으로 남은 거리가 1.5cm 안이고 사람이 그 방향의 키를 놓으면, 길잡이가 그 키를 대신 누른다. 앞뒤, 좌우, 높이를 따로 본다.
- 턱의 방향: 사람이 A, D를 누르지 않으면 길잡이가 과제에 맞는 방향(-90도)으로 돌린다.
- 그리퍼를 여닫는 Space는 언제나 사람이 누른다.
- 길잡이가 키를 대신 누른 스텝의 번호는 턱을 돌린 것과 손을 옮긴 것으로 나눠 시도의 기록에 남는다. 사람이 한 것과 길잡이가 한 것을 뒤에 가를 수 있다.
- 키가 60초 동안 오지 않으면 터미널에 알리고, 300초 동안 오지 않으면 세션을 끝낸다(`watch_for_an_absent_operator.py`).

창의 글은 MuJoCo의 글꼴이라 영어다.

### 기록과 검사

시도 하나가 파일 하나다(`attempt_0001.npz`). 성공하지 못한 시도와 도중에 버린 시도도 남긴다. 스텝마다 시뮬레이션 시간, 실제 시간, 손의 명령, 관절의 목표 각도, 행동, 상태(qpos, qvel), 관측, 판정의 세 조건을 남긴다. 카메라의 그림은 남기지 않는다. 상태가 있으면 같은 장면을 다시 그릴 수 있다(`look_at_the_recorded_attempts.py`). 폴더의 `attempts.csv`에는 시도마다 한 줄이 있다.

`check_the_recorded_attempts.py`는 아래 열 가지를 본다. 1\~9번에 걸린 것이 하나라도 있으면 종료 코드 1로 끝난다.

| 번호 | 보는 것 | 잡으려는 것 |
|---|---|---|
| 1 | 표의 줄과 시도 파일이 하나씩 짝이 맞고, 번호가 1부터 빠짐없이 이어진다 | 세션 무결성 |
| 2 | 표에 적힌 자리, 결과, 스텝 수가 파일의 값과 같다 | 세션 무결성 |
| 3 | 시도의 자리가 세션의 규칙대로다(성공해야 다음 자리로 넘어간다) | 세션 무결성 |
| 4 | 스텝마다 남긴 배열들의 길이가 모두 같다 | 프레임 유실 |
| 5 | 숫자에 NaN이나 무한대가 없고, 행동은 -1에서 1 사이, 명령은 -1, 0, 1이다 | 값의 범위 |
| 6 | 시뮬레이션 시간이 스텝마다 1/30초씩 늘었다 | 프레임 유실, 타임스탬프 |
| 7 | 실제 시간이 거꾸로 가지 않았다 | 타임스탬프 |
| 8 | 시작 상태가 그 자리의 시작 상태와 같다 | 세션 무결성 |
| 9 | 결과(성공, 시간 초과, 버림, 도중에 멈춤)가 판정과 맞는다 | 결과의 정합 |
| 10 | 한 스텝에 걸린 실제 시간의 가운데 값, 99번째 백분위, 가장 긴 값과 50ms를 넘은 스텝의 수(통과와 실패로 보지 않고 값을 적는다) | 조종이 실제 시간에 맞게 돌았는지 |

`replay_the_recorded_attempts.py`는 시도마다 환경을 시작 상태에 놓고 남긴 행동을 그대로 준 뒤, 스텝마다의 qpos와 qvel을 남긴 값과 견준다. 차이가 허용 값(기본은 0)을 넘거나 끝난 방식이 다르면 종료 코드 1로 끝난다.

### 결과

화면의 원문과 시도의 기록은 [`results/2026-12-26/keyboard_teleop/`](../results/2026-12-26/keyboard_teleop/)에 있다. 데스크톱(WSL)의 실행은 12월 26일의 것이고, 길잡이를 넣기 전의 코드로 돌렸다. `on_another_pc/`는 그 결과를 받은 뒤에 이 폴더의 코드로 다른 PC(CPU 코어 2개, GPU 없음)에서 돌린 것이다.

| 본 것 | 돌린 곳 | 결과 |
|---|---|---|
| 정해 둔 동작의 조종자, 창 없이 | 데스크톱(WSL) | 다섯 자리 모두 성공. 259, 275, 292, 309, 334스텝(8.6\~11.1초) |
| 같은 조종자, 창에서 | 데스크톱(WSL) | 두 번 모두 성공. 창은 실제 시간의 0.45배로 돌았다 |
| 창 없이 남긴 시도 5개의 검사와 다시 돌리기 | 데스크톱(WSL) | 검사에 걸린 것 0개. 다시 돌린 qpos와 qvel의 차이 0 |
| 데스크톱에서 남긴 시도 7개(창 없이 5개, 창에서 2개)의 검사와 다시 돌리기 | 다른 PC | 검사에 걸린 것 0개. 다시 돌린 qpos와 qvel의 차이 0. PC가 달라도 같은 값이 나왔다 |
| 길잡이를 따르는 사람의 모형, 창에서 | 다른 PC의 가상 화면 | 다섯 자리 모두 성공(8.5\~11.1초). 길잡이가 키를 대신 누른 스텝은 시도마다 턱 돌리기 48개, 손 옮기기 14\~20개. 검사에 걸린 것 0개, 다시 돌린 차이 0 |
| 사람의 조종 | - | 아직 없다 |

집기가 되는 조건은 정해 둔 동작의 조종자가 쓰는 값을 하나씩 바꿔 다섯 자리에서 쟀다(`how_far_off_the_hand_may_be.py`, `try_the_grasps_of_the_scripted_operator.py`. 다른 PC).

| 바꾼 것 | 다섯 자리 가운데 성공한 수 |
|---|---|
| 집을 때 손이 블록 가운데에서 어긋난 거리(여섯 방향) | 5mm까지는 모든 방향에서 5. 8mm에서는 오른쪽으로 어긋나면 1, 뒤 오른쪽으로 어긋나면 0 |
| 집는 높이 | 10\~22mm는 5, 26mm는 4, 30mm는 0 |
| 턱이 맞물리는 방향 | -90도는 5. 0도도 5이지만 1번 자리에서 손목 카메라의 받침이 상자에 37스텝 닿는다. 90도는 4(1번 자리 실패). 180도는 0(wrist_roll의 한계 162.8도) |

길잡이가 "자리의 위에 맞았다"고 보는 5mm는 이 표에서 왔다. 5mm 어긋난 손은 어느 방향에서도 블록을 집었다. 사람이 키를 놓은 뒤에 마저 맞추는 거리 1.5cm는 그 세 배이고, 창의 숫자를 보고 키를 놓을 수 있게 고른 값이다. 창이 실제 시간대로 돌 때 손이 그 폭(양쪽 합쳐 3cm)을 지나는 데 0.375초가 걸린다.

### 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| 역기구학에서 기울기를 맞추는 부분에도 감쇠가 있는 J⁺를 썼다. 똑바로 내려다볼 수 없는 자리에서 손이 목표에 닿지 못하고 남았다 | 감쇠가 없는 것(`numpy.linalg.pinv`)으로 (I - J⁺J)를 만든다. 먼 상자 위에서도 자리의 오차가 0.5mm 안이라는 것을 테스트가 본다 |
| 처음의 동작은 다섯 자리 가운데 1번 자리에서만 실패했다. 손목 카메라의 받침이 상자의 벽에 닿았다 | 턱을 -90도로 돌려 받침이 상자의 반대쪽을 향하게 했다 |
| GPU 없이 그리는 PC에서는 창이 느리다. 데스크톱(WSL)의 창은 CPU로 그려져(llvmpipe) 그림자를 켠 한 장에 284.1ms가 걸렸다 | 창이 시작할 때 그리는 시간을 재서 16ms를 넘으면 그림자를 끈다(데스크톱에서 68.2ms). 그래도 한 스텝(33ms)보다 길어 실제 시간의 0.45배로 돈다. 스텝을 건너뛰지 않으므로 기록은 틀리지 않는다 |
| 손을 블록 위에 맞추기가 어려웠다. 남은 거리와 맞았는지를 알려 주는 것이 없었다 | 길잡이를 넣었다. 넣기 전에 얼마나 정확해야 하는지를 먼저 쟀다 |
| 키가 오지 않아도 창이 끝없이 떠 있었다 | 60초에 알리고 300초에 끝낸다. 사람이 누른 키의 수를 세션의 기록에 남긴다 |
| 테스트가 창의 라이브러리(GLFW, OpenGL)를 불러왔다. CI에는 화면이 없다 | 시도를 이어 돌리는 쪽이 창에 바라는 여섯 가지를 따로 적었다(`what_the_window_shows.py`). 테스트는 창을 대신하는 것을 넣는다 |

### 남은 것

- 사람이 조종한 기록이 없다. 데스크톱(WSL)의 창에서 사람이 누른 키가 듣는지도 아직 확인하지 못했다.
- 데스크톱(WSL)의 창이 CPU로 그려지는 까닭과 GPU로 그리게 하는 방법은 조사하지 않았다. 데스크톱에서 잰 그리는 시간과 0.45배는 다른 학습이 함께 돌고 있던 때의 값이다(실행을 시작할 때 학습의 프로세스 6개, 지난 1분의 부하 5.05).
- 정해 둔 동작의 조종자와 길잡이는 블록의 자리를 안다(자리 번호로 갈 곳을 정한다). 카메라를 보고 움직이는 것이 아니다.
- 리더 팔로 가상 팔을 조종하는 것, 남긴 시도를 LeRobot 데이터셋과 MCAP으로 바꾸는 것, 모은 시범으로 정책을 학습하는 것은 하지 않았다.

### 파일

| 파일 | 하는 일 |
|---|---|
| `hand_command_from_keys.py` | 누르고 있는 키들을 손의 명령으로 바꾼다. 키의 배치가 여기에 있다 |
| `so101_hand_follower.py` | 손의 명령을 관절 여섯 개의 목표 각도로 바꾼다(역기구학, 목표를 옮기는 규칙). 블록 집어 넣기의 강화학습도 중간 상태를 만드는 데 쓴다 |
| `teleoperation_of_the_table_task.py` | 시도 하나를 돌린다: 키 → 명령 → 관절 목표 → 환경의 한 스텝 → 기록 |
| `recorded_attempts.py` | 시도 하나의 기록을 파일로 쓰고 읽는다. 표(`attempts.csv`)도 여기서 다룬다 |
| `session_of_attempts.py` | 시도를 이어서 돌리는 세션: 다음 자리를 정하고, 남기고, 언제 끝낼지를 정한다 |
| `scripted_operator_of_the_table_task.py` | 정해 둔 동작대로 키를 누르는 조종자 |
| `guide_of_the_operator.py` | 길잡이: 누를 키와 남은 거리를 알려 주고, 가까이 오면 마저 맞춘다 |
| `watch_for_an_absent_operator.py` | 키가 오래 오지 않으면 알리고, 더 오래 오지 않으면 끝내게 한다 |
| `camera_of_the_operator.py` | 조종하는 사람의 자리에서 보는 카메라 |
| `what_the_window_shows.py` | 창에 보일 것과, 시도를 이어 돌리는 쪽이 창에 바라는 여섯 가지 |
| `window_of_the_teleoperation.py` | 창: 세 방향의 그림과 글을 그리고, 눌린 키를 이름으로 바꿔 모은다(GLFW) |
| `collection_in_the_window.py` | 창에서 시도를 이어 돌린다(연습, 모으기, 결과 보이기, 끝내기) |
| `teleoperate_the_table_task.py` | 실행하는 파일. 조종자(키보드, 정해 둔 동작)와 창을 쓸지를 고른다 |
| `check_the_recorded_attempts.py` | 남긴 기록을 검사한다(열 가지) |
| `replay_the_recorded_attempts.py` | 남긴 행동을 다시 돌려 같은 결과가 나오는지 본다 |
| `look_at_the_recorded_attempts.py` | 남긴 시도를 영상으로 다시 그린다 |
| `how_far_off_the_hand_may_be.py` | 집는 자리를 일부러 옮겨, 손이 얼마나 어긋나도 집히는지 잰다 |
| `try_the_grasps_of_the_scripted_operator.py` | 턱이 맞물리는 방향과 잡는 높이를 바꿔 다섯 자리에서 돌린다 |
| `person_who_follows_the_guide.py` | 길잡이를 따르는 사람의 모형. 창과 길잡이를 사람 없이 돌려 볼 때 쓴다 |
| `explanation_of_the_guide_in_the_window.py`, `make_the_video_of_the_guide_in_the_window.py` | 길잡이를 켠 창을 스텝마다 읽어 설명이 들어간 영상을 만든다 |
| `explanations_of_the_videos.json` | 이미 만든 영상에 붙일 설명의 목록. `reinforcement_learning/put_an_explanation_on_a_video.py`가 읽는다 |

### 돌리는 법

저장소의 폴더에서, 시뮬레이션의 설치(`pip install -e ".[rl,dev]"`)를 마친 뒤에 한다. 결과는 `outputs/` 아래에 둔다(저장소에 넣지 않는 폴더다).

```bash
bash reinforcement_learning/fetch_so101_model.sh
export PYTHONPATH=reinforcement_learning:teleop_eval

# 창 없이: 정해 둔 동작의 조종자가 다섯 자리를 돌고, 남긴 기록을 검사하고 다시 돌린다
python teleop_eval/teleoperate_the_table_task.py --operator script --output-folder outputs/keyboard_teleop/script --successes 5
python teleop_eval/check_the_recorded_attempts.py --folder outputs/keyboard_teleop/script
python teleop_eval/replay_the_recorded_attempts.py --folder outputs/keyboard_teleop/script

# 창에서 사람이 조종한다(화면이 있어야 한다). 처음은 연습이고 Enter부터 남긴다
python teleop_eval/teleoperate_the_table_task.py --operator keys --output-folder outputs/keyboard_teleop/keys --successes 5

# 남긴 시도를 영상으로 다시 그린다
MUJOCO_GL=egl python teleop_eval/look_at_the_recorded_attempts.py --folder outputs/keyboard_teleop/script --output-folder outputs/keyboard_teleop/look

# 집기가 되는 조건을 잰다
python teleop_eval/how_far_off_the_hand_may_be.py
python teleop_eval/try_the_grasps_of_the_scripted_operator.py

# 길잡이를 켠 창의 영상을 만든다(화면이 없는 PC에서는 가상 화면 위에서)
xvfb-run -a -s '-screen 0 1600x900x24' python teleop_eval/make_the_video_of_the_guide_in_the_window.py --folder outputs/keyboard_teleop/model_of_a_person --output outputs/keyboard_teleop/guide_in_the_window.mp4
```

## 모션 리타겟팅

SO-101의 손이 간 길을 ALLEX 모델의 오른팔이 따라가게 한다.

![왼쪽은 SO-101, 오른쪽은 따라가는 ALLEX의 오른팔](../results/2026-12-27/retargeting/retargeting_moments.png)

영상: [설명이 들어간 영상](../results/2026-12-27/retargeting/retargeting_so101_to_allex_explained.mp4)

### 방법

두 팔은 관절의 수(5개와 7개)도 길이(41.07cm와 73.55cm)도 다르다. 그래서 관절끼리 맞대지 않고 손의 자리를 옮긴다.

1. ALLEX 손의 목표 = ALLEX 어깨 + 1.791 × (SO-101 손 − SO-101 어깨). 1.791은 두 팔의 길이의 비다.
2. 그 목표에 이르는 관절 각도를 감쇠 최소제곱법의 역기구학으로 찾는다. 감쇠는 λ₀² + |e|²로 두어 오차 e가 클수록 커진다(Sugihara, IEEE Transactions on Robotics 27(5), 2011).
3. ALLEX의 팔은 관절이 7개이고 손의 자리는 값이 3개다. 남는 여유로 팔을 몸에서 3cm 이상 밀어낸다.

### 결과

넣은 움직임은 PPO로 학습한 팔 뻗기 정책이 낸 에피소드 20개(7,200스텝)다. 기준은 재기 전에 정했다.

| 재는 것 | 결과 | 기준 | 기준의 근거 |
|---|---|---|---|
| 손끝 추적 오차(스텝의 95%) | 0.040cm | 2.69cm 이하 | 팔 뻗기의 기준 1.5cm × 길이의 비 1.791 |
| 한 스텝의 계산(가장 긴 것) | 5.038ms | 18.8ms 이하 | 제어 주기 33.3ms − 실제 조종 루프가 가장 오래 일한 14.5ms |
| 팔이 몸과 겹친 스텝 | 0개 | 정하지 않음 | 밀어내지 않으면 1,198개(7,200개 가운데) |

계산 시간은 데스크톱에서 다른 학습이 돌지 않을 때 잰 값이다.

![오차, 고치는 횟수, 계산 시간, 몸과의 거리](../results/2026-12-27/retargeting/retargeting_errors_and_times.png)

### 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| 손의 목표만 따르니 아래팔과 팔꿈치가 가슴과 허리를 지나갔다(1,198스텝, 가장 깊은 것 13.26cm) | 남는 관절의 여유로 팔을 몸에서 밀어낸다(0스텝) |
| 충돌 표시를 도형에만 고치니 접촉의 절반이 잡히지 않았다. 오류는 나지 않았다 | 몸체가 따로 들고 있는 값 셋도 함께 다시 계산한다. 테스트가 그 값을 확인한다 |
| 닿지 않는 목표(팔 길이의 1.2배) 200개 가운데 150개에서 팔이 멈추지 않고 움직였다 | 감쇠에 오차의 제곱을 더한다. 밀어내지 않을 때 1개, 밀어낼 때 9개로 줄었다 |
| 팔꿈치와 손목의 점을 자세마다 다시 찾으니 ALLEX의 아래팔이 19.6\~34.6cm로 재어졌다 | 관절이 모두 0인 자세에서 한 번 찾아 몸체에 붙인다. 33.5\~34.6cm다. 남은 차이는 손목의 두 축이 한 점에서 만나지 않아 생긴다 |

### 남은 것

- 손의 방향은 옮기지 않는다. 자리만 옮긴다.
- SO-101의 손이 닿는 범위의 가장자리(자리 1,000개)에서는 기준 안에 든 것이 앞쪽 67%, 뒤쪽 43%다. 200개에서는 팔이 몸과 겹쳤다.
- 닿지 않는 목표에서 멈추지 않는 경우가 200개 가운데 9\~15개 남아 있다.
- 한 스텝에 관절이 움직이는 양에 제한이 없다. 실제 로봇에는 그대로 보낼 수 없다.

### 파일

| 파일 | 하는 일 |
|---|---|
| `fetch_allex_model.sh` | ALLEX의 MuJoCo 모델을 공개 저장소에서 정해 둔 커밋으로 받는다 |
| `arms_of_so101_and_allex.py` | 두 팔의 관절, 네 점(어깨, 팔꿈치, 손목, 손), 길이를 같은 방법으로 잰다 |
| `look_at_the_arms_of_so101_and_allex.py` | 위의 숫자를 찍고, 0인 자세와 손이 닿는 범위의 그림을 저장한다 |
| `inverse_kinematics_of_an_arm.py` | 역기구학과, 팔을 몸에서 밀어내기 |
| `motions_of_the_so101_hand.py` | 넣을 움직임을 만든다(학습한 정책의 손의 자리, 닿는 범위의 가장자리) |
| `retargeting_of_the_hand.py` | 손의 자리를 옮기고 따라가며 스텝마다 잰다 |
| `look_at_the_retargeting_from_so101_to_allex.py` | 위의 것을 모두 돌려 표, 그림, 영상을 저장한다 |

### 돌리는 법

저장소의 폴더에서, 시뮬레이션의 설치(`pip install -e ".[rl,dev]"`)를 마친 뒤에 한다. 두 모델을 함께 그리는 데 메모리가 6GB쯤 든다.

```bash
bash reinforcement_learning/fetch_so101_model.sh
bash teleop_eval/fetch_allex_model.sh
export MUJOCO_GL=egl PYTHONPATH=reinforcement_learning:teleop_eval
python teleop_eval/look_at_the_arms_of_so101_and_allex.py --output-folder output/arms
python teleop_eval/look_at_the_retargeting_from_so101_to_allex.py --policy results/2026-12-24/reach_ppo_and_sac/ppo/seed_1/policy.pt --output-folder output/retargeting
```

ALLEX의 메시 파일은 다시 나눠 줄 수 없다(그 저장소의 `MESHES-LICENSE`). 그래서 모델은 이 저장소에 없고 위의 스크립트로 직접 받는다. 모델이 없으면 ALLEX의 테스트는 건너뛴다. CI도 받지 않으므로 그 테스트는 CI에서 돌지 않는다.
