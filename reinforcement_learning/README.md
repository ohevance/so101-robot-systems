# reinforcement_learning: 시뮬레이션 환경과 강화학습

SO-101과 실제 과제(블록을 집어 상자에 넣기)의 책상을 MuJoCo로 옮긴 장면이다. 그 위에 과제 환경을 만들었다. 블록을 집어 상자에 넣는 한 시도를 실제 평가와 같은 규칙으로 돌리고, 성공을 자동으로 판정한다.

![MuJoCo로 옮긴 SO-101과 책상](../results/2026-12-23/scene_overview.png)

## 파일

| 파일 | 하는 일 |
|---|---|
| `fetch_so101_model.sh` | SO-101의 MuJoCo 모델을 MuJoCo Menagerie에서 정해 둔 커밋으로 받는다 |
| `so101_table_scene.py` | 로봇 파일을 읽고 책상, 조명, 위쪽 카메라, 블록, 상자를 더해 MuJoCo 모델로 만든다 |
| `look_at_the_table_scene.py` | 장면의 숫자를 찍고, 물리 계산의 속도를 재고, 그림 세 장과 영상 하나를 저장한다. MuJoCo의 창도 띄운다 |
| `so101_table_judgment.py` | 블록이 상자 안에 있는지를 조건 세 가지로 판정한다(숫자만 받는 함수) |
| `so101_table_environment.py` | 과제 환경(Gymnasium)이다. 블록을 집어 상자에 넣는 한 시도를 실제 평가와 같은 규칙으로 돌린다 |
| `look_at_the_table_environment.py` | 과제 환경을 돌려 숫자를 찍고, 판정이 아래 띠에 찍힌 영상 하나와 그림 세 장, 표 하나를 저장한다 |

테스트는 `tests/`의 `test_so101_table_scene.py`, `test_so101_table_judgment.py`, `test_so101_table_environment.py`에 있다. MuJoCo나 Gymnasium이 없거나 모델을 받지 않은 곳에서는 건너뛴다.

## 쓰는 법

저장소의 맨 위 폴더에서, 가상 환경을 켠 뒤 실행한다.

```bash
pip install -e ".[rl,dev]"
bash reinforcement_learning/fetch_so101_model.sh
pytest tests/test_so101_table_scene.py tests/test_so101_table_judgment.py tests/test_so101_table_environment.py
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_scene.py --output-folder outputs/table_scene
python reinforcement_learning/look_at_the_table_scene.py --window-seconds 15 --output-folder outputs/table_scene
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_environment.py --output-folder outputs/table_environment
```

- `MUJOCO_GL`은 화면 없이 그리는 방식이다(`egl`, `osmesa`, `glfw`). 데스크톱(WSL2 Ubuntu 24.04)에서는 세 가지가 모두 된다.
- 넷째 줄은 장면의 숫자를 찍고 그림 세 장과 영상 하나를 `outputs/table_scene`에 저장한다. 영상에는 `ffmpeg`가 필요하다.
- 다섯째 줄은 MuJoCo의 창을 15초 동안 띄운다.
- 마지막 줄은 과제 환경을 돌려 숫자를 찍고, 판정이 아래 띠에 찍힌 영상 하나와 그림 세 장, 표 하나를 `outputs/table_environment`에 저장한다.

## 모델

- 로봇 모델은 MuJoCo Menagerie의 `robotstudio_so101`이다(Apache-2.0). 받는 커밋과 `so101.xml`의 sha256은 `fetch_so101_model.sh`에 적혀 있다. 고른 이유는 [`docs/decisions/0007-so101-mujoco-model.md`](../docs/decisions/0007-so101-mujoco-model.md)에 있다.
- 받은 폴더는 `reinforcement_learning/external/`에 두고 저장소에는 넣지 않는다.

## 장면

- 좌표: 원점은 팔의 받침이고 x는 팔의 앞, y는 팔의 왼쪽, z는 위다. 단위는 m, kg이다.
- 블록은 한 변 3cm에 17.5g이고, 상자는 안쪽 12×15×6.5cm에 벽과 바닥의 두께가 5mm다. 실제 과제에 쓴 물건의 치수다.
- 블록 자리 다섯 곳은 수집 때의 배치 규칙 그대로다(2번이 기준이고 1번이 상자 쪽이다).
- 실제 책상에서 재기 전의 값이 세 가지 있다: 받침에서 2번 자리까지의 거리, 받침에서 상자까지의 거리, 위쪽 카메라의 자리. `so101_table_scene.py`의 상수 `PLACE_TWO_OF_THE_BLOCK`, `CENTER_OF_THE_BOX`, `POSITION_OF_THE_TOP_CAMERA`다.

![위쪽 카메라에서 본 장면](../results/2026-12-23/scene_top.png)

## 과제 환경

`so101_table_environment.py`의 `So101TableEnvironment`는 Gymnasium 환경이다. 블록을 집어 상자에 넣는 한 시도를 실제 평가와 같은 규칙으로 돌린다. 규칙과 근거는 [`docs/decisions/0008-so101-table-environment.md`](../docs/decisions/0008-so101-table-environment.md)에 있다.

```python
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment

environment = So101TableEnvironment(build_the_model_of_the_environment())
observation, information = environment.reset(seed=0, options={"place_of_the_block": 3})
observation, reward, terminated, truncated, information = environment.step(environment.action_space.sample())
```

| 항목 | 내용 |
|---|---|
| 행동 | -1에서 1 사이의 값 6개. 관절마다 범위의 아래 끝이 -1, 위 끝이 1이고, 관절의 목표 각도로 옮겨 준다 |
| 관측 | 값 22개: 관절 각도 6(rad), 관절 속도 6(rad/s), 그리퍼의 자리 3(m), 블록의 자리 3(m), 블록의 방향 4(쿼터니언) |
| 보상 | 시도가 성공으로 끝나는 스텝에 1, 그 밖의 스텝에 0 |
| 끝 | 블록이 상자 안에 1초 이어서 있으면 성공으로 끝난다(terminated). 40초가 지나면 그때의 판정을 남기고 끝난다(truncated) |
| 제어 주기 | 1초에 30번. 계산 간격 1/300초로 명령 하나에 10스텝을 계산한다 |
| 시작 | 팔은 시작 자세, 블록은 다섯 자리 가운데 한 곳(`options`로 정하지 않으면 무작위) |

성공의 판정(`so101_table_judgment.py`)은 조건 세 가지다. 셋이 모두 참이어야 "상자 안"이다.

1. 블록의 가운데가 상자의 네 벽 사이에 있다.
2. 블록의 가운데가 상자의 벽 윗면(7cm)보다 낮다.
3. 팔이 블록에 닿아 있지 않다.

`information`에는 지금의 판정(`is_success`)과 조건 세 가지, 블록 자리의 번호, 시도의 시간이 들어 있다.

시작 자세는 실제 팔이 쉬는 자세의 기록을 모델에 옮긴 값이고, 실제 팔에서 관절의 방향과 영점을 확인하기 전이다(`START_POSE_OF_THE_ARM_IN_RADIANS`).

![판정의 첫 경우: 상자 위에서 떨어뜨린 블록](../results/2026-12-23/judgment_case_1_dropped_above_the_box.png)

## 결과

2026-12-23에 데스크톱에서 확인한 값이다. 원문과 그림, 영상은 [`results/2026-12-23/`](../results/README.md)에 있다.

| 본 것 | 결과 |
|---|---|
| 테스트 | 13개 통과 |
| 물리 계산의 속도 | 1초에 184,734스텝(실제 시간의 923.7배). 팔이 가만히 있는 장면에서 잰 값이다 |
| 화면 없이 그리기 | egl, osmesa, glfw 모두 됨 |
| 창 | 15초 동안 떴고 팔이 움직이는 모습이 보였다 |
| 과제 환경의 테스트 | 33개 통과(판정 9개, 환경 24개) |
| Gymnasium의 환경 검사(check_env) | 통과 |
| 제어의 속도 | 1초에 15,030번(실제 시간의 501.0배). 무작위 목표로 팔을 움직이며 잰 값이다 |
| 자동 판정 | 블록을 상자 위에서 떨어뜨리면 0.13초에 "상자 안"이 되고 1.10초에 성공으로 끝난다. 상자 옆에 떨어뜨리거나 팔을 무작위로 움직이면 "상자 안"이 되지 않는다 |

관절을 하나씩 움직인 영상: [`joints_one_by_one.mp4`](../results/2026-12-23/joints_one_by_one.mp4)

자동 판정의 세 경우를 이은 영상: [`judgment_of_the_block.mp4`](../results/2026-12-23/judgment_of_the_block.mp4)
