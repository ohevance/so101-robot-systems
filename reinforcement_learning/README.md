# reinforcement_learning: 시뮬레이션 환경과 강화학습

SO-101과 실제 과제(블록을 집어 상자에 넣기)의 책상을 MuJoCo로 옮긴 장면이다. 그 위에 과제 환경을 만들었다. 블록을 집어 상자에 넣는 한 시도를 실제 평가와 같은 규칙으로 돌리고, 성공을 자동으로 판정한다. 강화학습의 첫 과제인 팔 뻗기의 환경과, PPO와 SAC의 학습도 여기에 있다.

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
| `so101_reach_environment.py` | 팔 뻗기 환경(Gymnasium)이다. 손끝을 목표 좌표로 보내고 거기에 머문다. 목표는 4초마다 바뀐다 |
| `ppo.py` | PPO다. 정책과 가치의 신경망, GAE, 손실, 갱신(PyTorch) |
| `so101_reach_policy.py` | 학습한 정책을 저장하고 읽고, 정해 둔 목표로 탐색 잡음 없이 평가한다 |
| `train_so101_reach_with_ppo.py` | 팔 뻗기를 PPO로 학습한다. 정책 파일과 학습의 기록(표)을 저장한다 |
| `look_at_the_reach_policy.py` | 학습한 정책을 목표 300개로 평가하고, 그림 두 장과 영상 하나, 표 하나를 저장한다 |
| `look_at_one_episode_of_the_reach_evaluation.py` | 평가의 에피소드 하나를 다시 돌려 0.5초마다 손끝, 관절, 닿은 곳을 찍고 영상으로 저장한다 |
| `count_the_desk_contacts_of_the_reach_evaluation.py` | 평가의 목표마다 팔이 책상에 닿아 있던 스텝을 센다 |
| `sac.py` | SAC다. 정책과 행동 가치의 신경망, 경험을 모아 두는 곳, 목표값, 갱신(PyTorch) |
| `train_so101_reach_with_sac.py` | 팔 뻗기를 SAC로 학습한다. 정책 파일과 학습의 기록(표)을 저장한다 |
| `train_with_several_seeds.py` | 같은 학습을 시드만 바꿔 한꺼번에 여러 개 돌린다 |
| `measure_the_speed_of_the_updates.py` | 신경망의 계산이 CPU와 GPU에서 1초에 몇 번 되는지 잰다 |
| `compare_the_reach_learning_of_ppo_and_sac.py` | PPO와 SAC의 시드마다의 결과를 표와 그림 한 장으로 나란히 놓는다 |
| `compare_two_trainings_of_the_same_seed.py` | 같은 시드로 한 학습 둘의 표가 같은지 본다 |
| `count_the_excursions_of_the_error.py`, `draw_the_excursions_of_sac.py` | 오차가 줄어든 뒤에 다시 튄 구간을 정한 규칙으로 세고 그린다 |
| `tell_the_misses_on_the_desk_from_the_others.py` | 크게 빗나간 목표 가운데 팔이 책상에 닿아 있던 것을 센다 |
| `how_often_chance_would_separate_them.py` | 두 묶음의 차이가 우연히도 얼마나 자주 나오는지 센다 |

테스트는 `tests/`의 `test_so101_table_scene.py`, `test_so101_table_judgment.py`, `test_so101_table_environment.py`에 있다. MuJoCo나 Gymnasium이 없거나 모델을 받지 않은 곳에서는 건너뛴다.

팔 뻗기와 PPO의 테스트는 `test_so101_reach_environment.py`, `test_ppo.py`, `test_so101_reach_policy.py`에 있다. PyTorch가 없는 곳에서는 뒤의 둘을 건너뛴다. SAC의 테스트는 `test_sac.py`, `test_so101_reach_sac.py`에, 여러 시드로 돌리고 견주는 도구의 테스트는 `test_train_with_several_seeds.py`, `test_compare_the_reach_learning_of_ppo_and_sac.py`, `test_readings_of_the_trainings.py`에 있다.

## 쓰는 법

저장소의 맨 위 폴더에서, 가상 환경을 켠 뒤 실행한다.

```bash
pip install -e ".[rl,dev]"
bash reinforcement_learning/fetch_so101_model.sh
pytest tests/test_so101_table_scene.py tests/test_so101_table_judgment.py tests/test_so101_table_environment.py
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_scene.py --output-folder outputs/table_scene
python reinforcement_learning/look_at_the_table_scene.py --window-seconds 15 --output-folder outputs/table_scene
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_environment.py --output-folder outputs/table_environment
pytest tests/test_so101_reach_environment.py tests/test_ppo.py tests/test_so101_reach_policy.py
python reinforcement_learning/train_so101_reach_with_ppo.py --output outputs/reach_ppo --steps 1000000 --seed 1
MUJOCO_GL=egl python reinforcement_learning/look_at_the_reach_policy.py --folder outputs/reach_ppo
python reinforcement_learning/look_at_one_episode_of_the_reach_evaluation.py --folder outputs/reach_ppo --episode 0
python reinforcement_learning/count_the_desk_contacts_of_the_reach_evaluation.py --folder outputs/reach_ppo
```

- `MUJOCO_GL`은 화면 없이 그리는 방식이다(`egl`, `osmesa`, `glfw`). 데스크톱(WSL2 Ubuntu 24.04)에서는 세 가지가 모두 된다.
- 넷째 줄은 장면의 숫자를 찍고 그림 세 장과 영상 하나를 `outputs/table_scene`에 저장한다. 영상에는 `ffmpeg`가 필요하다.
- 다섯째 줄은 MuJoCo의 창을 15초 동안 띄운다.
- 여섯째 줄은 과제 환경을 돌려 숫자를 찍고, 판정이 아래 띠에 찍힌 영상 하나와 그림 세 장, 표 하나를 `outputs/table_environment`에 저장한다.
- 일곱째 줄은 팔 뻗기 환경, PPO, 정책의 테스트 43개를 돌린다.
- 여덟째 줄은 팔 뻗기를 PPO로 100만 스텝 학습하고 `outputs/reach_ppo`에 정책 파일(`policy.pt`)과 학습의 기록(`training_log.csv`)을 저장한다. CPU 스레드 1개로 데스크톱에서 326초가 걸렸다.
- 아홉째 줄은 그 정책을 목표 300개로 평가하고 그림 두 장, 영상 하나, 평가 표를 같은 폴더에 저장한다.
- 열째 줄은 평가의 에피소드 하나(여기서는 0번)를 다시 돌려 0.5초마다 손끝, 관절, 닿은 곳을 찍는다. `--video`로 파일 이름을 주면 영상도 쓴다(그때는 앞에 `MUJOCO_GL=egl`을 붙인다).
- 마지막 줄은 평가의 목표마다 팔이 책상에 닿아 있던 스텝을 센다.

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

## 팔 뻗기와 PPO

강화학습의 첫 과제다. 손끝(로봇 파일의 `gripperframe`)을 목표 좌표로 보내고 거기에 머문다. `so101_reach_environment.py`의 `So101ReachEnvironment`가 환경이고, `ppo.py`가 학습 알고리즘이다. 과제의 틀은 Isaac Lab의 reach 과제를, PPO의 값은 CleanRL의 `ppo_continuous_action.py`의 기본값을 따랐다. 정한 것과 근거는 [`docs/decisions/0009-so101-reach-task-and-ppo.md`](../docs/decisions/0009-so101-reach-task-and-ppo.md)에 있다.

| 항목 | 내용 |
|---|---|
| 장면 | 책상 장면에서 블록과 상자를 빼고, 목표를 보여 주는 초록 공을 더했다. 공은 아무것과도 부딪치지 않는다 |
| 목표 | x 0.15\~0.30m, y -0.15\~0.25m, 높이 0.015\~0.18m에서 고르게 뽑는다. 4초마다 바뀐다 |
| 에피소드 | 12초(목표 3개, 제어 360스텝). 시간이 다 되면 끝난다(truncated) |
| 행동 | -1에서 1 사이의 값 5개. 관절 5개의 목표를 한 스텝에 옮기는 양이고 1이 0.05rad이다. 집게는 시작 자세로 고정한다 |
| 관측 | 값 21개: 관절 각도 5, 관절 속도 5, 관절 목표와 각도의 차이 5, 목표의 자리 3, 손끝에서 목표까지의 벡터 3 |
| 보상 | 네 항의 합: 거리, 가까움, 행동의 크기, 관절 속도 |
| 성공 | 손끝에서 목표까지의 거리가 1.5cm(블록의 한 변의 반) 이하 |
| PPO | 환경 8개×256스텝으로 갱신 한 번에 2,048스텝, 100만 스텝(갱신 488번), 은닉층 64개 둘, CPU 스레드 1개 |

2026-12-24에 데스크톱에서 학습하고 평가한 값이다. 판정은 재기 전에 정했다: 정해 둔 목표 300개의 마지막 오차의 평균이 1.5cm 이하.

| 본 것 | 결과 |
|---|---|
| 테스트 | 43개 통과(환경 27개, PPO 11개, 정책 5개) |
| 학습 | 999,424스텝에 326.0초(1초에 3,070스텝) |
| 목표 300개의 마지막 오차 | 평균 0.44cm, 가운데값 0.33cm, 95% 지점 0.86cm, 가장 큰 값 18.62cm |
| 판정(평균이 1.5cm 이하인가) | 통과 |
| 4초가 끝났을 때 기준 오차 안 | 299개(99.7%) |
| 마지막 1초 동안 계속 기준 오차 안 | 299개(99.7%) |
| 견줄 값: 시작 자세에 가만히 있을 때 | 평균 14.85cm, 기준 오차 안 0개 |

![팔 뻗기의 학습 곡선](../results/2026-12-24/reach_ppo/learning_curve.png)

![목표 300개의 마지막 오차](../results/2026-12-24/reach_ppo/errors_of_the_evaluation.png)

학습한 정책의 영상: [`reach_policy.mp4`](../results/2026-12-24/reach_ppo/reach_policy.mp4)

안 된 것이 둘 있다.

1. 목표 300개 가운데 1개(평가의 에피소드 88의 첫 목표, 높이 1.5cm)는 18.62cm를 남겼다. 정책이 손끝을 먼저 책상까지 내렸고, 집게가 책상에 닿은 채 4초 동안 거의 움직이지 못했다. 다시 돌린 기록은 [`episode_88.txt`](../results/2026-12-24/reach_ppo/episode_88.txt), 영상은 [`episode_88.mp4`](../results/2026-12-24/reach_ppo/episode_88.mp4), 목표마다 책상에 닿은 스텝을 센 기록은 [`desk_contacts.txt`](../results/2026-12-24/reach_ppo/desk_contacts.txt)에 있다. 보상에 책상에 닿는 것을 다루는 항이 없다.
2. 목표에 간 뒤에도 관절이 계속 움직이는 목표가 있다. 평가 표에서 마지막 1초 동안 관절이 1rad/s보다 빨리 돈 목표가 52개다(모두 기준 오차 안).

둘 다 아직 고치지 않았다. 보상과 커리큘럼을 시드 여러 개로 견줄 때 고친다.

## PPO와 SAC의 비교

같은 팔 뻗기를 SAC로도 학습하고, PPO와 시드 1\~5로 다섯 번씩 견줬다. `sac.py`의 값은 CleanRL의 `sac_continuous_action.py`의 기본값이다. 정한 것과 근거는 [`docs/decisions/0010-sac-and-ppo-with-five-seeds.md`](../docs/decisions/0010-sac-and-ppo-with-five-seeds.md)에 있다. 2026-12-24에 데스크톱에서 학습하고 평가한 값이다. 괄호 안은 시드 다섯 개의 가장 작은 값과 가장 큰 값이다.

| 항목 | PPO | SAC |
|---|---|---|
| 경험을 쓰는 방식 | 방금 모은 2,048스텝을 10번 되풀이해 쓰고 버린다 | 모두 모아 두고, 스텝마다 256개를 뽑아 쓴다 |
| 시드마다 학습한 스텝 | 999,424 | 307,200 |
| 학습에 걸린 시간(다섯 개를 한꺼번에) | 7.6분 | 86.1분 |
| 기준(평균 1.5cm 이하)에 처음 이른 스텝 | 184,320(102,400\~204,800) | 225,280(184,320\~245,760) |
| 그때까지 걸린 시간 | 101.5초(58.5\~112.3) | 3,826.9초(3,015.0\~4,091.4) |
| 학습을 마친 정책의 평균 오차(목표 300개) | 0.37cm(0.34\~0.44) | 1.19cm(0.66\~7.94) |
| 판정(평균 1.5cm 이하)을 통과한 시드 | 5개 가운데 5개 | 5개 가운데 3개 |
| 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간 | 0개 | 12개 |

![PPO와 SAC의 학습 곡선. 가는 선이 시드 하나, 굵은 선이 가운데값](../results/2026-12-24/reach_ppo_and_sac/ppo_and_sac.png)

- 오차와 시간에서는 PPO가 낫다. 기준에 처음 이른 스텝은 범위가 겹쳐, 시드 다섯 개로는 차이를 말할 수 없다.
- 통과한 시드의 수(5개와 3개)는 두 알고리즘이 같아도 44.4%의 비율로 나오는 차이다. 그래서 근거로 쓰지 않는다.
- 이 크기의 신경망에서는 GPU(RTX 5070 Laptop)보다 CPU 스레드 1개가 빨랐다. SAC의 한 스텝이 CPU에서 1초에 98번, GPU에서 61번이다.
- 시간은 Python의 `time.monotonic()`으로 쟀다. 데스크톱(WSL)에서 이 시계가 bash의 시계보다 2\~8% 빨리 갔으므로, 시간과 속도는 그만큼 느리게 적힌 것일 수 있다.

통과한 SAC의 시드 1의 영상: [`reach_policy.mp4`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_1/reach_policy.mp4)

안 된 것은 SAC의 시드 3과 4다(평균 오차 4.99cm, 7.94cm).

1. 끝나기 몇천 스텝 전까지 오차가 1cm쯤이었는데 다시 커졌고, 그 정책이 저장됐다. 아래 그림의 칠한 곳이 오차가 다시 튄 구간이다. 튄 구간에서 받은 보상(초록)이 먼저 떨어지고, 행동 가치의 예측(보라)은 그 뒤에 오른다.
2. 크게 빗나간 목표(5cm 넘음)는 시드 3에서 63개 모두, 시드 4에서 94개 가운데 93개가 팔이 책상에 1초 넘게 닿아 있던 것이다. 시드 4에서 책상에 걸린 첫 에피소드를 다시 돌리면, 손끝이 1초 만에 목표의 1.12cm까지 갔다가 머물지 않고 손목을 돌리며 내려가 책상을 누른다. 기록은 [`episode_2.txt`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.txt), 영상은 [`episode_2.mp4`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.mp4)에 있다.

왜 다시 튀는지는 찾지 못했다. 하이퍼파라미터를 하나씩 바꾸며 튄 구간의 수를 세어 찾는다. 책상에 걸리는 것은 보상의 항을 견줄 때 고친다.

![SAC의 시드마다 오차와 행동 가치](../results/2026-12-24/reach_ppo_and_sac/excursions_of_sac.png)

다시 돌리는 명령이다. 앞의 두 줄이 학습이고, 데스크톱에서 두 시간 가까이 걸린다.

```bash
python reinforcement_learning/train_with_several_seeds.py --script reinforcement_learning/train_so101_reach_with_ppo.py --output outputs/ppo --steps 1000000 --seeds 1 2 3 4 5
python reinforcement_learning/train_with_several_seeds.py --script reinforcement_learning/train_so101_reach_with_sac.py --output outputs/sac --steps 307200 --seeds 1 2 3 4 5
for folder in outputs/ppo/seed_* outputs/sac/seed_*; do
  MUJOCO_GL=egl python reinforcement_learning/look_at_the_reach_policy.py --folder "$folder" --episodes-in-the-video 0
  python reinforcement_learning/count_the_desk_contacts_of_the_reach_evaluation.py --folder "$folder" > "$folder/desk_contacts.txt"
done
python reinforcement_learning/compare_the_reach_learning_of_ppo_and_sac.py --ppo outputs/ppo --sac outputs/sac --picture outputs/ppo_and_sac.png
python reinforcement_learning/count_the_excursions_of_the_error.py outputs/ppo outputs/sac
python reinforcement_learning/tell_the_misses_on_the_desk_from_the_others.py outputs/ppo outputs/sac
```

뒤의 세 줄은 학습 없이도 저장소의 결과로 돌릴 수 있다. `outputs/ppo`와 `outputs/sac` 대신 `results/2026-12-24/reach_ppo_and_sac/ppo`와 `results/2026-12-24/reach_ppo_and_sac/sac`을 준다.

## 장면과 과제 환경의 결과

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
