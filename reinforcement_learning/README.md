# reinforcement_learning: 시뮬레이션 환경과 강화학습

SO-101과 실제 과제(블록을 집어 상자에 넣기)의 책상을 MuJoCo로 옮긴 장면이다. 강화학습의 과제 환경은 이 장면 위에 만든다.

![MuJoCo로 옮긴 SO-101과 책상](../results/2026-12-23/scene_overview.png)

## 파일

| 파일 | 하는 일 |
|---|---|
| `fetch_so101_model.sh` | SO-101의 MuJoCo 모델을 MuJoCo Menagerie에서 정해 둔 커밋으로 받는다 |
| `so101_table_scene.py` | 로봇 파일을 읽고 책상, 조명, 위쪽 카메라, 블록, 상자를 더해 MuJoCo 모델로 만든다 |
| `look_at_the_table_scene.py` | 장면의 숫자를 찍고, 물리 계산의 속도를 재고, 그림 세 장과 영상 하나를 저장한다. MuJoCo의 창도 띄운다 |

테스트는 `tests/test_so101_table_scene.py`에 있다. MuJoCo가 없거나 모델을 받지 않은 곳에서는 건너뛴다.

## 쓰는 법

저장소의 맨 위 폴더에서, 가상 환경을 켠 뒤 실행한다.

```bash
pip install -e ".[rl,dev]"
bash reinforcement_learning/fetch_so101_model.sh
pytest tests/test_so101_table_scene.py
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_scene.py --output-folder outputs/table_scene
python reinforcement_learning/look_at_the_table_scene.py --window-seconds 15 --output-folder outputs/table_scene
```

- `MUJOCO_GL`은 화면 없이 그리는 방식이다(`egl`, `osmesa`, `glfw`). 데스크톱(WSL2 Ubuntu 24.04)에서는 세 가지가 모두 된다.
- 넷째 줄은 장면의 숫자를 찍고 그림 세 장과 영상 하나를 `outputs/table_scene`에 저장한다. 영상에는 `ffmpeg`가 필요하다.
- 마지막 줄은 MuJoCo의 창을 15초 동안 띄운다.

## 모델

- 로봇 모델은 MuJoCo Menagerie의 `robotstudio_so101`이다(Apache-2.0). 받는 커밋과 `so101.xml`의 sha256은 `fetch_so101_model.sh`에 적혀 있다. 고른 이유는 [`docs/decisions/0007-so101-mujoco-model.md`](../docs/decisions/0007-so101-mujoco-model.md)에 있다.
- 받은 폴더는 `reinforcement_learning/external/`에 두고 저장소에는 넣지 않는다.

## 장면

- 좌표: 원점은 팔의 받침이고 x는 팔의 앞, y는 팔의 왼쪽, z는 위다. 단위는 m, kg이다.
- 블록은 한 변 3cm에 17.5g이고, 상자는 안쪽 12×15×6.5cm에 벽과 바닥의 두께가 5mm다. 실제 과제에 쓴 물건의 치수다.
- 블록 자리 다섯 곳은 수집 때의 배치 규칙 그대로다(2번이 기준이고 1번이 상자 쪽이다).
- 실제 책상에서 재기 전의 값이 세 가지 있다: 받침에서 2번 자리까지의 거리, 받침에서 상자까지의 거리, 위쪽 카메라의 자리. `so101_table_scene.py`의 상수 `PLACE_TWO_OF_THE_BLOCK`, `CENTER_OF_THE_BOX`, `POSITION_OF_THE_TOP_CAMERA`다.

![위쪽 카메라에서 본 장면](../results/2026-12-23/scene_top.png)

## 결과

2026-12-23에 데스크톱에서 확인한 값이다. 원문과 그림, 영상은 [`results/2026-12-23/`](../results/README.md)에 있다.

| 본 것 | 결과 |
|---|---|
| 테스트 | 13개 통과 |
| 물리 계산의 속도 | 1초에 184,734스텝(실제 시간의 923.7배). 팔이 가만히 있는 장면에서 잰 값이다 |
| 화면 없이 그리기 | egl, osmesa, glfw 모두 됨 |
| 창 | 15초 동안 떴고 팔이 움직이는 모습이 보였다 |

관절을 하나씩 움직인 영상: [`joints_one_by_one.mp4`](../results/2026-12-23/joints_one_by_one.mp4)
