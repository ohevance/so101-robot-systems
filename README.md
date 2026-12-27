# so101-robot-systems

SO-101 로봇 팔로 조종 → 기록 → 검사 → 학습 → 로봇에서의 실행 → 평가를 한 번 끝까지 돌리고, 결과를 숫자로 남긴 저장소다.

설계와 측정 결과는 [`docs/design.md`](docs/design.md)에 있다.

![시스템 구성: 장비 4곳과 그 사이의 연결 6개](docs/images/system.png)

## 결과

| 단계 | 결과 |
|---|---|
| 조종과 기록 | 30 Hz. 27,802주기에서 한 주기의 일이 33.3 ms를 넘긴 것은 0번(평균 6.0 ms, 최대 14.5 ms). 목표보다 1% 넘게 늦은 주기는 8.2% |
| 수집과 검사 | 시범 56개(31,411프레임). 검사기가 움직임 없는 시범 4개를 찾았고, 49개(15분 23초)를 학습에 썼다 |
| 모터 버스 | STS3215 모터 12개에서 읽기 21,600번이 모두 요청한 길이로 응답했다 |
| 학습 | ACT 모델. NVIDIA T4 1개에서 60,000스텝을 4시간 46분에 학습(초당 3.5스텝). 손실은 9.331에서 0.072로 내려갔다 |
| 실제 팔 평가 | 블록 자리 5곳에서 20번씩. 60,000스텝 모델은 17번 성공(윌슨 95% 구간 64\~95%), 10,000스텝 모델은 10번 성공(30\~70%). 두 평가는 날과 빛이 다르다 |

결과의 원문은 [`results/`](results/README.md)에 있고, 한계는 설계서의 "한계와 다음 단계"에 적었다.

## 시뮬레이션

실제 과제의 책상(블록 자리 다섯 곳, 상자, 카메라 2대)을 MuJoCo로 옮겼다. 그 위에 과제 환경(Gymnasium)을 만들었다. 블록을 집어 상자에 넣는 한 시도를 실제 평가와 같은 규칙으로 돌리고, 성공을 자동으로 판정한다. 강화학습의 첫 과제로 팔 뻗기(손끝을 목표 좌표로 보내 머무는 과제)를 PPO로 학습했다. 정해 둔 목표 300개의 마지막 오차는 평균 0.44cm다(기준은 1.5cm 이하). 같은 과제를 SAC로도 학습해 PPO와 시드 다섯 개씩으로 견줬다. 스텝을 같게(999,424) 놓으면 평균 오차는 PPO 0.34\~0.44cm, SAC 0.32\~0.88cm로 구별되지 않는다. 남는 차이는 시간(SAC가 30배 넘게 걸림)과 오차가 다시 튀는 구간(PPO 0개, SAC 20개)이다. 처음에 SAC를 307,200스텝까지만 학습했을 때는 시드 둘이 판정에서 떨어졌고(0.66\~7.94cm), 그때 무슨 일이 있었는지도 적었다. 이어서 설정값과 과제를 한 번에 하나씩만 바꿔 다시 학습했다(PPO 16가지, SAC 10가지, 과제 14가지. 학습 200번). 두 알고리즘 모두 할인율 0.9가 가장 좋았고(PPO의 평균 오차가 0.37cm에서 0.18cm로), SAC의 오차가 다시 튀는 것은 할인율 0.9와 행동 가치의 학습률 3e-4에서 없어졌다. 할인율 0.9의 SAC는 PPO와 같은 999,424스텝까지 학습해도 튀지 않았고(튄 구간 0개), 평균 오차는 0.27\~0.60cm였다. 다만 크게 빗나간 목표(5cm를 넘게 남김)가 1,500개 가운데 12개로 네 묶음 가운데 가장 많았고, 그 가운데 10개는 팔이 접힌 채 아래팔이 제 어깨에 닿아 있었다. 틀린 예상과 안 된 것도 적었다. 쓰는 법과 결과는 [`reinforcement_learning/README.md`](reinforcement_learning/README.md)에 있다.

![MuJoCo로 옮긴 SO-101과 책상](results/2026-12-23/scene_overview.png)

관절을 하나씩 움직인 영상: [`results/2026-12-23/joints_one_by_one.mp4`](results/2026-12-23/joints_one_by_one.mp4)

자동 판정의 세 경우를 이은 영상: [`results/2026-12-23/judgment_of_the_block.mp4`](results/2026-12-23/judgment_of_the_block.mp4)

팔 뻗기를 학습한 정책의 영상: PPO [`results/2026-12-24/reach_ppo/reach_policy.mp4`](results/2026-12-24/reach_ppo/reach_policy.mp4), SAC [`results/2026-12-24/reach_ppo_and_sac/sac/seed_1/reach_policy.mp4`](results/2026-12-24/reach_ppo_and_sac/sac/seed_1/reach_policy.mp4)

안 된 것의 영상(책상에 걸린 SAC의 정책): [`results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.mp4`](results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.mp4)

같은 에피소드의 앞(307,200스텝)과 뒤(999,424스텝)를 위아래로 놓은 영상: [`results/2026-12-24/reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after.mp4`](results/2026-12-24/reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after.mp4)

할인율 0.9의 SAC를 999,424스텝까지 학습한 정책의 영상: [`results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_1/reach_policy.mp4`](results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_1/reach_policy.mp4), 안 된 것의 영상(아래팔이 제 어깨에 닿은 채 멈춤): [`results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_4/episode_0.mp4`](results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_4/episode_0.mp4)

설정값을 하나씩 바꾼 정책 넷을 한 화면에 놓은 영상: PPO [`results/2026-12-25/reach_variants/reach_variants_of_ppo.mp4`](results/2026-12-25/reach_variants/reach_variants_of_ppo.mp4), 과제 [`results/2026-12-25/reach_variants/reach_variants_of_task.mp4`](results/2026-12-25/reach_variants/reach_variants_of_task.mp4), SAC [`results/2026-12-25/reach_variants/reach_variants_of_sac.mp4`](results/2026-12-25/reach_variants/reach_variants_of_sac.mp4)

![팔 뻗기의 학습 곡선: PPO와 SAC, 시드 다섯 개씩, 같은 999,424스텝](results/2026-12-24/reach_ppo_and_sac_at_equal_steps/ppo_and_sac.png)

![PPO의 설정값을 하나씩 바꾼 학습 곡선. 검정이 기본값](results/2026-12-25/reach_variants/variants_of_ppo.png)

## 폴더

| 폴더 | 내용 |
|---|---|
| `so101/` | 실행 도구: 상태 읽기, 카메라, 조종, 기록, 데이터셋 검사, 학습, 실행과 평가. 쓰는 법은 [`so101/README.md`](so101/README.md) |
| `reinforcement_learning/` | 시뮬레이션 환경과 강화학습: SO-101과 책상을 MuJoCo로 옮긴 장면, 그 위의 과제 환경(자동 판정), 팔 뻗기 환경과 PPO·SAC 학습, 설정값을 하나씩 바꾼 비교. 쓰는 법은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md) |
| `tools/` | 코드 규칙 검사기(`check_code_rules.py`) |
| `tests/` | 장치 없이 도는 테스트 |
| `docs/` | 설계서(`design.md`), 코드 규칙(`coding-rules.md`), 결정 기록(`decisions/`) |
| `results/` | 실행 결과의 원문 |

## 장비

| 장비 | 역할 |
|---|---|
| 데스크톱(WSL2 Ubuntu 24.04) | 스크립트 실행, 테스트, 분석 |
| Jetson Orin Nano Super 8GB | 팔 2대와 카메라 2대 연결: 조종, 기록, 모델 실행, 평가 |
| GPU 서버(빌림) | 학습 |

팔과 카메라를 Jetson에 연결하는 이유는 `docs/decisions/0002-robot-host.md`, Jetson에서 LeRobot을 컨테이너로 돌리는 이유는 `docs/decisions/0004-jetson-containers.md`에 있다.

## 개발 환경

Ubuntu 24.04, 시스템 Python 3.12의 venv, LeRobot 0.7.0. 버전을 고정한 이유는 `docs/decisions/0001-lerobot-version.md`, venv를 쓰는 이유는 `docs/decisions/0003-python-env.md`에 있다.

```bash
sudo apt install -y python3-venv python3-dev build-essential ffmpeg libevdev-dev
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install evdev
pip install -e ".[robot,dev]"
```

새 터미널에서는 `source .venv/bin/activate`를 먼저 실행한다. 테스트와 검사만 돌릴 때는 `pip install -e ".[dev]"`로 충분하다. 시뮬레이션의 테스트까지 돌릴 때는 `pip install -e ".[rl,dev]"`로 설치하고 `bash reinforcement_learning/fetch_so101_model.sh`로 모델을 받는다.

## 개발 규칙

- 모든 변경은 브랜치에서 작업해 PR로 올리고, CI의 `test`가 통과한 뒤 병합한다.
- main에는 직접 push할 수 없다. 규칙은 `.github/rulesets/main-protection.json`에 있다.
- 코드 규칙은 [`docs/coding-rules.md`](docs/coding-rules.md)에 있다. PR을 올리기 전에 아래 네 가지가 통과해야 한다.

```bash
ruff check . && ruff format --check . && python tools/check_code_rules.py so101 tests tools reinforcement_learning && pytest
```
