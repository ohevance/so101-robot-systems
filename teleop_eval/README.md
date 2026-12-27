# teleop_eval: 한 로봇의 손 움직임을 다른 로봇으로 옮기기

SO-101의 손이 간 길을 ALLEX 모델의 오른팔이 따라가게 한다(모션 리타겟팅). 모두 MuJoCo 시뮬레이션이고, 실제 로봇으로는 아직 돌리지 않았다.

![왼쪽은 SO-101, 오른쪽은 따라가는 ALLEX의 오른팔](../results/2026-12-27/retargeting/retargeting_moments.png)

영상: [설명이 들어간 영상](../results/2026-12-27/retargeting/retargeting_so101_to_allex_explained.mp4)

## 방법

두 팔은 관절의 수(5개와 7개)도 길이(41.07cm와 73.55cm)도 다르다. 그래서 관절끼리 맞대지 않고 손의 자리를 옮긴다.

1. ALLEX 손의 목표 = ALLEX 어깨 + 1.791 × (SO-101 손 − SO-101 어깨). 1.791은 두 팔의 길이의 비다.
2. 그 목표에 이르는 관절 각도를 감쇠 최소제곱법의 역기구학으로 찾는다. 감쇠는 λ₀² + |e|²로 두어 오차 e가 클수록 커진다(Sugihara, IEEE Transactions on Robotics 27(5), 2011).
3. ALLEX의 팔은 관절이 7개이고 손의 자리는 값이 3개다. 남는 여유로 팔을 몸에서 3cm 이상 밀어낸다.

## 결과

넣은 움직임은 PPO로 학습한 팔 뻗기 정책이 낸 에피소드 20개(7,200스텝)다. 기준은 재기 전에 정했다.

| 재는 것 | 결과 | 기준 | 기준의 근거 |
|---|---|---|---|
| 손끝 추적 오차(스텝의 95%) | 0.040cm | 2.69cm 이하 | 팔 뻗기의 기준 1.5cm × 길이의 비 1.791 |
| 한 스텝의 계산(가장 긴 것) | 5.038ms | 18.8ms 이하 | 제어 주기 33.3ms − 실제 조종 루프가 가장 오래 일한 14.5ms |
| 팔이 몸과 겹친 스텝 | 0개 | 정하지 않음 | 밀어내지 않으면 1,198개(7,200개 가운데) |

계산 시간은 데스크톱에서 다른 학습이 돌지 않을 때 잰 값이다.

![오차, 고치는 횟수, 계산 시간, 몸과의 거리](../results/2026-12-27/retargeting/retargeting_errors_and_times.png)

## 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| 손의 목표만 따르니 아래팔과 팔꿈치가 가슴과 허리를 지나갔다(1,198스텝, 가장 깊은 것 13.26cm) | 남는 관절의 여유로 팔을 몸에서 밀어낸다(0스텝) |
| 충돌 표시를 도형에만 고치니 접촉의 절반이 잡히지 않았다. 오류는 나지 않았다 | 몸체가 따로 들고 있는 값 셋도 함께 다시 계산한다. 테스트가 그 값을 확인한다 |
| 닿지 않는 목표(팔 길이의 1.2배) 200개 가운데 150개에서 팔이 멈추지 않고 움직였다 | 감쇠에 오차의 제곱을 더한다. 밀어내지 않을 때 1개, 밀어낼 때 9개로 줄었다 |
| 팔꿈치와 손목의 점을 자세마다 다시 찾으니 ALLEX의 아래팔이 19.6\~34.6cm로 재어졌다 | 관절이 모두 0인 자세에서 한 번 찾아 몸체에 붙인다. 33.5\~34.6cm다. 남은 차이는 손목의 두 축이 한 점에서 만나지 않아 생긴다 |

## 남은 것

- 손의 방향은 옮기지 않는다. 자리만 옮긴다.
- SO-101의 손이 닿는 범위의 가장자리(자리 1,000개)에서는 기준 안에 든 것이 앞쪽 67%, 뒤쪽 43%다. 200개에서는 팔이 몸과 겹쳤다.
- 닿지 않는 목표에서 멈추지 않는 경우가 200개 가운데 9\~15개 남아 있다.
- 한 스텝에 관절이 움직이는 양에 제한이 없다. 실제 로봇에는 그대로 보낼 수 없다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `fetch_allex_model.sh` | ALLEX의 MuJoCo 모델을 공개 저장소에서 정해 둔 커밋으로 받는다 |
| `arms_of_so101_and_allex.py` | 두 팔의 관절, 네 점(어깨, 팔꿈치, 손목, 손), 길이를 같은 방법으로 잰다 |
| `look_at_the_arms_of_so101_and_allex.py` | 위의 숫자를 찍고, 0인 자세와 손이 닿는 범위의 그림을 저장한다 |
| `inverse_kinematics_of_an_arm.py` | 역기구학과, 팔을 몸에서 밀어내기 |
| `motions_of_the_so101_hand.py` | 넣을 움직임을 만든다(학습한 정책의 손의 자리, 닿는 범위의 가장자리) |
| `retargeting_of_the_hand.py` | 손의 자리를 옮기고 따라가며 스텝마다 잰다 |
| `look_at_the_retargeting_from_so101_to_allex.py` | 위의 것을 모두 돌려 표, 그림, 영상을 저장한다 |
| `so101_hand_follower.py`, `hand_command_from_keys.py` | 손을 움직이라는 명령(방향)을 받아 SO-101의 관절의 목표로 바꾼다. 블록 집어 넣기의 중간 상태를 만드는 데 쓴다 |

## 돌리는 법

저장소의 폴더에서, 시뮬레이션의 설치(`pip install -e ".[rl,dev]"`)를 마친 뒤에 한다. 두 모델을 함께 그리는 데 메모리가 6GB쯤 든다.

```bash
bash reinforcement_learning/fetch_so101_model.sh
bash teleop_eval/fetch_allex_model.sh
export MUJOCO_GL=egl PYTHONPATH=reinforcement_learning:teleop_eval
python teleop_eval/look_at_the_arms_of_so101_and_allex.py --output-folder output/arms
python teleop_eval/look_at_the_retargeting_from_so101_to_allex.py --policy results/2026-12-24/reach_ppo_and_sac/ppo/seed_1/policy.pt --output-folder output/retargeting
```

ALLEX의 메시 파일은 다시 나눠 줄 수 없다(그 저장소의 `MESHES-LICENSE`). 그래서 모델은 이 저장소에 없고 위의 스크립트로 직접 받는다. 모델이 없으면 ALLEX의 테스트는 건너뛴다. CI도 받지 않으므로 그 테스트는 CI에서 돌지 않는다.
