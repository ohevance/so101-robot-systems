# 용어 사전

이 저장소의 글과 소스에서 쓰는 전문용어다. 여기에 있는 용어는 글과 소스에 그대로 쓴다. 여기에 없는 말은 쉬운 말로 풀어 쓴다([표현과 이름의 기준](style_guide.md)).

넣는 기준은 하나다: **현업에서 실제로 쓰는 말인가.** 그래서 용어마다 그 말을 쓰는 문서를 '쓰는 곳'에 적었다. 쓰는 곳을 확인하지 못한 말은 넣지 않는다.

## 강화학습

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 정책 | policy | 로봇의 지금 상태를 보고 모터를 어떻게 움직일지 정하는 신경망 | MathWorks 한국어 문서 [정책 및 가치 함수](https://kr.mathworks.com/help/reinforcement-learning/policies-and-value-functions.html) |
| 관측 | observation | 정책이 입력으로 받는 값. 보행에서는 몸통의 속도와 기울기, 관절의 각도와 속도, 걸으라고 준 속도, 직전에 보낸 명령이다 | MathWorks 한국어 문서 [훈련 및 시뮬레이션](https://kr.mathworks.com/help/reinforcement-learning/training-and-simulation.html)("관측값"), Gymnasium의 `Env.step()`이 돌려주는 observation |
| 명령 | action | 정책이 스텝마다 내는 값. 이 저장소의 보행에서는 관절의 목표 각도이고, 0.02초마다 모터에 보낸다. 강화학습 자료에서는 보통 "행동"이라고 한다 | 위의 MathWorks 한국어 문서("행동"), Gymnasium의 `Env.step(action)` |
| 보상 | reward | 잘하면 오르고 못하면 내리는 점수. 학습은 이 점수가 높아지도록 정책을 고치는 일이다 | 위의 MathWorks 한국어 문서("보상") |
| 스텝 | step | 정책이 명령을 한 번 내는 간격. 보행에서는 0.02초다 | Gymnasium의 `Env.step()`, Isaac Lab의 학습 설정 `num_steps_per_env` |
| 에피소드 | episode | 로봇이 출발해서 넘어지거나 제한 시간(보행은 20초)이 끝날 때까지의 한 번의 시도 | Gymnasium의 문서(episode), Isaac Lab의 환경 설정 `episode_length_s` |
| 시드 | seed | 무작위로 정하는 값들의 출발 번호. 시드가 같으면 같은 결과가 다시 나온다 | NumPy의 `numpy.random.default_rng(seed)` |
| 학습 | training | 시뮬레이션에서 로봇을 수없이 걷게 하면서 정책을 조금씩 고쳐 가는 일. "훈련"이라고도 한다 | Isaac Lab의 명령 `isaaclab train`, 위의 MathWorks 한국어 문서("훈련") |
| 추가 학습 | fine-tuning | 이미 학습한 정책에서 시작해, 새로운 조건에서 더 학습시키는 일. "미세조정"이라고도 한다 | 파이토치 한국어 튜토리얼 [레시피 목록](https://tutorials.pytorch.kr/recipes/recipes/index.html)("미세조정(Finetuning)"), 논문 [Robust Humanoid Walking on Compliant and Uneven Terrain with Deep Reinforcement Learning](https://arxiv.org/pdf/2504.13619)(평평한 바닥에서 학습한 정책을 어려운 바닥에서 finetune) |
| 평가 | evaluation | 학습한 정책이 얼마나 잘하는지 확인하는 일. 보행에서는 에피소드 200번을 실행해 몇 번 넘어지는지 센다 | Stable-Baselines3의 `evaluate_policy()` |
| 체크포인트 | checkpoint | 학습 도중의 신경망을 저장한 파일. 이 파일을 읽어서 학습을 이어 갈 수 있다 | 파이토치 한국어 튜토리얼 [레시피 목록](https://tutorials.pytorch.kr/recipes/recipes/index.html)("체크포인트(checkpoint) 저장하기 & 불러오기") |
| 액터 | actor | 명령을 정하는 신경망. 이것이 정책이고, 실제 로봇에 올리는 것도 이것이다 | MathWorks 한국어 문서 [정책 및 가치 함수](https://kr.mathworks.com/help/reinforcement-learning/policies-and-value-functions.html) |
| 크리틱 | critic | 지금 상태가 얼마나 좋은지 점수로 예측하는 신경망. 학습할 때 액터를 고치는 데만 쓰고, 실제 로봇에는 올리지 않는다 | 위와 같은 문서 |
| 가중치 | weight | 신경망 안에 들어 있는 숫자들. 학습은 이 숫자들을 바꾸는 일이다. 보상 항목에 곱하는 수도 가중치라고 한다 | 위키독스의 PyTorch 글 [모델 저장과 체크포인트](https://wikidocs.net/461316)("모델의 가중치를 저장합니다") |
| PPO | Proximal Policy Optimization | 이 저장소에서 보행 정책과 팔의 정책을 학습시키는 데 쓴 강화학습 알고리즘. 신경망을 한 번 업데이트할 때 정책이 조금만 바뀌도록 제한한다 | Isaac Lab의 학습 설정(`params/agent.yaml`의 `algorithm`이 `PPO`) |
| 학습률 | learning rate | 신경망을 한 번 업데이트할 때 가중치를 얼마나 크게 바꿀지 정하는 수 | Isaac Lab의 학습 설정 `learning_rate` |
| 커리큘럼 학습 | curriculum learning | 쉬운 조건에서 시작해 조금씩 어렵게 하면서 학습시키는 방법 | 논문 [Robust Humanoid Walking on Compliant and Uneven Terrain with Deep Reinforcement Learning](https://arxiv.org/pdf/2504.13619)의 "Curriculum Learning" 절 |
| 도메인 랜덤화 | domain randomization | 학습할 때마다 로봇과 환경의 값(무게, 마찰, 모터의 값)을 조금씩 바꾸는 방법. 실제 로봇이 시뮬레이션과 조금 달라도 동작하게 하려는 것이다 | 논문 [Robot Learning From Randomized Simulations: A Review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9038844/) |
| sim-to-sim, sim-to-real | | 한 시뮬레이터에서 학습한 정책을 다른 시뮬레이터로 옮기는 것(sim-to-sim), 실제 로봇으로 옮기는 것(sim-to-real) | 논문 [Sim-to-Real of Humanoid Locomotion Policies via Joint Torque Space Perturbation Injection](https://arxiv.org/html/2504.06585v1) |
| KL divergence | | 두 확률 분포가 얼마나 다른지 나타내는 수. 이 저장소의 보행 학습은 신경망을 업데이트하기 전과 후의 정책이 이 값으로 쟀을 때 목표값(0.01) 근처만큼만 달라지도록 학습률을 조절한다 | Isaac Lab의 학습 설정 `desired_kl` |

## 모방학습과 시범

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 시범 | demonstration | 사람이 로봇을 조종해서 과제를 한 번 해 보인 기록. 논문에서는 "시연"이라고도 쓴다 | 산업일보 기사 [보여주면 따라하는 AI 모방학습 로봇](https://kidd.co.kr/news/236292)("사람이 시범을 보이면"), NVIDIA 한국어 페이지 [로봇 학습](https://www.nvidia.com/ko-kr/use-cases/robot-learning/)("전문가 시연") |
| 모방학습 | imitation learning | 시범에서 사람이 준 명령을 정답으로 삼아, 같은 상황에서 같은 명령을 내도록 정책을 학습시키는 방법 | 위의 NVIDIA 한국어 페이지("모방 학습") |
| ACT | Action Chunking with Transformers | 이 저장소에서 쓴 모방학습 정책. 한 번에 여러 스텝의 관절 목표를 출력한다 | LeRobot 문서 [ACT](https://huggingface.co/docs/lerobot/en/act) |
| 명령 묶음 | action chunk | 정책이 한 번에 출력한 여러 스텝의 명령. 이 저장소의 ACT는 100스텝을 출력한다 | LeRobot의 ACT 설정 `chunk_size`, 위키독스의 LeRobot 글 <https://wikidocs.net/431676>("묶음") |
| 보정 | residual | 다른 정책의 출력에 더하는 작은 값. 원래 정책은 바꾸지 않고 이 값만 강화학습으로 학습한다(residual reinforcement learning) | 논문 [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201), [Residual Policy Learning](https://arxiv.org/abs/1812.06298) |
| 기준 동작 | reference motion | 정책이 따라 하도록 주는 동작. 이 저장소에서는 시범을 시뮬레이션에서 재생해서 얻은 동작이다 | 논문 [DeepMimic](https://arxiv.org/abs/1804.02717)의 reference motion |
| 모방 보상 | imitation reward | 기준 동작과 같이 움직일수록 많이 주는 보상. 이 보상으로 학습하는 방법을 motion tracking이라고도 한다 | 위의 DeepMimic 논문의 imitation reward |
| post-training | | 이미 학습한 정책을 다른 데이터나 다른 방법으로 더 학습시켜 좋게 만드는 일. 한국어 글에서는 "사후 훈련"이라고 쓴다 | NVIDIA 한국어 글 [NVIDIA Isaac GR00T로 휴머노이드 로봇 정책을 엔드투엔드로 개발하는 방법](https://developer.nvidia.com/ko-kr/blog/develop-humanoid-robot-policies-end-to-end-with-nvidia-isaac-gr00t/)("사후 훈련") |
| 데이터 증강 | data augmentation | 가진 데이터를 조금씩 바꿔서 수를 늘리는 것. 이 저장소에서는 시범의 시작 자세와 블록의 위치를 바꿔 다시 재생한다 | 텐서플로 한국어 튜토리얼 [데이터 증강](https://www.tensorflow.org/tutorials/images/data_augmentation?hl=ko) |
| 정규화 | normalization | 값에서 평균을 빼고 표준편차로 나눠서, 크기가 서로 다른 값들을 비슷한 범위로 맞추는 것 | 텐서플로 한국어 문서 [정규화](https://www.tensorflow.org/addons/tutorials/layers_normalizations?hl=ko) |

## 시뮬레이션과 로봇 모델

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 버티는 힘(강성) | stiffness | 관절이 목표 각도에서 벗어났을 때 되돌리려는 힘의 세기. 클수록 단단하게 버틴다 | Isaac Lab의 설정 파일(`params/env.yaml`)의 `stiffness` |
| 움직임을 늦추는 힘(감쇠) | damping | 관절이 빠르게 움직일수록 그 움직임을 줄이는 힘의 세기 | Isaac Lab의 설정 파일의 `damping`, MuJoCo 모델의 관절 속성 `damping` |
| 메시 | mesh | 물체의 겉모양을 작은 삼각형들로 나타낸 것. 화면에 그릴 때와 충돌을 계산할 때 쓴다 | Unity 한국어 매뉴얼("메시"), MuJoCo 모델의 `mesh` |
| 볼록 껍질 | convex hull | 점들을 모두 감싸는 가장 작은 볼록한 모양. MuJoCo는 메시끼리의 충돌을 이 모양으로 계산한다 | MathWorks 한국어 문서 [convhull](https://kr.mathworks.com/help/matlab/ref/polyshape.convhull.html), AWS 한국어 문서 [ST_ConvexHull](https://docs.aws.amazon.com/ko_kr/redshift/latest/dg/ST_ConvexHull-function.html) |
| 지형 | terrain | 로봇이 걷는 바닥의 모양. 이 저장소의 글에서는 "울퉁불퉁한 바닥"처럼 풀어 쓰고, 소스의 이름에 terrain을 쓴다 | Isaac Lab의 `TerrainImporter` |
| 장면 | scene | 시뮬레이션에 놓은 로봇과 물체들의 배치. 이 저장소에서는 블록과 상자의 위치, 관절의 영점, 집게 턱의 마찰까지 묶어서 이렇게 부른다 | MuJoCo Menagerie의 모델마다 있는 `scene.xml`, Isaac Lab의 `InteractiveScene` |
| 역기구학 | inverse kinematics | 손이 가야 할 위치에서 관절의 각도를 계산하는 것 | MathWorks 한국어 문서 [2링크 로봇 팔의 역기구학 유도 및 적용](https://kr.mathworks.com/help/symbolic/derive-and-apply-inverse-kinematics-to-robot-arm.html) |
| Real2Sim | real-to-sim | 실제 환경을 측정해서 시뮬레이션에 같게 만드는 일. sim-to-real의 반대 방향이다 | 논문 [Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation](https://arxiv.org/abs/2403.03949), [Scalable Real2Sim](https://arxiv.org/abs/2503.00370) |
