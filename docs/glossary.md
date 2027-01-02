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
| 비대칭 액터-크리틱 | asymmetric actor-critic | 액터에는 실제 로봇에서 알 수 있는 값만 주고, 크리틱에는 시뮬레이션만 아는 값까지 주는 방법. 크리틱은 학습할 때만 쓰므로 실제 로봇에서 그 값을 몰라도 된다 | 논문 [Asymmetric Actor Critic for Image-Based Robot Learning](https://arxiv.org/abs/1710.06542) |
| 가중치 | weight | 신경망 안에 들어 있는 숫자들. 학습은 이 숫자들을 바꾸는 일이다. 보상 항목에 곱하는 수도 가중치라고 한다 | 위키독스의 PyTorch 글 [모델 저장과 체크포인트](https://wikidocs.net/461316)("모델의 가중치를 저장합니다") |
| PPO | Proximal Policy Optimization | 이 저장소에서 보행 정책과 팔의 정책을 학습시키는 데 쓴 강화학습 알고리즘. 신경망을 한 번 업데이트할 때 정책이 조금만 바뀌도록 제한한다 | Isaac Lab의 학습 설정(`params/agent.yaml`의 `algorithm`이 `PPO`) |
| SAC | Soft Actor-Critic | 지금까지의 경험을 모두 저장해 두고 무작위로 골라 다시 학습하는 강화학습 알고리즘. 보상뿐 아니라 명령의 무작위성도 함께 크게 해서 탐색을 계속하게 한다 | Stable-Baselines3의 `SAC`, CleanRL의 `sac_continuous_action.py` |
| 할인율 | discount factor | 나중에 받을 보상을 지금의 보상보다 얼마나 작게 칠지 정하는 수. 0.9이면 한 스텝 뒤의 보상을 90%로 계산한다. 기호는 γ(감마)다 | Stable-Baselines3의 `PPO` 설정값 `gamma`("Discount factor") |
| 어드밴티지, GAE | advantage, generalized advantage estimation | 어떤 명령의 결과가 평소보다 얼마나 좋았는지 나타내는 값이 어드밴티지다. GAE는 그 값을 계산하는 방법이고, 람다(λ)는 몇 스텝 뒤의 결과까지 반영할지 정한다 | Stable-Baselines3의 `PPO` 설정값 `gae_lambda` |
| 클리핑 | clipping | PPO에서 신경망을 한 번 업데이트할 때, 정책이 정해진 범위보다 많이 바뀐 만큼은 학습에 반영하지 않는 것 | Stable-Baselines3의 `PPO` 설정값 `clip_range` |
| 엔트로피 | entropy | 정책이 내는 명령이 얼마나 무작위인지 나타내는 수. 엔트로피가 클 때 주는 추가 보상이 엔트로피 보너스이고, 그 크기를 정하는 수가 엔트로피 계수다 | Stable-Baselines3의 `PPO` 설정값 `ent_coef`("Entropy coefficient") |
| 에포크 | epoch | 모은 데이터 전체로 한 번 학습하는 것. PPO에서는 방금 모은 데이터로 학습을 몇 번 반복할지가 에포크의 수다 | Stable-Baselines3의 `PPO` 설정값 `n_epochs`, CleanRL의 `update_epochs` |
| 미니배치, 배치 | minibatch, batch | 신경망을 한 번 업데이트할 때 쓰는 데이터의 묶음 | Stable-Baselines3의 `PPO` 설정값 `batch_size`("Minibatch size"), CleanRL의 `num_minibatches` |
| 행동 가치 | action value, Q value | 이 상태에서 이 명령을 냈을 때 앞으로 받을 보상을 모두 합한 값의 예측 | MathWorks 한국어 문서 [정책 및 가치 함수](https://kr.mathworks.com/help/reinforcement-learning/policies-and-value-functions.html) |
| 버퍼 | replay buffer | SAC에서 지금까지의 경험을 저장하는 곳 | Stable-Baselines3의 `ReplayBuffer` |
| 타깃 신경망 | target network | 행동 가치를 학습할 때 정답을 계산하는 데 쓰는 신경망. 학습하는 신경망의 가중치를 조금씩만 따라가게 해서 정답이 갑자기 바뀌지 않게 한다 | Stable-Baselines3의 `SAC` 설정값 `tau`, `target_update_interval`("update the target network") |
| 학습률 | learning rate | 신경망을 한 번 업데이트할 때 가중치를 얼마나 크게 바꿀지 정하는 수 | Isaac Lab의 학습 설정 `learning_rate` |
| 커리큘럼 학습 | curriculum learning | 쉬운 조건에서 시작해 조금씩 어렵게 하면서 학습시키는 방법 | 논문 [Robust Humanoid Walking on Compliant and Uneven Terrain with Deep Reinforcement Learning](https://arxiv.org/pdf/2504.13619)의 "Curriculum Learning" 절 |
| 도메인 랜덤화 | domain randomization | 학습할 때마다 로봇과 환경의 값(무게, 마찰, 모터의 값)을 조금씩 바꾸는 방법. 실제 로봇이 시뮬레이션과 조금 달라도 동작하게 하려는 것이다 | 논문 [Robot Learning From Randomized Simulations: A Review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9038844/) |
| sim-to-sim, sim-to-real | | 한 시뮬레이터에서 학습한 정책을 다른 시뮬레이터로 옮기는 것(sim-to-sim), 실제 로봇으로 옮기는 것(sim-to-real) | 논문 [Sim-to-Real of Humanoid Locomotion Policies via Joint Torque Space Perturbation Injection](https://arxiv.org/html/2504.06585v1) |
| KL divergence | | 두 확률 분포가 얼마나 다른지 나타내는 수. 이 저장소의 보행 학습은 신경망을 업데이트하기 전과 후의 정책이 이 값으로 쟀을 때 목표값(0.01) 근처만큼만 달라지도록 학습률을 조절한다 | Isaac Lab의 학습 설정 `desired_kl` |
| 주기 신호 | phase | 걸음이나 손가락처럼 반복되는 동작에서, 지금이 한 주기의 어느 시점인지 정책에게 알려 주는 입력. 사인과 코사인 값으로 준다 | Unitree의 강화학습 코드 [`g1_env.py`](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/g1/g1_env.py)의 `phase`, `sin_phase`, `cos_phase` |
| 절제 연구 | ablation study | 구성 요소를 하나씩 빼고 다시 학습한 뒤, 빼지 않은 것과 비교해서 그 요소가 얼마나 도움이 되는지 확인하는 실험 | Ultralytics 한국어 용어집 [Ablation Study](https://www.ultralytics.com/ko/glossary/ablation-study)("절제 연구") |
| 상위 계층, 하위 계층 | high level, low level | 일을 여러 계층으로 나눴을 때, 무엇을 할지 정하는 쪽이 상위 계층이고 그것을 받아서 모터를 움직이는 쪽이 하위 계층이다. 이 저장소에서는 비전 언어 모델이 계획을 세우는 상위 모델(planner)이고, 검출과 강화학습 정책이 하위 계층이다 | 논문 [Gondola: Grounded Vision Language Planning for Robotic Manipulation](https://arxiv.org/abs/2506.11261)(high-level planning, low-level control). 한국어 논문 [잠수함 어뢰기만전술을 위한 다중 하위 계층 에이전트 기반 계층적 강화학습](https://d2j16w31g89z0j.cloudfront.net/site/2025s/abs/0267-DQUNW.pdf)에서도 "상위 계층", "하위 계층"이라고 쓴다 |

## 모방학습과 시범

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 시범 | demonstration | 사람이 로봇을 조종해서 과제를 한 번 해 보인 기록. 논문에서는 "시연"이라고도 쓴다 | 산업일보 기사 [보여주면 따라하는 AI 모방학습 로봇](https://kidd.co.kr/news/236292)("사람이 시범을 보이면"), NVIDIA 한국어 페이지 [로봇 학습](https://www.nvidia.com/ko-kr/use-cases/robot-learning/)("전문가 시연") |
| 모방학습 | imitation learning | 시범에서 사람이 준 명령을 정답으로 삼아, 같은 상황에서 같은 명령을 내도록 정책을 학습시키는 방법 | 위의 NVIDIA 한국어 페이지("모방 학습") |
| teacher, student | teacher, student | 시뮬레이션에서만 알 수 있는 값까지 받아서 먼저 학습한 정책이 teacher이고, 실제 로봇에서 얻을 수 있는 값만 받아서 teacher가 내는 명령을 따라 내도록 학습한 정책이 student다 | 논문 [Learning-based legged locomotion; state of the art and future perspectives](https://arxiv.org/pdf/2406.01152)의 "Privileged Learning" 절 |
| 특권 정보 | privileged information | 시뮬레이션에서는 바로 알 수 있지만 실제 로봇에서는 얻을 수 없는 값. 블록의 정확한 위치와 접촉이 그 예다 | 논문 [Learning by Cheating](https://arxiv.org/abs/1912.12294) |
| DAgger | Dataset Aggregation | student가 직접 움직이고, 그 상태마다 teacher가 낼 명령을 정답으로 기록해서 학습 데이터에 계속 추가하는 모방학습 방법 | 논문 [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686) |
| ACT | Action Chunking with Transformers | 이 저장소에서 쓴 모방학습 정책. 한 번에 여러 스텝의 관절 목표를 출력한다 | LeRobot 문서 [ACT](https://huggingface.co/docs/lerobot/en/act) |
| 명령 묶음 | action chunk | 정책이 한 번에 출력한 여러 스텝의 명령. 이 저장소의 ACT는 100스텝을 출력한다 | LeRobot의 ACT 설정 `chunk_size`, 위키독스의 LeRobot 글 <https://wikidocs.net/431676>("묶음") |
| 보정 | residual | 다른 정책의 출력에 더하는 작은 값. 원래 정책은 바꾸지 않고 이 값만 강화학습으로 학습한다(residual reinforcement learning) | 논문 [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201), [Residual Policy Learning](https://arxiv.org/abs/1812.06298) |
| 기준 동작 | reference motion | 정책이 따라 하도록 주는 동작. 이 저장소에서는 시범을 시뮬레이션에서 재생해서 얻은 동작이다 | 논문 [DeepMimic](https://arxiv.org/abs/1804.02717)의 reference motion |
| 모방 보상 | imitation reward | 기준 동작과 같이 움직일수록 많이 주는 보상. 이 보상으로 학습하는 방법을 motion tracking이라고도 한다 | 위의 DeepMimic 논문의 imitation reward |
| post-training | | 이미 학습한 정책을 다른 데이터나 다른 방법으로 더 학습시켜 좋게 만드는 일. 한국어 글에서는 "사후 훈련"이라고 쓴다 | NVIDIA 한국어 글 [NVIDIA Isaac GR00T로 휴머노이드 로봇 정책을 엔드투엔드로 개발하는 방법](https://developer.nvidia.com/ko-kr/blog/develop-humanoid-robot-policies-end-to-end-with-nvidia-isaac-gr00t/)("사후 훈련") |
| 데이터 증강 | data augmentation | 가진 데이터를 조금씩 바꿔서 수를 늘리는 것. 이 저장소에서는 시범의 시작 자세와 블록의 위치를 바꿔 다시 재생한다 | 텐서플로 한국어 튜토리얼 [데이터 증강](https://www.tensorflow.org/tutorials/images/data_augmentation?hl=ko) |
| 정규화 | normalization | 값에서 평균을 빼고 표준편차로 나눠서, 크기가 서로 다른 값들을 비슷한 범위로 맞추는 것 | 텐서플로 한국어 문서 [정규화](https://www.tensorflow.org/addons/tutorials/layers_normalizations?hl=ko) |

## 언어 모델과 에이전트

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 언어 모델 | large language model, LLM | 아주 많은 글로 학습해서, 받은 글에 이어질 글을 만들어 내는 신경망. "대규모 언어 모델"을 줄여 쓴 말이다. 이 저장소에서는 PC에서 실행할 수 있는 공개 모델을 쓴다 | Google 머신러닝 단기집중과정 한국어판 [LLM: 대규모 언어 모델이란 무엇인가요?](https://developers.google.com/machine-learning/crash-course/llm/transformers?hl=ko) |
| 프롬프트 | prompt | 언어 모델에게 주는 글. 이 저장소에서는 과제, 쓸 수 있는 도구, 지켜야 할 한도를 적는다 | Oracle 한국어 문서 [대규모 언어 모델이란 무엇인가?](https://www.oracle.com/kr/artificial-intelligence/large-language-model/) |
| 에이전트 | agent | 목표를 받은 언어 모델이 도구를 스스로 골라 호출하면서 여러 단계의 일을 해 나가게 만든 프로그램 | IBM 한국어 문서 [AI 에이전트란 무엇인가요?](https://www.ibm.com/kr-ko/topics/ai-agents) |
| 도구 호출 | tool calling, function calling | 언어 모델이 글로 답하는 대신 "이 도구를 이 인자로 실행해 달라"고 요청하는 것. 실행은 우리 코드가 하고, 결과를 글로 돌려준다 | Ollama 문서 [Tool calling](https://docs.ollama.com/capabilities/tool-calling), IBM 한국어 튜토리얼 [Ollama를 통한 도구 호출](https://www.ibm.com/kr-ko/think/tutorials/local-tool-calling-ollama-granite) |
| 보상 설계 | reward design | 과제를 잘할수록 보상이 커지도록 보상 함수를 만드는 일. 언어 모델에게 보상 코드를 쓰게 한 연구로 Eureka가 있다 | 논문 [Eureka: Human-Level Reward Design via Coding Large Language Models](https://arxiv.org/abs/2310.12931) |
| 추상 구문 트리 | abstract syntax tree, AST | 코드를 문법 요소의 나무 구조로 나타낸 것. 이 저장소에서는 에이전트가 쓴 코드에 허용한 문법만 있는지 검사하는 데 쓴다 | 파이썬 한국어 문서 [ast — 추상 구문 트리](https://docs.python.org/ko/3.9/library/ast.html) |
| 비전 언어 모델 | vision-language model, VLM | 이미지와 글을 함께 입력으로 받아서 글로 답하는 언어 모델. 이 저장소에서는 책상의 이미지와 지시를 보고, 상자에 넣을 블록과 순서를 답하는 상위 모델로 쓴다 | Ultralytics 한국어 용어집 [비전 언어 모델 (VLM)](https://www.ultralytics.com/ko/glossary/vision-language-model-vlm) |
| 구조화된 출력 | structured output | 언어 모델의 답을 미리 정한 JSON 스키마에 맞춰서 받는 것. 답에서 값을 꺼내는 코드가 답의 모양 때문에 실패하지 않는다 | Google Gemini API 한국어 문서 [구조화된 출력](https://ai.google.dev/gemini-api/docs/structured-output?hl=ko) |
| 지시 | instruction | 로봇에게 할 일을 말로 알려 주는 문장. "파란 블록을 상자에 넣어 줘" 같은 것이다. "자연어 지시"라고도 쓴다 | 위키독스 드론 & 로봇 사전 [VLA: Vision-Language-Action](https://wikidocs.net/315181) |

## 컴퓨터 비전

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 객체 검출 | object detection | 이미지에서 물체가 어디에 있는지 찾는 일. 이 저장소에서는 위쪽 카메라의 이미지에서 블록의 위치와 방향을 구하는 일이고, 짧게 '검출'이라고 쓴다 | MathWorks 한국어 문서 [객체 검출](https://kr.mathworks.com/help/vision/object-detection.html) |
| 경계 상자 | bounding box | 이미지에서 물체를 둘러싸는 사각형. 왼쪽, 위, 오른쪽, 아래의 좌표로 나타낸다 | MathWorks 한국어 문서 [객체 검출](https://kr.mathworks.com/help/vision/object-detection.html) |

## 시뮬레이션과 로봇 모델

| 용어 | 영어 | 뜻 | 쓰는 곳 |
|---|---|---|---|
| 버티는 힘(강성) | stiffness | 관절이 목표 각도에서 벗어났을 때 되돌리려는 힘의 세기. 클수록 단단하게 버틴다 | Isaac Lab의 설정 파일(`params/env.yaml`)의 `stiffness` |
| 움직임을 늦추는 힘(감쇠) | damping | 관절이 빠르게 움직일수록 그 움직임을 줄이는 힘의 세기 | Isaac Lab의 설정 파일의 `damping`, MuJoCo 모델의 관절 속성 `damping` |
| 감쇠비 | damping ratio | 스프링처럼 되돌아가는 움직임이 얼마나 빨리 멈추는지를 나타내는 값. 1이면 목표를 지나치지 않고 멈추고, 1보다 작으면 목표를 지나쳤다가 돌아온다 | MathWorks 문서 [Joint-Space Motion Model](https://www.mathworks.com/help/robotics/ug/joint-space-motion-model.html) |
| 중력 보상 | gravity compensation | 팔의 무게 때문에 관절에 걸리는 토크를 계산해서, 그만큼을 모터가 더 내게 하는 것. 팔이 자기 무게로 처지지 않는다 | 한국어 논문 [기어유닛 기반 중력보상장치를 갖는 머니퓰레이터](https://koreascience.kr/article/JAKO201409739052527.pdf)("중력보상") |
| 임피던스 제어 | impedance control | 손을 밀었을 때 스프링과 감쇠기로 연결된 것처럼 밀려났다가 돌아오게 하는 제어. 스프링의 강성을 정해서, 물건에 닿을 때의 힘을 조절한다 | 한국어 논문 [6축 머니퓰레이터를 이용한 임피던스 제어 기반의 원형 펙 조립](https://koreascience.kr/article/JAKO201111034722425.pdf)("임피던스 제어", "힘제어") |
| 메시 | mesh | 물체의 겉모양을 작은 삼각형들로 나타낸 것. 화면에 그릴 때와 충돌을 계산할 때 쓴다 | Unity 한국어 매뉴얼("메시"), MuJoCo 모델의 `mesh` |
| 볼록 껍질 | convex hull | 점들을 모두 감싸는 가장 작은 볼록한 모양. MuJoCo는 메시끼리의 충돌을 이 모양으로 계산한다 | MathWorks 한국어 문서 [convhull](https://kr.mathworks.com/help/matlab/ref/polyshape.convhull.html), AWS 한국어 문서 [ST_ConvexHull](https://docs.aws.amazon.com/ko_kr/redshift/latest/dg/ST_ConvexHull-function.html) |
| 지형 | terrain | 로봇이 걷는 바닥의 모양. 이 저장소의 글에서는 "울퉁불퉁한 바닥"처럼 풀어 쓰고, 소스의 이름에 terrain을 쓴다 | Isaac Lab의 `TerrainImporter` |
| 장면 | scene | 시뮬레이션에 놓은 로봇과 물체들의 배치. 이 저장소에서는 블록과 상자의 위치, 관절의 영점, 집게 턱의 마찰까지 묶어서 이렇게 부른다 | MuJoCo Menagerie의 모델마다 있는 `scene.xml`, Isaac Lab의 `InteractiveScene` |
| 역기구학 | inverse kinematics | 손이 가야 할 위치에서 관절의 각도를 계산하는 것 | MathWorks 한국어 문서 [2링크 로봇 팔의 역기구학 유도 및 적용](https://kr.mathworks.com/help/symbolic/derive-and-apply-inverse-kinematics-to-robot-arm.html) |
| Real2Sim | real-to-sim | 실제 환경을 측정해서 시뮬레이션에 같게 만드는 일. sim-to-real의 반대 방향이다 | 논문 [Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation](https://arxiv.org/abs/2403.03949), [Scalable Real2Sim](https://arxiv.org/abs/2503.00370) |
| System ID | system identification | 실제 로봇을 움직인 기록에서, 모터의 값처럼 시뮬레이션에 넣을 값을 찾는 일. 한국어 문서에서는 "시스템 식별"이라고 쓴다 | MathWorks 한국어 문서 [System Identification Toolbox 시작하기](https://kr.mathworks.com/help/ident/getting-started-1.html) |
| ONNX | Open Neural Network Exchange | 신경망을 저장하는 공개 파일 형식. PyTorch로 학습한 정책을 이 형식으로 변환하면 PyTorch가 없는 기기에서도 ONNX Runtime으로 실행할 수 있다 | PyTorch의 `torch.onnx.export()`, [ONNX Runtime](https://onnxruntime.ai/docs/) |
| 이차 계획법 | quadratic programming, QP | 정해진 조건을 모두 지키는 값 가운데, 원하는 값과의 차이(제곱의 합)가 가장 작은 값을 찾는 계산 | MathWorks의 [`quadprog`](https://mathworks.com/help/optim/ug/quadprog.html)("Quadratic programming") |
| 순열 검정 | permutation test | 두 그룹의 값을 섞어서 다시 나누는 모든 경우를 계산해, 관찰한 차이가 우연히도 얼마나 자주 나오는지 구하는 방법 | SciPy의 `scipy.stats.permutation_test()` |
| 정상 상태 오차 | steady-state error | 명령이 더 바뀌지 않고 시간이 충분히 지난 뒤에도 남아 있는, 목표값과 실제값의 차이. 이 저장소에서는 관절이 멈춰 있을 때 명령한 각도에서 벗어난 각도로 측정한다 | IT위키 [정상 상태 오차](https://itwiki.kr/w/정상_상태_오차) |
| (1+1) 진화 전략 | (1+1) evolution strategy, (1+1)-ES | 지금까지 가장 좋았던 값을 무작위로 조금 바꿔 보고, 더 좋으면 그 값으로 옮겨 가는 탐색 방법. 좋아지면 바꾸는 크기를 키우고, 좋아지지 않으면 줄인다 | 논문 [Global Convergence of the (1+1) Evolution Strategy](https://arxiv.org/abs/1706.02887) |
