# so101-robot-systems

SO-101 로봇 팔로 조종 → 기록 → 검사 → 학습 → 로봇에서의 실행 → 평가를 처음부터 끝까지 한 번 실행하고, 결과를 숫자로 기록한 저장소다.

설계와 측정 결과는 [`docs/design.md`](docs/design.md)에 있다.

![시스템 구성: 장비 4곳과 그 사이의 연결 6개](docs/images/system.png)

## 결과

| 단계 | 결과 |
|---|---|
| 조종과 기록 | 30 Hz. 27,802주기 가운데 한 주기의 처리 시간이 33.3 ms를 넘은 것은 0번(평균 6.0 ms, 최대 14.5 ms). 정해진 시각보다 1% 넘게 늦은 주기는 8.2% |
| 수집과 검사 | 시범 56개(31,411프레임). 검사기가 움직임 없는 시범 4개를 찾았고, 49개(15분 23초)를 학습에 썼다 |
| 모터 버스 | STS3215 모터 12개에서 21,600번 읽었고, 모두 요청한 길이로 응답했다 |
| 학습 | ACT 모델. NVIDIA T4 1개에서 60,000스텝을 4시간 46분에 학습(초당 3.5스텝). 손실은 9.331에서 0.072로 내려갔다 |
| 실제 팔 평가 | 블록 위치 5곳에서 모델마다 20번씩 평가. 60,000스텝 모델은 17번 성공(윌슨 95% 구간 64\~95%), 10,000스텝 모델은 10번 성공(30\~70%). 두 평가는 날짜와 조명이 다르다 |

실행 결과의 원본은 [`results/`](results/README.md)에 있고, 한계는 설계서의 "한계와 다음 단계"에 적었다.

## 시뮬레이션

실제 과제의 책상(블록을 놓는 위치 5곳, 상자, 카메라 2대)을 MuJoCo로 옮겼고, 그 위에 과제 환경(Gymnasium)을 만들었다. 블록을 집어 상자에 넣는 에피소드를 실제 평가와 같은 규칙으로 실행하고, 성공을 자동으로 판정한다.

강화학습의 첫 과제는 팔 뻗기(손끝을 목표 위치로 보내고 그 위치에 머물게 하는 과제)다. PPO로 학습한 정책은 고정한 목표 300개에서 마지막 오차가 평균 0.44cm다(기준은 1.5cm 이하). 같은 과제를 SAC로도 학습해서 PPO와 시드 5개씩으로 비교했다. 학습한 스텝의 수를 같게(999,424) 하면 평균 오차는 PPO 0.34\~0.44cm, SAC 0.32\~0.88cm로 차이를 확인할 수 없었다. 남는 차이는 시간(SAC가 30배 넘게 오래 걸린다)과, 줄어든 오차가 다시 튄 구간의 수(PPO 0개, SAC 20개)다. 처음에 SAC를 307,200스텝까지만 학습했을 때는 시드 2개가 기준에 못 미쳤고, 원인은 학습이 부족한 것이었다.

이어서 하이퍼파라미터와 과제 설정을 한 번에 하나씩만 바꿔서 다시 학습했다(PPO 16가지, SAC 10가지, 과제 14가지. 학습 200번). 두 알고리즘 모두 할인율 0.9에서 결과가 가장 좋았다(PPO의 평균 오차가 0.37cm에서 0.18cm로 줄었다). SAC의 오차가 다시 튀는 문제는 할인율 0.9와, 행동 가치 신경망의 학습률 3e-4에서 거의 없어졌다. 할인율 0.9의 SAC는 999,424스텝까지 학습해도 튄 구간이 0개였고, 평균 오차는 0.27\~0.60cm였다. 다만 크게 빗나간 목표(오차 5cm 초과)가 1,500개 가운데 12개로, 비교한 네 그룹 가운데 가장 많았다. 그 가운데 10개에서는 팔이 접혀서 아래팔이 자기 어깨에 닿아 있었다. 틀린 예상과 안 된 것도 적었다. 실행 방법과 결과는 [`reinforcement_learning/README.md`](reinforcement_learning/README.md)에 있다.

![MuJoCo로 옮긴 SO-101과 책상](results/2026-12-23/scene_overview.png)

빌린 GPU(NVIDIA T4) 1개의 Isaac Lab에서는 SO-101 4,096대로 동시에 학습했다. 1초에 315,253스텝을 계산하고, 학습 한 번에 약 2분이 걸린다. Isaac Sim을 설치해서 PhysX로 학습하고 RTX 화면으로 영상을 만드는 것도 실행했다.

SO-101의 손 움직임을 ALLEX 모델(휴머노이드)의 오른팔로 옮기는 모션 리타겟팅도 시뮬레이션에서 돌렸다. 손끝 추적 오차는 스텝의 95%에서 0.040cm 이하다. 자세한 것은 [`teleop_eval/README.md`](teleop_eval/README.md#모션-리타겟팅)에 있다.

시뮬레이션의 SO-101을 키보드로 조종해 시범을 모으는 도구도 만들었다. 시도마다 기록을 남기고, 기록을 검사하고, 남긴 행동을 다시 돌려 같은 결과가 나오는지 본다. 정해 둔 동작대로 키를 누르는 조종자가 블록 자리 다섯 곳에서 모두 블록을 상자에 넣었고, 데스크톱에서 남긴 시도를 다른 PC에서 다시 돌린 값의 차이는 0이다. 사람이 조종한 기록은 아직 없다. 자세한 것은 [`teleop_eval/README.md`](teleop_eval/README.md#키보드-조종)에 있다.

코드를 고친 뒤에도 시뮬레이션의 결과가 그대로인지를 PR마다 자동으로 견주는 회귀 시험도 넣었다. 남겨 둔 시도 다섯 개를 다시 돌리고, 같은 조종자로 처음부터 새로 조종하고, 저장된 팔 뻗기 정책을 다시 평가해 지난 결과와 견준다. 데스크톱과 다른 PC에서 열두 가지가 모두 통과했다. 모터의 이득을 0.1%만 바꿔도 알아챈다. 자세한 것은 [`teleop_eval/README.md`](teleop_eval/README.md#시뮬레이션-회귀-시험)에 있다.

카메라 장면을 복사하지 않고 다른 프로세스로 넘기는 C++ 라이브러리도 만들었다(공유 메모리의 링). 카메라를 읽는 일, 정책을 계산하는 일, 모터에 명령을 보내는 일을 프로세스로 나누려는 것이다. 1920x1080 장면을 다 쓴 때부터 다른 프로세스가 읽을 수 있을 때까지의 p99는 0.41ms이고, 복사하면 4.39ms, 소켓으로 보내면 5.98ms다(데스크톱). 읽는 쪽이 느려도 카메라는 밀리지 않는다(300장 가운데 0장. 소켓은 296장). 자세한 것은 [`teleop_eval/README.md`](teleop_eval/README.md#프로세스-사이의-통신)에 있다.

학습한 정책으로 팔을 움직이는 일을 ROS 2 Jazzy의 노드로 나눠 실제 시간으로 돌렸다. 모터 드라이버와 제어기(ros2_control), 감독(상태 머신), 행동 트리는 C++이고 추론은 Python이다. 드라이버는 가짜 모터와 실제 모터의 바이트로 이야기한다. 목표가 20ms쯤 늦게 닿는 팔에서 카메라만 보는 정책이 블록 자리 다섯 곳에서 50번 가운데 49번 성공했다. 정책이 죽거나 케이블이 빠지는 고장을 일곱 가지로 70번 내자 팔은 길어야 184ms 만에 섰고, 모두 사람 없이 되살아났다. 블록 28개를 넣는 동안 14번 고장을 내도 모두 넣었다. 메시지는 MCAP으로 기록하고, 기록으로 정책의 판단을 다시 해 견준다. 시뮬레이션의 팔이고, 실제 팔에서는 아직 돌리지 않았다. 자세한 것은 [`teleop_eval/ros2/README.md`](teleop_eval/ros2/README.md)에 있다.

실제 과제인 블록을 집어 상자에 넣기도 사람의 시범 없이 PPO로 학습했다. 시드 5개 가운데 4개가, 측정하기 전에 정한 기준(에피소드 300개 가운데 85% 이상, 블록 위치마다 70% 이상 성공)을 통과했다. 이 정책은 블록의 위치를 시뮬레이터에서 직접 받는다. 그래서 이 정책을 teacher로 삼아, 카메라의 이미지와 관절의 값만 받는 student 정책도 학습시켰다(DAgger). 에피소드 300개 가운데 teacher는 299개, 카메라 2대를 쓰는 student는 296\~298개를 성공했다.

실제 팔에서 실행하기 전에 시뮬레이션의 팔을 실제 팔에 맞췄다(Sim2Real). 사람이 조종한 시범의 기록에서 모터의 값을 찾았더니(System ID), 관절이 목표 위치를 버티는 힘(강성)이 로봇 모델에 적힌 값의 63분의 1이었다. 값을 맞추면, 같은 명령을 받은 실제 팔과 시뮬레이션의 팔에서 손끝 위치의 차이가 1.78cm에서 0.34cm로 줄어든다. 로봇 모델의 팔로 학습한 정책은, 기록에 맞춘 팔에서 6.3%만 성공했다. 기록에 맞춘 팔로 다시 학습하면 96.4%, 학습할 때 모터의 값을 무작위로 바꾸면(도메인 랜덤화) 97.3%를 성공했다. 값을 맞추지 않고 무작위로 바꾸기만 하면 8.0%다. 자세한 내용은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#실제-팔의-모터에-맞춰-다시-학습하기)에 있다.

실제 팔에서 처음 실행할 정책은 카메라도 블록도 필요 없는 팔 뻗기다. 기록에 맞춘 팔에서, 실제 팔의 센서로 얻을 수 있는 관측만 써서 다시 학습했다. 마지막에 목표에서 1.5cm 안에 있는 비율이 64.2%에서 98.9%로 올랐다. 정책은 PyTorch 없이 실행할 수 있게 ONNX로 변환하고, 같은 명령을 내는지 확인했다. 실제 팔에서는 아직 실행하지 않았다. 자세한 내용은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#실제-팔에서-실행할-정책-준비하기)에 있다.

정책과 팔 사이에는 안전 장치를 넣었다. 정책이 낸 목표를 스텝마다 확인해서, 그대로 보내거나, 팔이 책상과 자기 몸에 닿지 않게 고쳐서 보내거나, 팔을 멈춘다. 시뮬레이션에서 목표 1,500개로 평가했을 때, 책상이나 자기 몸에 닿은 목표가 44개에서 0개로 줄었고, 도착한 목표는 1,492개에서 1,489개로 거의 같았다. 관절이 막히거나 통신이 끊기는 고장도 넣어서 평가했다. 같은 코드로 실제 팔도 움직일 수 있지만 아직 실행하지 않았다. 자세한 내용은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#정책을-팔에서-실행하는-코드와-안전-장치)에 있다.

실제 팔에서 읽은 각도의 영점은 로봇 모델의 영점과 다르다. 그래서 실제 책상을 내려다본 카메라의 이미지에 시뮬레이션의 팔을 겹쳐 보고, 두 팔이 같아지는 영점과 카메라의 위치를 추정했다(Real2Sim). 손목 회전은 -87.8도, 나머지 관절은 1.5\~5.7도가 달랐다. 추정에 쓰지 않은 이미지에서 두 윤곽 사이의 거리는 1.6픽셀이다(기준 3픽셀 이하). 영점을 모르고 팔 뻗기를 실행하면, 코드는 목표에 닿았다고 계산하지만 실제로 손끝은 2.5cm 떨어져 있다. 그래서 실제 팔을 움직이는 프로그램은 영점 파일이 없으면 시작하지 않는다. 자세한 내용은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#카메라-이미지로-관절의-영점-추정하기)에 있다.

사람이 실제 팔을 조종해서 기록한 시범 49개에서 시작하는 강화학습도 했다. 하나는 시범을 모방하도록 학습한 정책(ACT)은 바꾸지 않고 그 출력에 더하는 작은 보정만 PPO로 학습하는 방법이고, 다른 하나는 시범과 같이 움직일수록 보상을 많이 주는 방법이다. 시범만 모방한 정책은 시범에 없던 위치에서 53.3%를 성공했고, 보정을 더하면 90.0%를 성공했다(시드 다섯 개의 중앙값, 합격 기준 85%).

강화학습의 보상을 사람 대신 언어 모델이 쓰고 고치게도 해 봤다. 공개 모델(Qwen3.5 9B)을 PC의 GPU에서 실행해서, 모델이 보상 코드를 쓰고, 학습을 실행하고, 결과를 읽고 고치게 했다. 학습한 정책을 모터 값이 다른 팔에 맞추는 일도 맡겼다. 두 실험 모두 합격 기준(85%)에 못 미쳤다. 에이전트가 쓴 보상으로 학습한 정책은 0%였고, 다른 팔에 맞춘 정책은 중앙값 72.0%였다. 숨겨 둔 모터 값(버티는 힘(강성) 15.9)은 12\~14로, 가까운 값을 찾았다.

말로 지시하면 수행하게도 했다. "파란 블록을 먼저, 그다음 보라색 블록을 넣어 줘"라고 지시하면, 상위 모델(비전 언어 모델)이 넣을 블록과 순서를 정하고, 강화학습 정책이 그 하위 계층에서 블록을 하나씩 집어 상자에 넣는다. 지시 60개 가운데 59개를 끝까지 수행했다(98.3%, 기준 80%). 시뮬레이션에서 평가했다.

모터에 목표 각도가 아니라 토크를 보내서 팔을 움직이는 제어(중력 보상, 임피던스 제어, 힘 제어)도 구현했다. 학습한 정책이 움직이는 팔의 강성을 100분의 1로 낮춰도, 중력을 보상하면 목표의 98.3%에 닿는다(보상하지 않으면 43.7%).

휴머노이드 H1과 G1, 네 발 로봇 Go2의 평지 보행도 Isaac Lab에서 학습했다. Go2는 처음에 걷지 못했다. 값을 하나씩 바꿔 가며 다섯 번 학습해서 원인(학습이 부족했던 것)을 찾았고, 걷게 했다. 학습한 정책은 다시 학습시키지 않고 MuJoCo의 다른 로봇 모델로 옮겨도 세 로봇 모두 걷는다(sim-to-sim). Go2가 옮기자마자 넘어진 원인은 정책이 아니라, 모델에 적힌 관절의 움직임을 늦추는 힘(감쇠)의 값이었다. 명령이 모터에 40ms 늦게 도착하면 넘어지던 정책은, 학습할 때 지연을 무작위로 넣어 추가로 학습시켜서 고쳤다(G1이 넘어진 비율 95.5% → 0.0%).

평평한 바닥에서만 학습한 정책은 울퉁불퉁한 바닥에서 넘어졌다. 바닥을 조금씩 더 울퉁불퉁하게 하면서 추가로 학습시켜서 고쳤다(높이 차이 8cm에서 G1이 넘어진 비율 23.0% → 0.0%).

휴머노이드 G1이 사람의 동작을 온몸으로 따라 하는 것도 학습했다(MuJoCo Playground). 사람의 모션 캡처를 로봇의 관절 각도로 바꾸고, 균형을 잡으면서 그 동작을 따라 하도록 학습했다. 바닥을 바꾸고 1\~3초마다 밀면서 에피소드 100개로 평가했다. 걷다가 돌아서기와 팔 벌려 뛰기는 100개 모두 끝까지 따라 했다. 살사 춤은 처음에 89개여서 기준(95개)에 못 미쳤다. 원인은 모션 캡처 파일에 적힌 재생 속도였다. 1초에 60프레임으로 찍은 춤에 120프레임이라고 적혀 있어서, 2배 빠른 춤을 학습시켰다. 그 속도로 춤을 출 때 사람에게 필요한 마찰을 계산해서 찾아냈고, 바로잡아 다시 학습시키자 93개가 됐다. 자세한 것은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#사람의-동작을-따라-하는-휴머노이드)에 있다.

손가락이 여럿인 손으로 정육면체를 손 안에서 돌리는 것도 PPO로 학습했다(시뮬레이션). 과제가 공개되어 있는 LEAP 손으로 직접 만든 과제가 맞는지 먼저 확인하고, ALLEX의 오른손(손가락 5개, 모터 15개)에 적용했다. 학습한 정책 9개가 모두 합격 기준(25초에 2바퀴 이상, 떨어뜨린 비율 10% 이하)을 통과했다. ALLEX의 손은 정육면체를 보지 않으면 14.0바퀴, 카메라로 보면 22.7바퀴를 돌렸다(시드 3개의 중앙값). 자세한 것은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md#손가락이-여럿인-손으로-정육면체-돌리기)에 있다.

손의 과제에는 네 가지를 넣었다. 커리큘럼, 정책의 입력에 넣은 주기 신호, 떨어뜨렸을 때의 벌점, 실제로 돌아간 각도로 주는 보상이다. 각각이 얼마나 도움이 됐는지는 하나씩 빼고 다시 학습해서 확인했다. 꼭 필요했던 것은 떨어뜨렸을 때의 벌점 하나였다. 벌점을 빼면 돌리기는 하지만 21\~31%를 떨어뜨렸고, 나머지 세 가지는 빼도 기준을 통과했다.

영상은 첫 화면에 무엇이 정상이고 무엇이 문제인지가 적혀 있고, 초록은 정상, 빨강은 문제다.

![설명이 들어간 영상의 네 화면: 첫 설명, 정상, 문제, 결과](results/how_to_read_the_videos.png)

| | 영상 | 볼 것 |
|---|---|---|
| 정상 | [관절을 하나씩 움직임](results/2026-12-23/joints_one_by_one.mp4) | 화면에 이름이 나온 관절 하나만 움직인다 |
| 정상 | [블록이 상자에 들어갔는지 자동으로 판정](results/2026-12-23/judgment_of_the_block.mp4) | 블록이 상자 안에 들어간 경우만 성공으로 판정한다 |
| 정상 | [PPO로 학습한 정책](results/2026-12-24/reach_ppo/reach_policy.mp4) | 목표 9개에 모두 도착한다 |
| 정상 | [SAC로 학습한 정책(할인율 0.9)](results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_1/reach_policy.mp4) | 목표 9개에 모두 도착한다 |
| 문제 | [집게가 책상에 걸림(PPO)](results/2026-12-24/reach_ppo/episode_88.mp4) | 첫 번째 목표에서 18.62cm 떨어진 곳에 멈춰 있다 |
| 문제 | [아래팔이 자기 어깨에 걸림(SAC)](results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_4/episode_0.mp4) | 세 번째 목표에서 9.55cm 떨어진 곳에 멈춘다 |
| 문제 | [팔이 접힌 채 멈춤(SAC)](results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_3/episode_20.mp4) | 첫 번째 목표에서 14.81cm 떨어진 곳에 멈춘다 |
| 고침 | [학습을 더 하기 전과 후](results/2026-12-24/reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after.mp4) | 왼쪽은 집게가 책상을 누른 채 멈추고, 오른쪽은 목표에 도착한다 |
| 비교 | [PPO의 설정값을 하나씩 바꿈](results/2026-12-25/reach_variants/reach_variants_of_ppo.mp4) | 학습률을 10배로 키우거나 람다를 0으로 하면 목표에 도착하지 못한다 |
| 비교 | [과제 설정을 하나씩 바꿈](results/2026-12-25/reach_variants/reach_variants_of_task.mp4) | 성공했을 때만 보상을 주면 학습이 되지 않는다 |
| 비교 | [SAC의 설정값을 하나씩 바꿈](results/2026-12-25/reach_variants/reach_variants_of_sac.mp4) | 할인율 0.999와 엔트로피 계수 0.2에서 오차가 커진다 |
| 비교 | [블록을 집어 상자에 넣기(PPO)](results/2026-12-27/pick_teacher/block_into_the_box.mp4) | 왼쪽은 블록을 상자에 넣지 못한다. 오른쪽은 네 번 넣고, 블록 위치 5번에서는 들지 못한다 |
| 비교 | [카메라만 보고 블록을 집어 상자에 넣기](results/2026-12-29/pick_student/student_with_and_without_its_cameras.mp4) | 왼쪽은 카메라의 이미지를 보고 블록을 넣는다. 오른쪽은 카메라를 가려서 넣지 못한다 |
| 비교 | [실제 팔의 기록과 두 시뮬레이션을 겹침](results/2026-12-29/real_motors/real_arm_and_two_simulations.mp4) | 초록이 실제 팔이다. 로봇 모델의 모터 값을 쓰면(왼쪽) 두 팔의 위치가 다르고, 기록에서 찾은 값을 쓰면(오른쪽) 겹친다 |
| 고침 | [실제 팔에 맞춘 팔에서 다시 학습](results/2026-12-29/real_motors/the_same_policy_on_two_arms.mp4) | 이전 정책은 기록에 맞춘 팔에서 블록을 넣지 못한다. 다시 학습한 정책은 블록 위치 5곳에서 모두 넣는다 |
| 비교 | [팔 뻗기를 기록에 맞춘 팔에서 다시 학습](results/2026-12-30/reach_on_the_real_motors/before_and_after_on_the_same_arm.mp4) | 두 팔은 같고 정책만 다르다. 왼쪽(이전 정책)은 목표에 도착하지 못하고 그 앞에서 멈추기도 한다. 오른쪽(다시 학습한 정책)은 목표 9개에 모두 도착한다 |
| 비교 | [안전 장치가 없는 팔과 있는 팔](results/2026-12-30/guard_of_the_arm/the_arm_with_and_without_the_guard.mp4) | 왼쪽은 막힌 관절을 계속 밀고 책상과 자기 몸에 닿는다. 오른쪽은 멈추거나 닿지 않게 피해서 움직인다 |
| 비교 | [시범만 모방한 정책과, 그 정책에 강화학습으로 학습한 보정을 더한 정책](results/2026-12-31/learning_from_the_demonstrations/imitation_and_correction.mp4) | 같은 평가 에피소드를 나란히 보여 준다. 먼저 시범만 모방한 정책이 실패한 에피소드 하나를 가까이에서 보여 준다. 왼쪽은 블록을 쥐지 못하고, 보정을 더한 오른쪽은 블록을 상자에 넣는다. 이어서 에피소드 15개를 한 화면에 보여 준다(15개 가운데 왼쪽은 11개, 오른쪽은 13개 성공). 시드 다섯 개 가운데 성공률이 중앙값인 정책이고, 마지막 카드에 다섯 개 모두의 숫자가 있다 |
| 비교 | [시범의 명령을 그대로 재생한 것과, 시범을 따라가도록 학습한 정책](results/2026-12-31/learning_from_the_demonstrations/replay_and_following.mp4) | 먼저 시범의 명령을 그대로 재생했을 때 실패한 에피소드 하나를 가까이에서 보여 준다. 왼쪽은 블록을 쥐지 못하고, 시범을 따라가도록 학습한 오른쪽은 블록을 상자에 넣는다. 이어서 에피소드 15개를 한 화면에 보여 준다(15개 가운데 왼쪽은 7개, 오른쪽은 15개 성공). 시드 다섯 개 가운데 성공률이 중앙값인 정책이고, 마지막 카드에 다섯 개 모두의 숫자가 있다 |
| 비교 | [에이전트가 보상을 쓰고 고친 회차들](results/2026-12-31/agent_that_writes_rewards/work_of_the_agent.mp4) | 에이전트가 쓴 후보가 검사에서 거부되는 회차와 검사를 통과한 후보로 학습한 팔, 그리고 다른 팔에 맞추기 전과 후를 나란히 보여 준다. 마지막 성공률이 중앙값인 정책(36.3% → 72.0%)을 보여 주고, 마지막 카드에 정책 3개의 숫자가 모두 있다 |
| 정상 | [말로 지시하면 세 계층이 나눠서 수행](results/2027-01-02/three_layers/three_layers.mp4) | 지시 3개를 순서대로 수행한다(순서를 정한 지시, 하나만 빼라는 지시, 책상에 없는 블록을 넣으라는 지시). 화면 아래에 상위 모델이 답한 순서와 이유, 검출한 위치, 정책이 하는 일이 나온다. 책상에 없는 블록을 지시하면 팔이 움직이지 않는다. 마지막 카드에 지시 60개의 결과가 있다 |
| 정상 | [SO-101의 손 움직임을 ALLEX의 오른팔로 옮김](results/2026-12-27/retargeting/retargeting_so101_to_allex_explained.mp4) | 두 손이 같은 때 같은 쪽으로 움직인다 |
| 정상 | [키보드 조종의 창과 길잡이](results/2026-12-26/keyboard_teleop/on_another_pc/guide_in_the_window.mp4) | 손이 노란 공(갈 자리)으로 가고, 블록이 상자에 들어가면 아래 띠가 초록이 된다. 키는 사람의 모형이 누른다 |
| 정상 | [남긴 기록만으로 다시 그린 시도](results/2026-12-26/keyboard_teleop/on_another_pc/recorded_attempts_explained.mp4) | 다섯 자리 모두 빨간 블록이 초록 상자에 들어간다 |
| 비교 | [카메라 장면을 복사하지 않고 다른 프로세스로 넘기기](results/2026-12-29/passing_of_pictures/passed_pictures.mp4) | 그냥 읽은 그림은 팔이 어긋나고, 빌려 읽은 그림은 이어져 있다. 읽는 쪽이 느릴 때 링의 카메라는 제때 내고, 소켓의 카메라는 밀린다 |
| 정상 | [ROS 2의 노드와 메시지](results/2026-12-30/arm_on_ros2/videos/nodes_and_messages.mp4) | 정책이 죽으면 '목표' 화살표만 빨강이 되고 나머지는 그대로 온다 |
| 정상 | [모터와 주고받는 바이트](results/2026-12-30/arm_on_ros2/videos/bytes_of_the_motors.mp4) | 한 주기에 묻고, 여섯 답을 받고, 목표를 보낸다. 답이 깨지거나 오지 않으면 그 칸이 빨강이 된다 |
| 비교 | [지연을 셈에 넣기 전과 뒤(ROS 2)](results/2026-12-30/arm_on_ros2/videos/before_and_after.mp4) | 왼쪽은 블록을 밀어 버리고, 오른쪽은 집어 넣는다 |
| 고침 | [고장이 나도 블록을 끝까지 넣기](results/2026-12-30/arm_on_ros2/videos/recovery.mp4) | 오른쪽 위가 빨강이 되면 팔이 그 자리에 서고, 사람 없이 되살아나 블록을 넣는다 |
| 고침 | 고장 일곱: [정책이 죽음](results/2026-12-30/arm_on_ros2/videos/policy_dies.mp4), [정책이 굳음](results/2026-12-30/arm_on_ros2/videos/policy_freezes.mp4), [위쪽 카메라](results/2026-12-30/arm_on_ros2/videos/top_camera_stops.mp4), [손목 카메라](results/2026-12-30/arm_on_ros2/videos/wrist_camera_stops.mp4), [모터 하나](results/2026-12-30/arm_on_ros2/videos/motor_falls_silent.mp4), [케이블](results/2026-12-30/arm_on_ros2/videos/cable_is_pulled.mp4), [뜨거운 모터](results/2026-12-30/arm_on_ros2/videos/motor_gets_hot.mp4) | 고장 난 순간 아래의 흰 줄이 평평해진다(팔이 섰다) |
| 정상 | [감독의 다섯 상태](results/2026-12-30/arm_on_ros2/videos/every_state_of_the_system.mp4) | 되살리는 중(빨강)과 사람을 기다림(주황)에서는 팔이 서 있다 |
| 정상 | [고장 뒤의 행동 트리](results/2026-12-30/arm_on_ros2/videos/tree_after_a_fault.mp4) | 준비하는 잎부터 다시 하고 두 번째에 넣는다 |
| 정상 | [정책이 보는 것](results/2026-12-30/arm_on_ros2/videos/what_the_policy_sees.mp4) | 작은 그림 두 장만 보고 블록을 집는다 |
| 비교 | [카메라의 지연을 찾아 빼기](results/2026-12-30/arm_on_ros2/videos/delay_of_the_camera.mp4) | 지연을 모르면 테두리가 팔보다 앞서 가고, 빼면 겹친다 |
| 비교 | [기록으로 판단을 다시 하기](results/2026-12-30/arm_on_ros2/videos/decisions_made_again.mp4) | 같은 정책이면 차이가 모두 0이고, 다른 정책이면 빨강이 된다 |
| 정상 | [휴머노이드 H1의 평지 걷기](results/2026-12-26/locomotion/runs/h1_video/h1_explained.mp4) | 명령한 속도(초록)와 실제 속도(파랑)의 화살표가 겹친다 |
| 정상 | [휴머노이드 G1의 평지 걷기](results/2026-12-26/locomotion/runs/g1_video/g1_explained.mp4) | 위와 같다 |
| 정상 | [휴머노이드 G1이 사람의 동작 따라 하기: 걷다가 돌아서기](results/2026-12-30/g1_follows_a_person/g1_follows_a_person_36_02.mp4) | 가운데 로봇은 관절 각도만 받아서 넘어지고, 오른쪽 로봇은 사람과 같은 자세로 서서 움직인다 |
| 정상 | [휴머노이드 G1이 사람의 동작 따라 하기: 팔 벌려 뛰기와 몸통 비틀기](results/2026-12-30/g1_follows_a_person/g1_follows_a_person_13_29.mp4) | 위와 같다 |
| 비교 | [살사 춤: 2배 빠를 때와 속도를 바로잡은 뒤](results/2027-01-01/salsa_right_speed/salsa_wrong_speed_and_right_speed.mp4) | 앞부분은 같은 춤을 두 속도로 재생한 것이고, 뒷부분은 그 춤을 학습한 두 로봇이다. 속도를 바로잡은 뒤에는 밀면서 평가한 에피소드 100개 가운데 93개를 끝까지 따라 한다(기준 95개) |
| 정상 | [ALLEX의 오른손으로 정육면체 돌리기](results/2026-12-31/cube_on_the_hands/allex/cube_on_the_hand_of_allex.mp4) | 오른쪽 손에서 정육면체의 색이 계속 바뀌고, 돈 바퀴 수가 늘어난다. 왼쪽은 무작위로 움직이는 손이다 |
| 정상 | [LEAP 손으로 정육면체 돌리기](results/2026-12-31/cube_on_the_hands/leap/cube_on_the_hand_of_leap.mp4) | 위와 같다 |
| 고침 | [네 발 로봇 Go2의 학습 300번과 1,000번](results/2026-12-27/go2_locomotion/go2_before_and_after_explained.mp4) | 왼쪽은 제자리에 서 있고, 오른쪽은 명령대로 걷는다 |
| 고침 | [같은 보행 정책을 두 시뮬레이터에서 실행](results/2026-12-31/walk_in_mujoco/walk_in_mujoco.mp4) | 왼쪽의 Go2는 모델에 적힌 값 하나 때문에 넘어지고, 그 값을 고친 오른쪽은 걷는다 |
| 고침 | [명령이 모터에 40ms 늦게 도착할 때, 추가 학습 전과 후](results/2027-01-01/walk_with_delay/walk_with_delay.mp4) | 걸으라고 준 속도와 출발 상태는 같다. 왼쪽(추가 학습 전)은 비틀거리다 넘어지고, 오른쪽(추가 학습 후)은 걷는다 |
| 고침 | [높이 차이가 최대 8cm인 바닥에서, 추가 학습 전과 후](results/2027-01-01/walk_on_bumps/walk_on_bumps.mp4) | 걸으라고 준 속도와 출발 상태는 같다. 왼쪽(울퉁불퉁한 바닥에서 추가 학습하기 전의 정책)은 넘어지고, 오른쪽(추가 학습한 후의 정책)은 걷는다 |
| 비교 | [토크로 움직이는 ALLEX의 오른팔](results/2026-12-27/torque_control/torque_control_of_the_allex_arm.mp4) | 중력 보상을 끄면 팔이 떨어지고, 켜면 그 위치에 떠 있다. 버티는 힘(강성)이 약한 제어는 벽을 약하게 누르고, 버티는 힘(강성)이 센 제어는 세게 누른다 |
| 비교 | [같은 정책, 강성 100분의 1](results/2026-12-27/torque_control/reach_policy_through_a_torque_controller.mp4) | 중력을 보상한 쪽만 목표에 도착한다 |
| 확인 | [Isaac Lab에서 학습한 SO-101](results/2026-12-25/isaac_lab/runs/video/isaaclab_reach_policy_explained.mp4) | 팔 16대가 떨지 않고 움직인다. 목표가 그려지지 않아 도착했는지는 기록의 숫자로 확인한다 |
| 확인 | [Isaac Sim의 PhysX로 학습한 Franka](results/2026-12-26/isaac_sim/runs/franka_reach_video_from_kit/franka_reach_explained.mp4) | 손끝이 목표에서 5cm 안에 들어가면 성공으로 끝나고 처음 자세로 돌아간다 |
| 확인 | [Isaac Sim의 블록 쌓기 장면](results/2026-12-26/isaac_sim/runs/so101_stack_physx_in_kit_video/so101_stack_explained.mp4) | 명령(action)을 무작위로 준다. 쌓지 못하는 것이 정상이다 |

![팔 뻗기의 학습 곡선: PPO와 SAC, 시드 5개씩, 같은 999,424스텝](results/2026-12-24/reach_ppo_and_sac_at_equal_steps/ppo_and_sac.png)

![PPO의 설정값을 하나씩 바꾼 학습 곡선. 검은색이 기본값](results/2026-12-25/reach_variants/variants_of_ppo.png)

## 폴더

| 폴더 | 내용 |
|---|---|
| `so101/` | 실행 도구: 상태 읽기, 카메라, 조종, 기록, 데이터셋 검사, 학습, 실행과 평가. 실행 방법은 [`so101/README.md`](so101/README.md) |
| `reinforcement_learning/` | 시뮬레이션 환경과 강화학습: SO-101과 책상을 MuJoCo로 옮긴 장면, 그 위의 과제 환경(자동 판정), 팔 뻗기와 블록 집어 넣기의 학습, 하이퍼파라미터와 과제 설정을 하나씩 바꾼 비교, 실제 팔의 기록에서 모터의 값 찾기, 카메라의 이미지로 카메라의 위치와 관절의 영점 추정하기. 실행 방법은 [`reinforcement_learning/README.md`](reinforcement_learning/README.md) |
| `teleop_eval/` | 키보드 조종: 시뮬레이션의 SO-101을 키보드로 움직여 시범을 모으고, 기록을 검사하고, 다시 돌려 확인한다. 시뮬레이션 회귀 시험: 지난 결과를 남겨 두고 PR마다 다시 해서 견준다. 모션 리타겟팅: SO-101의 손 움직임을 ALLEX 모델의 오른팔로 옮기고 오차와 계산 시간을 잰다. 프로세스 사이의 통신: 카메라 장면을 복사하지 않고 다른 프로세스로 넘기는 C++ 라이브러리([`picture_ring/`](teleop_eval/picture_ring/README.md)). ROS 2: 모터 드라이버, 제어기, 추론을 노드로 나눠 팔을 실제 시간으로 움직인다. 고장이 나면 팔이 스스로 서고, 감독(상태 머신)이 되살리고, 행동 트리가 하던 일을 다시 한다. 모두 MCAP으로 기록하고, 기록으로 정책의 판단을 다시 해 본다([`ros2/`](teleop_eval/ros2/README.md)). 쓰는 법은 [`teleop_eval/README.md`](teleop_eval/README.md) |
| `tools/` | 코드 규칙 검사기(`check_code_rules.py`), C++와 ROS 2의 검사를 차례로 돌리는 스크립트(`check_the_cpp_code.sh`, `check_the_ros2_code.sh`), 변경 기록에서 릴리즈의 글을 꺼내는 도구(`notes_of_a_release.py`) |
| `tests/` | 장치 없이 도는 테스트 |
| `docs/` | 설계서(`design.md`), 코드 규칙(`coding-rules.md`), 표현과 이름의 기준(`style_guide.md`), 용어 사전(`glossary.md`), 결정 기록(`decisions/`) |
| `results/` | 실행 결과의 원문 |

## 장비

| 장비 | 역할 |
|---|---|
| 데스크톱(WSL2 Ubuntu 24.04) | 스크립트 실행, 테스트, 분석 |
| Jetson Orin Nano Super 8GB | 팔 2대와 카메라 2대 연결: 조종, 기록, 모델 실행, 평가 |
| GPU 서버(빌림) | 학습 |

팔과 카메라를 Jetson에 연결하는 이유는 `docs/decisions/0002-robot-host.md`, Jetson에서 LeRobot을 컨테이너로 실행하는 이유는 `docs/decisions/0004-jetson-containers.md`에 있다.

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

새 터미널에서는 `source .venv/bin/activate`를 먼저 실행한다. 테스트와 검사만 실행할 때는 `pip install -e ".[dev]"`로 충분하다. 시뮬레이션의 테스트까지 실행할 때는 `pip install -e ".[rl,dev]"`로 설치하고 `bash reinforcement_learning/fetch_so101_model.sh`로 로봇 모델을 내려받는다.

## 개발 규칙

- 변경을 넣는 차례(브랜치, PR, 리뷰, 릴리즈)는 [`CONTRIBUTING.md`](CONTRIBUTING.md)에, 판마다 바뀐 것은 [`CHANGELOG.md`](CHANGELOG.md)에 있다.
- 모든 변경은 브랜치에서 작업해 PR로 올리고, CI의 `test`(Python), `cpp`(C++), `ros2`(ROS 2)가 모두 통과한 뒤 squash로 병합한다.
- main에는 직접 push할 수 없다. 규칙은 `.github/rulesets/main-protection.json`에 있다.
- 글과 이름을 쓰는 기준은 [`docs/style_guide.md`](docs/style_guide.md)에, 이 저장소에서 쓰는 전문용어의 뜻은 [`docs/glossary.md`](docs/glossary.md)에 있다.
- 코드 규칙은 [`docs/coding-rules.md`](docs/coding-rules.md)에 있다. PR을 올리기 전에 아래 다섯 가지가 통과해야 한다. 마지막 것은 시뮬레이션 회귀 시험이다. C++ 코드를 고쳤으면 `bash tools/check_the_cpp_code.sh`도, ROS 2의 꾸러미를 고쳤으면 `bash tools/check_the_ros2_code.sh`도 돌린다.

```bash
ruff check . && ruff format --check . && python tools/check_code_rules.py so101 tests tools reinforcement_learning teleop_eval && pytest \
  && PYTHONPATH=reinforcement_learning python teleop_eval/check_the_regression_of_the_simulation.py
```
