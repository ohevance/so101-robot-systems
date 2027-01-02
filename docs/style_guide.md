# 표현과 이름의 기준

이 저장소의 글과 이름을 쓰는 기준이다.

- 글: 문서(README, 결정 기록, 결과 설명), PR의 본문, 소스의 주석, 프로그램이 화면에 출력하는 글, 영상의 자막, 그래프의 글자
- 이름: 소스의 변수, 함수, 클래스, 상수, 파일, 실행 옵션, 결과 표의 열

전문용어의 뜻은 [용어 사전](glossary.md)에 있다. 이름의 꼴과 길이처럼 도구가 검사하는 규칙은 [코드 규칙](coding-rules.md)에 있다. 이 기준을 정한 이유와 버린 대안은 [결정 기록](decisions/0030-write-plain-korean-and-name-with-domain-terms.md)에 있다.

이 기준을 정하기 전에 쓴 글과 이름은 서로 import하는 파일끼리 묶어 차례로 바꾸고 있다. 아직 바꾸지 않은 파일에는 옛 이름이 남아 있다.

## 글

1. **가장 쉬운 말로, 사람이 말하듯이 쓴다.** 옆 사람에게 말로 설명한다고 생각하고 쓴다. 소리 내어 읽었을 때 어색하면 다시 쓴다.
2. **없는 표현을 만들지 않는다.** "지연을 섞어 배운다"가 아니라 "학습할 때 지연을 무작위로 넣는다"라고 쓴다.
3. **줄인 말보다 풀어 쓴 말을 쓴다.** "속도 오차"가 아니라 "명령한 속도와 실제 속도의 차이"라고 쓴다.
4. **읽는 사람이 뜻을 되물을 말은 쓰지 않는다.** 전문용어는 용어 사전에 있는 것만 쓴다. 용어 사전에 있는 용어는 그대로 쓰고, 없는 말은 쉬운 말로 풀어 쓴다.
5. **ROS 2와 강화학습의 용어는 우리말 뒤 괄호 안에 영어를 적는다.** 명령(action), 관측(observation), 보상(reward), 정책(policy), 에피소드(episode), 토픽(topic), 노드(node)처럼 쓴다. 한 문서 안에서는 그 용어가 처음 나오는 곳에 한 번만 적는다.
6. **번역투를 쓰지 않는다.** 주어와 목적어를 분명히 쓴다. 영어 문장의 어순을 그대로 옮기지 않는다. "고를 가장 거친 바닥을 조금씩 늘린다"가 아니라 "처음에는 평평한 바닥에서 시작하고, 학습이 진행되면서 바닥을 조금씩 더 울퉁불퉁하게 한다"라고 쓴다.
7. **낱말 하나로 끝내지 않고, 무엇이 어떻게 되는지 문장으로 쓴다.** "60ms는 남는다"가 아니라 "지연이 60ms일 때는 아직 합격 기준(5%)보다 많이 넘어진다"라고 쓴다.
8. **표현을 고칠 때 숫자와 내용은 바꾸지 않는다.**

### 자주 쓰는 표현

| 쓰지 않는 말 | 쓰는 말 |
|---|---|
| 배우다, 배운 정책 | 학습하다, 학습한 정책 |
| 이어서 배우다 | 이미 학습한 정책에서 시작해 추가로 학습하다(추가 학습) |
| 재다 | 측정하다(길이, 시간, 힘처럼 숫자를 재는 일), 평가하다(정책이 얼마나 잘하는지 확인하는 일) |
| 견주다 | 비교하다 |
| 까닭 | 원인, 이유 |
| 셈하다 | 계산하다 |
| 빠르기 | 속도 |
| 빠르기의 차이, 속도 오차 | 명령한 속도와 실제 속도의 차이 |
| 행동(정책이 내는 값) | 명령(action) |
| 속도 명령 | 로봇에게 걸으라고 준 속도(앞뒤, 좌우, 회전). 짧게는 "명령한 속도" |
| 행동이 늦게 닿는다 | 명령이 모터에 늦게 도착한다(지연) |
| 지연을 섞어 배운다 | 학습할 때 지연을 0\~60ms 사이에서 무작위로 넣는다 |
| 앞에서 낸 행동 셋을 보여 준다 | 직전에 보낸 명령 3개를 정책의 입력에 넣는다 |
| 뽑다, 아무렇게나 | 무작위로 고르다, 무작위로 |
| 밀기 | 걷는 도중에 로봇을 미는 것 |
| 시작, 다시 세우다 | 출발, 다시 출발시키다 |
| 가치의 신경망, 정책의 신경망 | 크리틱(critic), 액터(actor) |
| 무게(신경망과 보상의) | 가중치 |
| 그물, 부딪힘 | 메시(mesh), 충돌 |
| 가운데값 | 중앙값 |
| 기준을 지키다 | 기준을 통과하다("기준에 못 미치다"는 그대로 쓴다) |
| 돌리다 | 실행하다 |
| 되풀이하다(기록된 명령을) | 재생하다 |
| 본보기 | 따라 할 기준 동작(reference). 짧게는 "기준 동작" |
| 보정을 얹다, 보정이 쌓이다 | 보정을 더하다, 보정이 누적되다 |
| 어림하다 | 추정하다(기록에서 계산해 낼 때), 측정하다(사진에서 잴 때) |
| 자리(블록과 상자의) | 위치 |
| 둘레 | 주변 |
| 시도(평가에서) | 에피소드 |
| 보상을 짜다 | 보상을 설계하다 |
| 견줄 것 | 비교 대상 |
| 안(에이전트가 쓴 보상과 설정) | 후보(candidate) |
| 때(과제를 나눈) | 단계 |
| 몫 | 비율 |
| 폭(넣을 수 있는 값의) | 범위 |
| 도구를 부르다 | 도구를 호출하다 |
| 받지 않다(코드나 도구 호출을) | 거부하다 |
| 가르치다, 이어서 가르치다 | 학습시키다, 추가로 학습시키다 |
| 짚어 주다 | 알려 주다 |
| 커튼 뒤의 팔 | 모터 값을 에이전트에게 알려 주지 않는 팔 |
| 물음(언어 모델에게) | 요청 |
| 세 층, 위층, 아래층 | 세 계층, 상위 모델, 하위 계층 |
| 부탁(팔에게 말로 시키는 것) | 지시(instruction) |
| 찾기(이미지에서 블록을) | 검출 |
| 네모(언어 모델이 답한) | 경계 상자(bounding box) |
| 그림(카메라가 찍은) | 이미지. 결과를 그린 그래프는 그대로 "그림"이라고 쓴다 |
| 차례 | 순서 |
| 적다(언어 모델이) | 답하다 |
| 정해 둔 모양의 답 | JSON 스키마에 맞춘 답(구조화된 출력) |
| 층 사이의 약속 | 계층 사이의 인터페이스 |
| 층을 잇다 | 계층을 연결하다, 하위 계층으로 통합하다 |
| 알아듣다 | 이해하다 |
| 묶음(신경망을 업데이트할 때의), 반복(PPO의), 자르는 폭 | 미니배치, 반복(epoch), 클리핑 범위 |
| 엔트로피의 덤 | 엔트로피 보너스 |
| 신경망을 한 번 고치다 | 신경망을 한 번 업데이트하다 |
| 벌(환경을 세는 말), 벌(보상에서 빼는 값) | 개, 벌점 |
| 바꿔 가며 배우다 | 무작위로 바꾸면서 학습하다 |
| 맞춘 팔 | 기록에 맞춘 팔 |
| 앞의 정책 | 이전 정책 |
| 떨어진 시드 | 기준에 못 미친 시드 |
| 구별되지 않다 | 차이를 확인하지 못하다 |
| 틈을 지키다 | 틈이 남게 하다 |
| 도는 시간, 도는 코드 | 실행 시간, 실행하는 코드 |
| 실행하는 법, 쓰는 법 | 실행 방법 |
| 사진(카메라가 찍은) | 이미지 |
| 답을 아는 사진, 답 | 정답을 아는 이미지, 정답 |
| 사진에서 찾은 값 | 이미지로 추정한 값 |
| 어긋난 거리 | 윤곽 사이의 거리 |
| 받침(팔이 놓인) | 팔의 밑동 |
| 용수철 | 스프링 |
| 식의 값 | 이론값 |
| 토크를 걸다 | 토크를 보내다 |
| 무게를 받치다 | 중력을 보상하다, 무게를 버티다 |
| 점수(정책을 시험한 결과) | 평가 결과 |
| 성공으로 끝난 몫 | 성공률 |
| 나란히 놓고 견주다 | 비교하다 |
| 설명을 붙이다(영상에) | 설명을 넣다 |
| 옮기다(사람의 동작을 로봇으로) | 로봇의 동작으로 바꾸다(모션 리타겟팅) |
| 디딘 발 | 바닥을 딛고 있는 발 |
| 발자국(로봇이 디딜) | 발을 디딜 위치 |
| 바닥에 잠기다 | 바닥 아래로 내려가다 |
| 드는 마찰 | 필요한 마찰 계수 |
| 1초에 60장 | 1초에 60프레임 |
| 어긋남 | 차이 |
| 보통의 MuJoCo | 일반 MuJoCo |
| 박자(정책에게 주는) | 주기 신호(phase) |
| 벌(떨어뜨렸을 때 깎는 보상) | 벌점 |
| 벌(동시에 계산하는 것) | 환경 |
| 물리를 두 배 촘촘하게 셈하다 | 물리 계산의 시간 간격을 절반으로 줄이다 |
| 모델 그대로의 손 | 원래 모델의 손 |
| 아무렇게나 움직이다 | 무작위로 움직이다 |
| 읽은 빠르기 | 센서로 읽은 속도 |

다음 풀어 쓴 말은 그대로 쓴다: 버티는 힘(강성), 움직임을 늦추는 힘(감쇠).

## 이름

1. **분야에서 쓰는 영어 단어로 짓는다.** policy, action, observation, reward, episode, checkpoint, curriculum, terrain, delay, stiffness, damping처럼 Isaac Lab, Gymnasium, MuJoCo, PyTorch 같은 도구가 이미 쓰는 단어를 쓴다. 그 도구를 아는 사람이 설명 없이 읽을 수 있어야 한다.
2. **단위와 좌표계를 이름 끝에 붙인다.** `duration_s`, `velocity_error_mps`, `terrain_height_m`, `heading_rad`(코드 규칙 1-1).
3. **함수는 동사로 시작한다.** `load_policy`, `run_episode`, `save_checkpoint`(코드 규칙 7-1).
4. **클래스는 명사다. 문장으로 짓지 않는다.** `EpisodeResult`, `SimulationSettings`(코드 규칙 7-3).
5. **참과 거짓은 is, has, uses, adds로 시작한다.** `has_fallen`, `is_standing`, `adds_sensor_noise`(코드 규칙 7-2).
6. **관사와 전치사로 길게 잇지 않는다.** `of_the`, `that_are`, `to_the`를 빼고 꾸미는 명사를 앞에 둔다. `speed_of_a_push`가 아니라 `push_velocity_mps`다.
7. **줄임말을 쓰지 않는다.** `obs`가 아니라 `observation`이다. 단위(`s`, `ms`, `mps`, `rad`)는 줄여 쓴다(코드 규칙 7-4).
8. **코드를 위에서 아래로 글처럼 읽을 수 있어야 한다.** 주석이 없어도 이름만으로 무엇을 하는지 알 수 있게 짓는다.

### 단어를 고른 이유

| 쓰지 않는 단어 | 쓰는 단어 | 이유 |
|---|---|---|
| teach | train | 신경망을 학습시키는 일을 train이라고 한다. Isaac Lab에서 학습을 시작하는 명령도 `isaaclab train`이다 |
| try | evaluate | 학습한 정책이 얼마나 잘하는지 확인하는 일을 evaluate라고 한다 |
| a walk(한 번 걷기) | episode | 출발해서 끝날 때까지의 한 번의 시도를 강화학습에서 episode라고 한다 |
| what the policy sees | observation | 정책이 입력으로 받는 값의 이름이다. Gymnasium과 Isaac Lab이 쓴다 |
| stand up, start again | reset | 에피소드를 처음 상태로 되돌리는 함수의 이름이다(Gymnasium의 `env.reset()`) |
| move | step | 시뮬레이션을 한 스텝 진행하는 함수의 이름이다(Gymnasium의 `env.step()`, MuJoCo의 `mj_step`) |
| side by side(로봇 여러 대) | parallel environment | 로봇 여러 대를 동시에 시뮬레이션하는 것을 이렇게 부른다 |
| ground with bumps | uneven terrain | 보행 로봇 분야에서는 바닥의 모양을 terrain이라고 한다. Isaac Lab도 terrain이라고 쓴다 |
| miss | error | 목표값과 실제값의 차이를 error라고 한다 |
| share | rate, fraction, ratio, probability | 비율의 종류에 따라 나눠 쓴다: 넘어진 비율은 `fall_rate`, 전체 가운데 일부는 `fraction`, 두 값의 비는 `ratio` |
| way | method | 학습 방법은 method라고 한다 |
| draw | plot | 그래프를 그리는 일을 plot이라고 한다(matplotlib의 `plot`) |
| make the video | render | 시뮬레이션의 장면을 그림이나 영상으로 만드는 일을 render라고 한다(MuJoCo의 `Renderer`) |
| picture | image, figure | 그림 데이터는 image(PIL의 `Image`), 그래프 한 장은 figure(matplotlib의 `Figure`)다 |
| what was learned, go on from | checkpoint, load | 학습 도중의 신경망을 저장한 파일을 checkpoint라고 하고, 그것을 읽는 일을 load라고 한다 |
| networks(신경망 둘) | actor critic | 명령을 정하는 신경망(actor)과 지금 상태가 얼마나 좋은지 예측하는 신경망(critic)을 함께 부르는 이름이다 |
| folder | directory | 파이썬과 리눅스에서는 directory라고 한다(`Path.is_dir()`) |
| request(팔에게 말로 시키는 것) | instruction | 로봇에게 말로 준 지시를 instruction이라고 한다. VLA 모델을 설명하는 한국어 문서에서도 "자연어 지시(instruction)"라고 쓴다 |
| upper layer(이미지를 보는 모델) | planner, vision-language model | 무엇을 어떤 순서로 할지 정하는 부분을 planner라고 한다(Gondola 논문의 high-level planning). 그 아래에서 모터를 움직이는 부분은 lower layers라고 묶어 부른다 |
| finder | detector | 이미지에서 물체의 위치를 찾는 일을 object detection, 그 일을 하는 부분을 detector라고 한다 |
| square(모델이 답한 네모) | bounding box | 이미지에서 물체를 둘러싸는 사각형의 이름이다. 모델에게 준 JSON 스키마의 항목 이름(`box_2d`)은 평가를 실행했을 때의 것이어서 그대로 두었다 |

### 보기: 같은 코드의 이전과 이후

보행 코드의 일부다. 짧게 보이려고 형 표시와 나머지 필드는 뺐다.

이전:

```python
@dataclass(frozen=True)
class ThingsThatAreChanged:
    speed_of_a_push: float = 0.0
    steps_of_delay: int = 0
    has_noisy_sensors: bool = False


def walk_once(body, policy, seed, look_at=None) -> EndOfAWalk:
    random_numbers = numpy.random.default_rng(seed)
    body.stand_up(random_numbers)
    command = CommandToWalk(body.robot, random_numbers)
```

이후:

```python
@dataclass(frozen=True)
class SimulationSettings:
    push_velocity_mps: float = 0.0
    action_delay_steps: int = 0
    adds_sensor_noise: bool = False


def run_episode(simulation, policy, seed, on_step=None) -> EpisodeResult:
    random_generator = numpy.random.default_rng(seed)
    simulation.reset(random_generator)
    velocity_command = VelocityCommand(simulation.robot, random_generator)
```

## 이름을 바꿀 때

- 이름만 바꾸는 PR과 동작을 바꾸는 PR을 나눈다(코드 규칙 6-4). 이름만 바꾸는 PR의 종류는 `refactor`다([`CONTRIBUTING.md`](../CONTRIBUTING.md)).
- 바꾸기 전과 후의 코드를 같은 시드로 실행해 결과가 같은지 확인하고, 그 결과를 PR에 적는다.
- 결과 표의 열 이름은 코드와 함께 바꾼다. 값, 파일 이름, 폴더 이름, 조건의 이름은 바꾸지 않는다.
- 실행할 때 화면에 출력된 기록(`screen.txt`)은 고치지 않는다.
