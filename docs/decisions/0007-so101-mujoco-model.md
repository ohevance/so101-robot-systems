# 0007. SO-101의 MuJoCo 모델은 MuJoCo Menagerie의 것을 커밋으로 고정해 받아 쓴다

- 날짜: 2026-12-23
- 결정: 시뮬레이션의 SO-101은 MuJoCo Menagerie의 `robotstudio_so101`(Apache-2.0)을 쓴다. 저장소에 넣지 않고 `reinforcement_learning/fetch_so101_model.sh`가 정해 둔 커밋(0b8773a)으로 받으며, 받은 `so101.xml`의 sha256이 기록과 다르면 멈춘다. MuJoCo는 4.2.0으로 고정한다.

## 근거

1. SO-101의 MuJoCo 모델은 두 곳에 있다. 팔을 만든 곳의 저장소(TheRobotStudio/SO-ARM100의 `Simulation/SO101`)와 MuJoCo Menagerie(`robotstudio_so101`)이고, 뒤의 것은 앞의 `so101_new_calib.xml`에서 만들어졌다(Menagerie의 README).
2. Menagerie의 모델은 팔과 그리퍼에 단순한 도형의 충돌 모양을 더했고 그리퍼의 접촉 설정을 물건 집기에 맞췄다. 블록을 집는 과제는 그리퍼와 블록의 접촉이 결과를 정한다.
3. 손목 카메라(`wrist_cam`)가 모델에 들어 있다. 실제 팔의 wrist 카메라에 해당한다.
4. 관절의 이름(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper)이 실제 팔에서 읽은 모터의 이름(`results/2026-12-12/01_state_and_bus_reads.txt`)과 같다.
5. 모델 파일이 바뀌면 같은 코드로도 결과가 달라진다. 커밋과 sha256을 고정하면 어느 판으로 낸 결과인지가 남는다. 메시 파일이 19MB라 저장소에는 넣지 않는다.

## 조건

- 구동기의 게인(kp 998.22, kv 2.731)은 모델 파일이 서보의 P 게인을 16으로 가정해 계산한 값이다. 실제 팔과 맞는지는 System ID에서 재서 고친다. (2026-12-29에 쟀다. 맞지 않았다: [0015](0015-motors-of-the-simulated-arm-come-from-the-real-records.md))
- 로봇의 색은 모델의 노랑이다(실제 팔은 보라). 카메라 화면을 쓰는 단계에서 맞춘다.
- 모델을 새 커밋으로 올릴 때는 `fetch_so101_model.sh`의 커밋과 sha256을 함께 바꾸고 테스트를 다시 돌린다.

## 확인 결과

- 2026-12-23, 데스크톱(WSL2 Ubuntu 24.04, Python 3.12.3): mujoco 4.2.0 설치, 모델의 sha256 일치, 테스트 13개 통과, 물리 계산 1초에 184,734스텝. 원문은 `results/2026-12-23/01_table_scene_check.txt`.
- 데스크톱에서 그린 그림 세 장은 다른 PC에서 그린 그림과 픽셀 하나까지 같았다(ImageMagick `compare -metric AE`의 결과 0).
