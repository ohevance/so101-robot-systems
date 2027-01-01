# 도는 팔의 기록 하나

정책 `both_seed_1`이 블록 하나를 집어 상자에 넣는 동안의 메시지를 모두 남긴 것이다(MCAP, 13초, 약 0.7MB). CI가 PR마다 이 기록으로 두 가지를 본다.

| 보는 것 | 도구 | 어긋나면 |
|---|---|---|
| 기록이 온전하고 제어기가 제 규칙을 지켰는가 | `check_the_recording.py` | 검사하는 코드나 메시지의 뜻이 달라졌다 |
| 같은 것을 보여 주면 정책이 그때와 같은 목표를 내는가 | `replay_the_decisions.py` | 추론하는 코드나 정책이 달라졌다 |

목표는 1e-6rad까지 다른 것을 봐준다. CPU의 명령어 집합이 다르면 마지막 자리가 달라져 많게는 1.1e-7rad 차이가 났다. 사람이 느끼지 못하는 것은 물론이고, 모터의 눈금 하나(1.5e-3rad)의 만 분의 일이다.

## 새로 남기는 때와 방법

메시지의 정의를 바꾸면 이 파일은 더 읽히지 않는다. 추론을 일부러 바꿨을 때도 새로 남긴다. 무엇을 왜 바꿨는지를 PR에 적는다. 까닭 없이 달라졌다면 기록이 아니라 코드를 본다.

저장소의 폴더에서:

```bash
policy=results/2026-12-29/pick_student/students/both_seed_1/student.pt
SO101_RECORDS_PICTURES=true bash teleop_eval/ros2/put_the_blocks_into_the_box.sh <새 폴더> "$policy" 1
cp <새 폴더>/recording/* teleop_eval/baseline_of_the_running_arm/
bash tools/check_the_ros2_code.sh recording
```
