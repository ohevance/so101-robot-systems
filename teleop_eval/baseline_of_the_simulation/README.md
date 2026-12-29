# 시뮬레이션 회귀 시험의 기준

회귀 시험(`teleop_eval/check_the_regression_of_the_simulation.py`와 `tests/test_regression_checks_of_the_table_task.py`)이 견주는 지난 결과다.

| 파일 | 무엇인가 |
| --- | --- |
| `attempt_0001.npz` ~ `attempt_0005.npz` | 정해 둔 동작의 조종자가 블록 자리 1~5에서 블록을 집어 상자에 넣은 시도. 스텝마다의 키의 명령, 관절 목표, 행동, qpos, qvel, 관측, 판정이 들어 있다 |
| `attempts.csv` | 시도마다 한 줄인 표(자리, 결과, 스텝 수) |
| `session.json` | 이 시도들을 남긴 세션의 기록 |

저장된 정책의 기준은 이 폴더가 아니라 `results/2026-12-24/reach_ppo`에 있다(`policy.pt`와 그날의 평가 표 `evaluation_of_the_reach_policy.csv`).

## 기준을 새로 남기는 때와 방법

고친 것이 결과를 바꾸려는 것이었을 때만 새로 남긴다(예: 조종의 속도를 바꿨다, 장면을 고쳤다). 무엇을 왜 바꿨는지를 PR에 적는다. 까닭 없이 달라졌다면 기준이 아니라 코드를 본다.

저장소의 폴더에서:

```
python teleop_eval/teleoperate_the_table_task.py --operator script --output-folder <새 폴더> --successes 5
python teleop_eval/check_the_recorded_attempts.py --folder <새 폴더>
python teleop_eval/replay_the_recorded_attempts.py --folder <새 폴더>
```

검사와 다시 돌리기가 통과하면 `<새 폴더>`의 파일들로 이 폴더의 파일들을 바꾼다. `PYTHONPATH`에 `teleop_eval`과 `reinforcement_learning`이 있어야 한다.
