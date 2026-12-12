# results: 실행 결과의 원문

`so101/`의 스크립트가 실행을 끝낼 때 찍는 결과 구역(`== 확인`부터 `== 끝`까지)을 그대로 모은 폴더다. Jetson의 사용자 이름과 주소는 스크립트가 가려서 찍고, 보드의 일련번호는 여기에 넣을 때 가렸다. 숫자를 읽는 법과 판단은 `docs/design.md`에 있다.

## 2026-12-12

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `01_state_and_bus_reads.txt` | 10:57 | `so101_state_run.sh` | Jetson과 팔의 상태, 모터 12개의 설정, 모터 버스 읽기 21,600번과 경계 조건의 응답 |
| `02_teleoperation_arm_only.txt` | 11:15 | `so101_teleop_run.sh` | 팔만 조종할 때의 제어 주기 |
| `03_trial_record.txt` | 16:27 | `so101_record_run.sh trial` | 시험 기록 2개와 검사 |
| `04_record_interrupted_while_saving.txt` | 17:05 | `so101_record_run.sh main` | 저장 도중에 중단한 실행. 시범이 저장되지 않음 |
| `05_record_stopped_by_an_empty_episode.txt` | 17:32 | `so101_record_run.sh main` | 저장 중에 누른 키 때문에 다음 시범이 프레임 없이 끝나 멈춘 실행(`docs/decisions/0005-recording-key-guard.md`) |
| `06_record_episodes_06_to_15.txt` ~ `10_record_episodes_46_to_55.txt` | 18:09~19:07 | `so101_record_run.sh main` | 키 보호 장치를 끼운 본 수집 5번. 마지막 파일의 검사가 데이터셋 전체(시범 56개)의 결과다 |
