# so101: 실행 도구

SO-101 팔 2대(리더, 팔로워)와 카메라 2대는 Jetson에 연결되어 있다. 이 폴더의 스크립트는 데스크톱(WSL2)에서 실행하고, SSH로 Jetson과 학습 서버에 일을 시킨다. Jetson과 학습 서버에는 이 저장소를 두지 않는다. 그쪽에서 도는 Python 파일은 실행할 때마다 SSH로 보낸다.

설계와 측정 결과는 `docs/design.md`, 실행 결과의 원문은 `results/`에 있다.

## 준비

명령과 안내문은 이 폴더가 `~/so101_state`에 있다고 보고 쓰여 있다. 아래처럼 복사해 실행한다.

```bash
mkdir -p ~/so101_state && cp so101/* ~/so101_state/
```

접속 정보(Jetson의 사용자 이름과 주소, 학습 서버의 주소와 키 복사본)와 실행 결과는 `~/so101_state` 안에 생긴다. 저장소에는 넣지 않는다.

| 필요한 것 | 내용 |
|---|---|
| Jetson | JetPack 6.2, Docker, LeRobot 0.7.0 이미지(`lerobot-jetson:0.7.0-jp6.2`), 캘리브레이션을 마친 팔 2대, USB 카메라 2대 |
| 데스크톱 | bash, ssh, python3. Jetson과 같은 공유기 |
| 학습 서버 | NVIDIA 드라이버 580.65 이상인 GPU 1개. 나머지는 스크립트가 설치한다 |

## 명령

실행 위치는 모두 데스크톱의 터미널이다. 위에서 아래로 한 번씩 하면 수집 → 학습 → 실행 → 평가가 한 바퀴 돈다.

| 순서 | 명령 | 하는 일 | 팔의 움직임 |
|---|---|---|---|
| 1 | `bash so101_state_run.sh` | Jetson, 보드, 모터, 카메라의 상태를 읽고 모터 버스의 읽기를 잰다 | 없음(읽기 명령만 보냄) |
| 2 | `bash so101_cameras_run.sh` | 두 카메라의 화면을 브라우저로 보며 위 카메라와 손목 카메라를 정한다 | 없음 |
| 3 | `bash so101_teleop_run.sh [cameras]` | 리더로 팔로워를 조종하고 제어 주기를 잰다. 기록은 하지 않는다 | 사람이 조종 |
| 4 | `bash so101_record_run.sh trial` | 시험 기록 2개를 찍고 검사한다 | 사람이 조종 |
| 5 | `bash so101_record_run.sh main` | 본 기록을 10개씩 같은 데이터셋에 이어 찍고 검사한다 | 사람이 조종 |
| 6 | `bash so101_train_run.sh go` | 데이터셋 복사 → 서버 설치와 GPU 시험 → 올리기와 읽기 시험 → 학습 시작 | 없음 |
| 7 | `bash so101_train_run.sh status` | 학습의 스텝, loss, 속도, 남은 시간, 체크포인트를 읽는다 | 없음 |
| 8 | `bash so101_train_run.sh fetch [스텝]` | 체크포인트와 기록을 데스크톱으로 내려받는다 | 없음 |
| 9 | `bash so101_eval_run.sh [스텝] [시도 수]` | 모델을 실제 팔에서 돌리고 시도마다 성공과 실패를 적는다 | 팔이 스스로 움직임 |

그 밖의 명령: `so101_record_run.sh fresh`(본 기록을 새로 시작. 찍어 둔 것은 다른 이름으로 옮김), `so101_record_run.sh check <이름>`(검사만), `so101_train_run.sh stop | again | forget`(멈춤, 새 회차로 다시 시작, 접속 정보 지움), `so101_fetch_run.sh`(Jetson의 데이터셋을 데스크톱으로 복사).

## 파일

| 파일 | 도는 곳 | 역할 |
|---|---|---|
| `jetson_connect.sh` | 데스크톱 | Jetson의 주소를 찾고 접속 하나를 열어 둔다. 다른 스크립트가 불러 쓴다 |
| `jetson_launch.py` | Jetson(호스트와 컨테이너) | 보드와 카메라를 찾아 LeRobot 컨테이너를 띄운다. 기록할 때는 키 보호 장치를 끼운다 |
| `remote_read_state.py` | Jetson | 상태와 모터 버스를 읽는다. PING, READ, SYNC READ만 보낸다 |
| `summarize_state.py`, `roles_from_state.py` | 데스크톱 | 읽은 상태를 요약하고, 어느 보드가 어느 팔의 것인지 정한다 |
| `camera_view_page.html` | Jetson의 컨테이너가 내보냄 | 카메라 화면을 보는 페이지 |
| `record_guide.sh`, `rollout_guide.sh` | 데스크톱 | LeRobot의 로그를 읽어 지금 할 일을 한 줄로 알린다 |
| `dataset_check.py` | Jetson의 컨테이너 | 기록한 데이터셋을 읽기 전용으로 검사한다 |
| `train_connect.sh`, `train_server_setup.sh`, `train_server_status.sh`, `train_read_one_frame.py`, `train_status_text.py` | 데스크톱, 학습 서버 | 서버 접속, 설치와 GPU 시험, 올린 데이터셋 읽기 시험, 진행 요약 |
| `eval_summary.py` | 데스크톱 | 성공률, 윌슨 95% 구간, 자리별 성공 수를 낸다 |
| `windows_clipboard.sh` | 데스크톱(WSL) | 결과를 윈도우 클립보드에 넣는다 |

## 지키는 것

- 스크립트는 Jetson의 시스템 설정을 바꾸지 않는다. 팔과 카메라는 실행할 때마다 지워지는 컨테이너(`docker run --rm`) 안에서만 연다.
- 지우는 대신 옮긴다. 기록을 새로 시작하면 찍어 둔 데이터셋은 다른 이름의 폴더로 옮겨진다. 학습 서버에서는 아무것도 지우지 않는다.
- 데이터셋과 모델을 장비 사이에서 복사할 때마다 양쪽 파일 전체의 sha256을 비교한다.
- 화면에 찍는 결과에서는 Jetson의 사용자 이름과 주소, 학습 서버의 주소를 가린다.
- 스크립트가 실행 중에 이 폴더에 만드는 파일(`out/`, `results/`, `jetson_user.txt`, `jetson_first_address.txt`, `last_found_address.txt`, `train_server.txt`, `train_key.pem`)에는 주소, 사용자 이름, 서버 접속 키가 들어 있다. 저장소의 `.gitignore`가 이 파일들을 막는다.
- 팔이 스스로 움직이는 명령(9번)은 시작 전에 멈추는 방법을 알린다: Ctrl+C를 누르면 팔이 시작 자세로 돌아간 뒤 멈춘다.
