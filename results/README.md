# results: 실행 결과의 원문

`so101/`의 스크립트가 실행을 끝낼 때 찍는 결과 구역(`== 확인`부터 `== 끝`까지)을 그대로 모은 폴더다. Jetson의 사용자 이름과 주소는 스크립트가 가려서 찍고, 보드의 일련번호는 여기에 넣을 때 가렸다. 숫자를 읽는 법과 판단은 `docs/design.md`에 있다. 표의 "명령"은 `so101/`의 스크립트 이름이고, 그 스크립트가 Jetson과 학습 서버에서 실행한 명령(`docker run`, `lerobot-teleoperate`, `lerobot-record`, `lerobot-train`, `lerobot-rollout`)은 `docs/design.md`의 부록에 옵션까지 적었다.

## 영상(`.mp4`)

영상은 모두 2026-12-27에 다시 만들었다. 영상만 보고 무엇이 정상이고 무엇이 문제인지 알 수 있게 하려는 것이다. 처음 만든 영상은 커밋 `226f508`에 있다.

- 첫 화면에 무엇을 하는 영상인지, 정상이면 어떻게 보이는지, 문제이면 어떻게 보이는지, 어디를 볼지가 적혀 있다.
- 초록은 정상, 빨강은 문제, 파랑은 하는 중이다.
- 마지막 화면에 결과가 적혀 있다.
- 팔 뻗기의 영상은 저장된 정책을 `make_the_explained_videos_of_the_reach_policies.py`로 다시 돌려 그렸다. 책상에 닿은 채 버티는 에피소드는 끝의 거리가 아래의 기록과 조금 다르다(SAC 시드 4의 에피소드 2에서 27.30cm와 27.25cm, 22.73cm와 22.53cm). 판정은 같다.
- 2026-12-23의 영상 2개는 처음에 만든 영상에 `add_video_explanation.py`로 설명을 넣은 것이다.
- 그 뒤에 넣는 영상도 같은 규칙으로 만든다. `2026-12-26/keyboard_teleop/`의 영상은 2026-12-29에 만들었다.

## 2026-12-12

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `01_state_and_bus_reads.txt` | 10:57 | `so101_state_run.sh` | Jetson과 팔의 상태, 모터 12개의 설정, 모터 버스 읽기 21,600번과 경계 조건의 응답 |
| `02_teleoperation_arm_only.txt` | 11:15 | `so101_teleop_run.sh` | 팔만 조종할 때의 제어 주기 |
| `03_trial_record.txt` | 16:27 | `so101_record_run.sh trial` | 시험 기록 2개와 검사 |
| `04_record_interrupted_while_saving.txt` | 17:05 | `so101_record_run.sh main` | 저장 도중에 중단한 실행. 시범이 저장되지 않음 |
| `05_record_stopped_by_an_empty_episode.txt` | 17:32 | `so101_record_run.sh main` | 저장 중에 누른 키 때문에 다음 시범이 프레임 없이 끝나 멈춘 실행(`docs/decisions/0005-recording-key-guard.md`) |
| `06_record_episodes_06_to_15.txt` \~ `10_record_episodes_46_to_55.txt` | 18:09\~19:07 | `so101_record_run.sh main` | 키 보호 장치를 끼운 본 수집 5번. 마지막 파일의 검사가 데이터셋 전체(시범 56개)의 결과다 |
| `11_train_start_stopped_at_copy.txt` | 19:17 | `so101_train_run.sh go` | 데이터셋을 데스크톱으로 복사하다 멈춘 실행(컨테이너가 만든 영상 파일을 읽지 못함) |
| `12_train_start.txt` | 19:31 | `so101_train_run.sh go` | 복사, 서버 설치, 올리기, 학습 시작이 모두 통과한 실행과 첫 진행 상태 |
| `13_train_status_at_1600_steps.txt` | 19:37 | `so101_train_run.sh status` | 학습 1,600스텝 때의 진행 상태(초당 3.54스텝) |
| `14_fetch_checkpoint_010000.txt` | 20:19 | `so101_train_run.sh fetch` | 10,000스텝 체크포인트 내려받기와 sha256 비교 |
| `15_practice_trial_with_a_failed_start.txt` | 20:23 | `so101_eval_run.sh last 1` | 실제 팔 연습 실행 1번의 화면 원문. 첫 시작은 팔이 움직이기 전에 끝났고(토크 켜기 시간 초과), 다시 해서 성공 |
| `16_eval_010000_20_trials.txt` | 21:03 | `so101_eval_run.sh` | 10,000스텝 모델의 실제 팔 평가 20번(10/20) |
| `joint_records/so101_block_in_box_v1_joints.npz` | 2026-12-29에 뽑음 | `take_the_joint_records_out_of_a_dataset.py` | 이날 수집한 데이터셋(시범 56개, 31,411프레임)에서 관절의 명령과 잰 각도만 꺼낸 것. 영상은 들어 있지 않다. 실제 팔의 모터의 값을 찾는 데 쓴다 |

## 2026-12-13

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `01_fetch_five_checkpoints.txt` | 00:22 | `so101_train_run.sh fetch 60000 (이어서 50000~20000)` | 체크포인트 5개 내려받기와 sha256 비교 |
| `02_train_final_status.txt` | 00:22 | `so101_train_run.sh status` | 학습이 끝난 뒤의 상태(60,000스텝, 4시간 45분 36초, 손실 0.072) |
| `03_training_loss_by_step.txt` | 15:42 | `학습 로그에서 뽑음` | 학습 손실(2,000스텝까지는 200스텝마다, 그 뒤는 1,000스텝마다) |
| `04_eval_060000_stopped_after_6_trials.txt` | 09:44 | `so101_eval_run.sh 60000 20` | 3번째 시도부터 팔이 조금 움직이다 멈춰 6번째에서 그만둔 실행(결과로 쓰지 않음) |
| `05_state_and_control_trial_of_010000.txt` | 09:51 | `so101_state_run.sh state; so101_eval_run.sh 10000 1` | 모터 상태 읽기와, 결과를 아는 10,000스텝 모델을 같은 조건에서 한 번 돌린 대조(실패) |
| `06_eval_060000_20_trials.txt` | 15:36 | `so101_eval_run.sh 60000 20` | 60,000스텝 모델의 실제 팔 평가 20번(17/20) |
| `07_rollout_cadence_summary.txt` | 15:42 | `so101_eval_run.sh 60000 2` | 60,000스텝 모델의 40초 실행 하나에 대해 LeRobot이 적은 제어 주기 통계 |

## 2026-12-23

시뮬레이션 장면과 과제 환경(`reinforcement_learning/`)을 데스크톱에서 확인한 날이다. 이 날의 폴더에는 그림과 영상도 함께 둔다. 표의 "명령"은 `reinforcement_learning/`의 파일 이름이다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `01_table_scene_check.txt` | 19:09 | `fetch_so101_model.sh`, `pytest`, `look_at_the_table_scene.py` | MuJoCo 4.2.0 설치, 모델 받기, 테스트 13개, 그리는 방식 세 가지, 장면의 숫자와 물리 계산의 속도(1초에 184,734스텝), 창 띄우기. 시각은 화면을 받은 때다 |
| `scene_overview.png`, `scene_top.png`, `scene_wrist.png` | 같은 실행 | `look_at_the_table_scene.py` | 장면을 전체, 위쪽 카메라, 손목 카메라에서 본 그림 |
| `joints_one_by_one.mp4` | 같은 실행 | `look_at_the_table_scene.py` | 관절을 하나씩 움직인 영상. 지금 움직이는 관절의 이름이 적혀 있다(절반 빠르기) |
| `02_table_environment_check.txt` | 20:32 | `pytest`, `look_at_the_table_environment.py` | Gymnasium 1.4.0 확인, 테스트 33개, Gymnasium의 환경 검사, 제어의 속도(1초에 15,030번), 시작 자세, 자동 판정의 세 경우. 시각은 화면을 받은 때다 |
| `judgment_case_1_dropped_above_the_box.png`, `judgment_case_2_dropped_next_to_the_box.png`, `judgment_case_3_random_actions.png` | 같은 실행 | `look_at_the_table_environment.py` | 자동 판정의 세 경우의 마지막 장면. 아래 띠에 그 순간의 시간과 판정이 찍혀 있다 |
| `judgment_of_the_block.mp4` | 같은 실행 | `look_at_the_table_environment.py` | 자동 판정의 세 경우를 이은 영상. 경우마다 판정이 맞는지가 색으로 나온다(절반 빠르기) |
| `judgment_of_a_dropped_block.csv` | 같은 실행 | `look_at_the_table_environment.py` | 상자 위에서 떨어뜨린 블록의 높이와 판정(제어 스텝마다 한 줄) |

## 2026-12-24

팔 뻗기를 PPO와 SAC로 학습하고 평가한 날이다(`reinforcement_learning/`). `reach_ppo/`는 학습과 평가가 저장한 폴더 그대로다. 이 폴더를 `--folder`로 주면 평가, 그림, 영상을 다시 만들 수 있다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_ppo/screen.txt` | 15:35 | `pytest`, `train_so101_reach_with_ppo.py`, `look_at_the_reach_policy.py` | 화면의 원문: 패키지 확인, 테스트 43개, 학습 999,424스텝(326.0초), 목표 300개의 평가(평균 0.44cm, 기준 오차 안 299개). 시각은 화면을 받은 때다 |
| `reach_ppo/policy.pt`, `reach_ppo/training_log.csv` | 같은 실행 | `train_so101_reach_with_ppo.py` | 학습한 정책과, 갱신마다 한 줄인 학습의 기록(488줄) |
| `reach_ppo/evaluation_of_the_reach_policy.csv` | 같은 실행 | `look_at_the_reach_policy.py` | 목표마다 한 줄인 평가 표(300줄) |
| `reach_ppo/learning_curve.png`, `reach_ppo/errors_of_the_evaluation.png` | 같은 실행 | `look_at_the_reach_policy.py` | 학습 곡선과, 마지막 오차의 분포와 자리 |
| `reach_ppo/reach_policy.mp4` | 같은 실행 | `look_at_the_reach_policy.py` | 학습한 정책이 목표 9개로 손끝을 보내는 영상 |
| `reach_ppo/episode_88.txt`, `reach_ppo/episode_88.mp4` | 저장소에 넣을 때 | `look_at_one_episode_of_the_reach_evaluation.py` | 빗나간 목표가 있는 에피소드 88을 다시 돌린 기록(0.5초마다 한 줄)과 영상. 첫 목표에서 집게가 책상에 닿은 채 18.62cm를 남긴다 |
| `reach_ppo/desk_contacts.txt` | 저장소에 넣을 때 | `count_the_desk_contacts_of_the_reach_evaluation.py` | 목표 300개를 다시 돌리며 센, 팔이 책상에 닿은 목표와 끝까지 움직인 목표의 수 |

`reach_ppo_and_sac/`는 PPO와 SAC를 시드 1\~5로 다섯 번씩 학습해 견준 결과다. `ppo/seed_1`부터 `sac/seed_5`까지의 폴더도 `--folder`로 줄 수 있다. 평가의 그림은 통과한 시드 1과 떨어진 시드 4의 것만 넣었다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_ppo_and_sac/screen.txt` | 21:52 | `pytest`, `measure_the_speed_of_the_updates.py`, `train_with_several_seeds.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py`, `compare_the_reach_learning_of_ppo_and_sac.py` | 화면의 원문: 테스트 65개, CPU와 GPU의 속도, PPO 다섯 개(7.6분)와 SAC 다섯 개(86.1분)의 학습, 정책 열 개의 평가, 책상에 닿은 목표, 나란히 놓은 표. 시각은 화면을 받은 때다 |
| `reach_ppo_and_sac/speed_of_the_updates.txt` | 같은 실행 | `measure_the_speed_of_the_updates.py` | 신경망의 계산이 CPU와 GPU에서 1초에 몇 번 되는지 |
| `reach_ppo_and_sac/ppo_and_sac.txt`, `reach_ppo_and_sac/ppo_and_sac.png` | 같은 실행(그림은 저장소에 넣을 때 다시 그림) | `compare_the_reach_learning_of_ppo_and_sac.py` | 시드마다의 표와 학습 곡선. 그림은 글자가 선과 겹치지 않게 옮기고 같은 표로 다시 그렸다 |
| `reach_ppo_and_sac/ppo_seed_1_and_the_repository.txt` | 같은 실행 | `compare_two_trainings_of_the_same_seed.py` | PPO의 시드 1과 `reach_ppo/`의 결과가 같은지 견준 것(488줄과 300줄이 모두 같음) |
| `reach_ppo_and_sac/ppo/seed_1` \~ `reach_ppo_and_sac/sac/seed_5` | 같은 실행 | `train_so101_reach_with_ppo.py`, `train_so101_reach_with_sac.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py` | 시드마다의 정책(`policy.pt`), 학습의 기록(`training_log.csv`), 평가 표(`evaluation_of_the_reach_policy.csv`)와 그 화면(`evaluation.txt`), 책상에 닿은 목표(`desk_contacts.txt`) |
| `reach_ppo_and_sac/sac/seed_1/reach_policy.mp4` | 같은 실행 | `look_at_the_reach_policy.py` | SAC로 학습한 정책이 목표 9개로 손끝을 보내는 영상. 영상을 남길 시드는 학습 전에 정했다 |
| `reach_ppo_and_sac/excursions.txt`, `reach_ppo_and_sac/excursions_of_sac.png` | 결과를 받은 뒤 | `count_the_excursions_of_the_error.py`, `draw_the_excursions_of_sac.py` | 오차가 다시 튄 구간(PPO 0개, SAC 12개)과 그 그림 |
| `reach_ppo_and_sac/misses_and_the_desk.txt` | 결과를 받은 뒤 | `tell_the_misses_on_the_desk_from_the_others.py` | 크게 빗나간 목표 가운데 팔이 책상에 닿아 있던 것 |
| `reach_ppo_and_sac/chance.txt` | 결과를 받은 뒤 | `how_often_chance_would_separate_them.py` | 두 알고리즘의 차이가 우연히도 얼마나 자주 나오는지 센 것 |
| `reach_ppo_and_sac/sac/seed_4/episode_2.txt`, `reach_ppo_and_sac/sac/seed_4/episode_2.mp4` | 저장소에 넣을 때 | `look_at_one_episode_of_the_reach_evaluation.py` | 떨어진 시드 4에서 책상에 걸린 첫 에피소드를 다시 돌린 기록(0.5초마다 한 줄)과 영상 |

`reach_ppo_and_sac_at_equal_steps/`는 SAC를 PPO와 같은 999,424스텝까지 학습해 다시 견준 결과다. PPO는 `reach_ppo_and_sac/ppo/`의 것을 그대로 썼다. `sac/seed_1`부터 `sac/seed_5`까지의 폴더도 `--folder`로 줄 수 있다. 평가의 그림은 위와 같이 시드 1과 시드 4의 것만 넣었다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_ppo_and_sac_at_equal_steps/screen.txt` | 22:57\~다음 날 02:51 | `train_with_several_seeds.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py`, `compare_the_reach_learning_of_ppo_and_sac.py`, `count_the_excursions_of_the_error.py`, `tell_the_misses_on_the_desk_from_the_others.py`, `compare_two_trainings_of_the_same_seed.py` | 화면의 원문: SAC 다섯 개의 학습(229.3분), 그동안 시계 넷이 간 시간, 정책 다섯 개의 평가, PPO와 견준 표, 튄 구간, 책상에 걸린 목표, 처음 150줄이 앞의 학습과 같은지. 모두 3시간 54분이 걸렸다 |
| `reach_ppo_and_sac_at_equal_steps/ppo_and_sac.txt`, `reach_ppo_and_sac_at_equal_steps/ppo_and_sac.png` | 같은 실행 | `compare_the_reach_learning_of_ppo_and_sac.py` | 시드마다의 표와 학습 곡선(PPO와 SAC 모두 999,424스텝) |
| `reach_ppo_and_sac_at_equal_steps/excursions.txt` | 같은 실행 | `count_the_excursions_of_the_error.py` | SAC의 오차가 다시 튄 구간(20개) |
| `reach_ppo_and_sac_at_equal_steps/misses_and_the_desk.txt` | 같은 실행 | `tell_the_misses_on_the_desk_from_the_others.py` | 크게 빗나간 목표 가운데 팔이 책상에 닿아 있던 것 |
| `reach_ppo_and_sac_at_equal_steps/sac/seed_1` \~ `reach_ppo_and_sac_at_equal_steps/sac/seed_5` | 같은 실행 | `train_so101_reach_with_sac.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py` | 시드마다의 정책(`policy.pt`), 학습의 기록(`training_log.csv`, 488줄), 평가 표(`evaluation_of_the_reach_policy.csv`)와 그 화면(`evaluation.txt`), 책상에 닿은 목표(`desk_contacts.txt`) |
| `reach_ppo_and_sac_at_equal_steps/sac/seed_1/reach_policy.mp4` | 같은 실행 | `look_at_the_reach_policy.py` | 999,424스텝까지 학습한 SAC의 정책이 목표 9개로 손끝을 보내는 영상 |
| `reach_ppo_and_sac_at_equal_steps/chance.txt` | 결과를 받은 뒤 | `how_often_chance_would_separate_them.py` | 두 알고리즘의 차이가 우연히도 얼마나 자주 나오는지 센 것(오차 84.1%, 스텝 11.9%, 시간과 튄 구간 0.8%) |
| `reach_ppo_and_sac_at_equal_steps/sac_and_the_shorter_trainings.txt` | 결과를 받은 뒤 | `compare_two_trainings_of_the_same_seed.py` | 시드마다, 학습의 기록이 `reach_ppo_and_sac/sac/`의 학습(150줄)과 같은지 견준 것. 다섯 시드 모두 150줄이 같다 |
| `reach_ppo_and_sac_at_equal_steps/excursions_of_sac.png` | 결과를 받은 뒤 | `draw_the_excursions_of_sac.py` | SAC의 시드마다 오차와 행동 가치를 나란히 그린 그림 |
| `reach_ppo_and_sac_at_equal_steps/sac/seed_4/episode_2.txt`, `reach_ppo_and_sac_at_equal_steps/sac/seed_4/episode_2.mp4` | 결과를 받은 뒤 | `look_at_one_episode_of_the_reach_evaluation.py` | 앞에서 책상에 걸렸던 에피소드를 999,424스텝의 정책으로 다시 돌린 기록(0.5초마다 한 줄)과 영상. 목표 셋에 모두 닿는다(0.52, 0.26, 0.42cm) |
| `reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after.mp4`, `reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after_moments.png` | 결과를 받은 뒤 | `make_the_explained_videos_of_the_reach_policies.py`(영상), `ffmpeg`(그림) | 영상은 왼쪽이 307,200스텝의 정책, 오른쪽이 999,424스텝의 정책이다. 그림은 처음 만든 영상의 1초, 4초, 8초, 12초의 장면으로, 위가 307,200스텝, 아래가 999,424스텝이다 |

## 2026-12-25

팔 뻗기의 설정값과 과제를 한 번에 하나씩만 바꿔 학습한 날이다(`reinforcement_learning/`). `reach_variants/`의 `ppo/`, `sac/`, `task/` 아래에 바꾼 것마다 폴더가 있고(예: `ppo/discount_0.9`), 그 안에 시드마다의 폴더(`seed_1`\~`seed_5`)가 있다. 시드 폴더는 학습과 평가가 저장한 그대로이고 `--folder`로 줄 수 있다. 기본값의 결과는 `2026-12-24/reach_ppo_and_sac/`의 것이다. 표를 읽는 법은 [`reinforcement_learning/README.md`](../reinforcement_learning/README.md)의 "하나씩 바꾸기"에 있다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_variants/screen_of_ppo_and_task.txt` | 05:13\~08:33 | `pytest`, `train_so101_reach_with_ppo.py`, `compare_two_trainings_of_the_same_seed.py`, `train_the_variants.py`, `compare_the_variants.py` | 화면의 원문: 테스트 105개, 아무것도 바꾸지 않은 학습이 저장소의 결과와 같은지, PPO의 16가지와 과제의 14가지의 학습(3시간 20분), 기본값과 견준 표 |
| `reach_variants/screen_of_sac.txt` | 10:07\~다음 날 01:10 | 위와 같고 학습은 `train_so101_reach_with_sac.py` | 화면의 원문: SAC의 10가지의 학습(15시간 2분. 학습을 멈춰 둔 61.7분이 들어 있음) |
| `reach_variants/check_of_the_default_ppo/seed_1`, `reach_variants/check_of_the_default_sac/seed_1` | 같은 실행 | `train_so101_reach_with_ppo.py`, `train_so101_reach_with_sac.py` | 아무것도 바꾸지 않고 다시 학습한 것. PPO는 999,424스텝(학습의 기록 488줄이 12월 24일의 것과 같음), SAC는 20,480스텝(10줄이 같음) |
| `reach_variants/ppo/*/seed_?`, `reach_variants/task/*/seed_?`, `reach_variants/sac/*/seed_?` | 같은 실행 | `train_the_variants.py`(안에서 `train_with_several_seeds.py`와 `look_at_the_reach_policy.py`를 부름) | 학습 200번마다의 정책(`policy.pt`), 설정(`settings.json`. 바꾼 것이 적혀 있음), 학습의 기록(`training_log.csv`)과 그 화면(`training_screen.txt`), 평가 표(`evaluation_of_the_reach_policy.csv`)와 그 화면(`evaluation.txt`) |
| `reach_variants/variants_of_ppo.txt`, `variants_of_task.txt`, `variants_of_sac.txt`와 같은 이름의 `.png` | 같은 실행 | `compare_the_variants.py` | 바꾼 것마다 기본값과 견준 표와 학습 곡선 |
| `reach_variants/inside_of_ppo.txt`, `reach_variants/inside_of_task.txt`, `reach_variants/change_of_the_policy_and_the_error.png`, `.txt` | 결과를 받은 뒤 | `look_inside_the_trainings_of_the_variants.py`, `draw_the_change_of_the_policy_and_the_error.py` | PPO가 한 번 고칠 때 정책이 바뀐 크기, 잘린 비율, 탐색의 표준편차, 계속 움직인 목표. 그림은 바뀐 크기와 끝의 오차 |
| `reach_variants/inside_of_sac.txt`, `reach_variants/excursions_and_the_error_of_sac.png`, `.txt`, `reach_variants/excursions_of_sac.txt` | 결과를 받은 뒤 | `look_inside_the_sac_trainings_of_the_variants.py`, `draw_the_excursions_and_the_error_of_the_sac_variants.py`, `count_the_excursions_of_the_error.py` | SAC의 오차가 다시 튄 구간(수, 학습에서 차지한 비율, 가장 긴 것), 행동 가치의 예측의 크기, 엔트로피. 그림은 튄 구간에 든 비율과 끝의 오차. 마지막 파일은 튄 구간을 시드마다 하나씩 찍은 것(할인율이 0.99인 다섯 가지) |
| `reach_variants/arrival_and_stay_of_ppo.txt`, `reach_variants/arrival_and_stay_of_task.txt`, `reach_variants/arrival_and_stay_of_sac.txt` | 결과를 받은 뒤 | `measure_the_arrival_and_the_stay_of_the_reach_policies.py` | 정책마다 목표 300개를 다시 돌려 잰 것: 기준 안에 들어온 목표, 처음 들어온 때, 가장 가까웠던 거리, 끝의 거리, 다시 멀어진 목표, 책상에 1초 넘게 닿은 목표 |
| `reach_variants/curriculum.txt` | 결과를 받은 뒤 | `look_at_the_errors_by_when_the_curriculum_reached_a_target.py` | 평가의 목표를 커리큘럼이 그 목표에 이르는 때로 나눈 오차 |
| `reach_variants/task/desk_penalty/seed_?/desk_contacts.txt` | 결과를 받은 뒤 | `count_the_desk_contacts_of_the_reach_evaluation.py` | 책상에 닿으면 벌점을 준 정책 다섯 개에서 책상에 닿은 목표 |
| `reach_variants/task/with_the_time_left/seed_2/episode_0.txt`, `reach_variants/episode_0_of_the_default_ppo_seed_5.txt`, `reach_variants/time_left_by_target.txt` | 결과를 받은 뒤 | `look_at_one_episode_of_the_reach_evaluation.py`, 마지막 파일은 평가 표를 `awk`로 셈 | 남은 시간을 관측에 넣은 정책과 기본 과제의 정책으로 같은 에피소드를 돌린 기록(0.5초마다 한 줄), 몇 번째 목표인가로 나눈 끝의 오차 |
| `reach_variants/reach_variants_of_ppo.mp4`, `reach_variants/reach_variants_of_task.mp4`, `reach_variants/reach_variants_of_sac.mp4`와 같은 이름에 `_moments.png`를 붙인 그림 셋 | 결과를 받은 뒤 | `make_the_explained_videos_of_the_reach_policies.py`(영상), `ffmpeg`(그림) | 같은 목표 세 개(에피소드 0)를 네 정책이 하는 영상과 4초, 8초, 12초의 장면. 정책은 설정마다 오차가 가운데인 시드다. PPO: 기본값(시드 5), 할인율 0.9(시드 3), 학습률 3e-3(시드 5), 람다 0(시드 5). 과제: 기본 과제(시드 5), 성공에만 보상(시드 3), 행동의 벌점을 뺌(시드 5), 남은 시간을 더함(시드 2). SAC: 기본값(시드 2), 할인율 0.9(시드 4), 할인율 0.999(시드 4), 엔트로피 계수 0.2(시드 4) |
| `isaac_lab/screen.txt`, `isaac_lab/screen_2.txt` | 16:00\~17:15 | `isaaclab train`, `isaaclab play` | 빌린 서버(NVIDIA T4)에서 Isaac Lab을 설치하고 실행한 기록. 두 번에 나눠서 실행했다 |
| `isaac_lab/server/` | 같은 실행 | `uv sync` 등 | 설치 기록, 패키지 목록, GPU를 확인한 기록 |
| `isaac_lab/runs/` | 같은 실행 | 폴더마다의 `command.txt` | 실행 32개. 명령, 콘솔, GPU의 기록과, 학습 31개의 설정(`params/`)과 마지막 체크포인트. 중간 체크포인트와 TensorBoard 파일은 넣지 않았다 |
| `isaac_lab/runs/video/` | 같은 실행 | `isaaclab play --video`, `ffmpeg`, `add_video_explanation.py` | 서버가 만든 영상, 가운데 부분을 확대한 영상, 설명을 넣은 영상(`isaaclab_reach_policy_explained.mp4`) |
| `isaac_lab/tables/` | 결과를 받은 뒤 | `summarize_isaaclab_trainings.py` | 실행 31개의 표와 그림 |

## 2026-12-26

할인율만 0.9로 바꾼 SAC를 PPO와 같은 999,424스텝까지 학습한 날이다(`reinforcement_learning/`). `reach_variants_at_equal_steps/sac/discount_0.9/`의 `seed_1`\~`seed_5`는 학습과 평가가 저장한 폴더 그대로이고 `--folder`로 줄 수 있다. 폴더의 모양은 `2026-12-25/reach_variants/sac/discount_0.9/`와 같다. 견준 PPO와 기본값의 SAC는 `2026-12-24/`와 `2026-12-25/`의 것이다. 표를 읽는 법은 [`reinforcement_learning/README.md`](../reinforcement_learning/README.md)의 "할인율 0.9의 SAC를 같은 스텝까지"에 있다.

같은 날 시뮬레이션의 SO-101을 키보드로 조종하는 도구(`teleop_eval/`)를 데스크톱에서 처음 돌렸다. `keyboard_teleop/`의 `screen.txt`, `script/`, `window_script/`가 그 실행이고, 길잡이를 넣기 전의 코드다. `keyboard_teleop/on_another_pc/`는 그 결과를 받은 뒤에 이 저장소의 코드로 다른 PC(CPU 코어 2개, GPU 없음)에서 돌린 것이다. 사람이 조종한 기록은 없다.

같은 날 시뮬레이션 회귀 시험(`teleop_eval/`)도 데스크톱에서 돌렸다. `sim_regression/screen.txt`가 그 실행이고, 그날의 코드다. `sim_regression/on_another_pc/`는 그 결과를 받은 뒤에 이 저장소의 코드로 다른 PC에서 돌린 것이다(2026-12-29).

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_variants_at_equal_steps/screen.txt` | 19:31\~23:33 | `train_with_several_seeds.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py`, `compare_the_reach_learning_of_ppo_and_sac.py`, `count_the_excursions_of_the_error.py`, `tell_the_misses_on_the_desk_from_the_others.py`, `compare_two_trainings_of_the_same_seed.py` | 화면의 원문: 저장소와 시계의 확인, 학습 247.1분, 시계 넷이 간 시간, 시드마다의 평가, PPO와 나란히 놓은 표, 튄 구간, 책상에 닿아 있던 목표, 처음 150줄이 12월 25일의 학습과 같은지 |
| `reach_variants_at_equal_steps/ppo_and_sac.txt`, `reach_variants_at_equal_steps/ppo_and_sac.png` | 같은 실행 | `compare_the_reach_learning_of_ppo_and_sac.py` | PPO(할인율 0.99)와 나란히 놓은 시드마다의 표와 학습 곡선. 시간의 열은 견주지 않는다(시계가 4.14% 빨리 간 실행이다) |
| `reach_variants_at_equal_steps/excursions.txt` | 같은 실행 | `count_the_excursions_of_the_error.py` | 오차가 다시 튄 구간(다섯 시드 모두 0개) |
| `reach_variants_at_equal_steps/misses_and_the_desk.txt` | 같은 실행 | `tell_the_misses_on_the_desk_from_the_others.py` | 크게 빗나간 목표 가운데 팔이 책상에 닿아 있던 것 |
| `reach_variants_at_equal_steps/sac/discount_0.9/seed_1` \~ `seed_5` | 같은 실행 | `train_so101_reach_with_sac.py`, `look_at_the_reach_policy.py`, `count_the_desk_contacts_of_the_reach_evaluation.py` | 시드마다: 바꾼 설정값(`settings.json`), 학습의 기록(`training_log.csv`, 488줄)과 화면(`training_screen.txt`), 정책(`policy.pt`), 목표 300개의 평가 표와 요약, 학습 곡선과 오차의 그림, 책상에 닿은 목표의 수 |
| `reach_variants_at_equal_steps/sac/discount_0.9/seed_1/reach_policy.mp4` | 같은 실행 | `look_at_the_reach_policy.py` | 학습한 정책이 목표 9개로 손끝을 보내는 영상 |
| `reach_variants_at_equal_steps/four_trainings.txt` | 결과를 받은 뒤 | `table_of_the_four_trainings.py` | 999,424스텝까지 학습한 네 묶음(PPO와 SAC, 할인율 0.99와 0.9)의 시드마다의 표와 가운데값 |
| `reach_variants_at_equal_steps/chance.txt` | 결과를 받은 뒤 | `how_often_chance_would_separate_them.py` | 묶음 둘의 차이가 우연히도 얼마나 자주 나오는지 센 것. 돌리기 전에 정한 것과 돌린 뒤에 더한 것을 나눠 적었다 |
| `reach_variants_at_equal_steps/large_misses.txt` | 결과를 받은 뒤 | `large_misses_of_the_evaluation.py`, `look_at_one_episode_of_the_reach_evaluation.py` | 5cm를 넘게 남긴 목표의 수(묶음 다섯), 할인율 0.9의 SAC의 12개, 그 12개를 다시 돌려 본 끝의 자세와 닿은 곳 |
| `reach_variants_at_equal_steps/inside_of_sac.txt`, `reach_variants_at_equal_steps/excursions_and_the_error_of_sac.txt`, `reach_variants_at_equal_steps/excursions_and_the_error_of_sac.png` | 결과를 받은 뒤 | `look_inside_the_sac_trainings_of_the_variants.py`, `draw_the_excursions_and_the_error_of_the_sac_variants.py` | 999,424스텝까지 학습한 SAC 둘(기본값과 할인율 0.9)의 튄 구간, 행동 가치의 예측, 평균 오차 |
| `reach_variants_at_equal_steps/sac/discount_0.9/seed_3/episode_20.txt`, `episode_20.mp4`와 `seed_4/episode_0.txt`, `episode_0.mp4` | 결과를 받은 뒤 | `look_at_one_episode_of_the_reach_evaluation.py` | 크게 빗나간 두 가지를 다시 돌린 기록(0.5초마다 한 줄)과 영상. 시드 3의 에피소드 20은 팔이 접힌 채 멈추고(14.81cm), 시드 4의 에피소드 0은 셋째 목표에서 아래팔이 어깨에 닿은 채 9.55cm를 남긴다 |
| `reach_variants_at_equal_steps/reach_policy_of_seed_1_moments.png`, `reach_variants_at_equal_steps/two_kinds_of_large_misses.png` | 결과를 받은 뒤 | `ffmpeg`(영상의 장면을 한 장에 놓음) | 시드 1의 영상의 여섯 장면, 크게 빗나간 두 에피소드의 두 장면씩 |
| `isaac_sim/screen.txt`, `isaac_sim/server/` | 14:21\~14:58 | `isaaclab train`, `isaaclab play`, `isaaclab random_agent` | Isaac Sim 6.3.0.0을 설치하고 실행한 기록 |
| `isaac_sim/runs/` | 같은 실행 | 폴더마다의 `command.txt` | 실행 8개. 영상 3개에는 설명을 넣은 것(`*_explained.mp4`)이 함께 있다 |
| `isaac_sim/*_moments.png` | 결과를 받은 뒤 | `ffmpeg` | 영상 3개에서 장면을 4개씩 모은 그림 |
| `locomotion/screen.txt`, `locomotion/server/` | 19:38\~21:08 | `isaaclab train`, `isaaclab play` | 빌린 서버(NVIDIA T4)에서 Go2, H1, G1의 평지 걷기를 학습하고 평가한 기록과 설치 기록 |
| `locomotion/runs/` | 같은 실행 | 폴더마다의 `command.txt` | 실행 13개. 명령, 콘솔, GPU의 기록과, 학습의 설정(`params/`)과 마지막 체크포인트. 영상 3개에는 설명을 넣은 것(`*_explained.mp4`)이 함께 있다 |
| `keyboard_teleop/screen.txt` | 20:14 전(37분 28초) | `teleoperate_the_table_task.py`, `check_the_recorded_attempts.py`, `replay_the_recorded_attempts.py` | 데스크톱의 화면의 원문: 테스트 68개, 정해 둔 동작의 조종자가 창 없이 5번과 창에서 2번 블록을 상자에 넣음, 창 없이 남긴 시도의 검사와 다시 돌리기(차이 0), 창을 그리는 장치와 시간. 5단계(사람의 조종)는 이 실행에서 하지 않았다. 1단계의 "CPU 코어 1개"는 그 PC의 코어 수가 아니다. 코어 수를 읽은 명령(`nproc`)이 스레드 수의 설정(`OMP_NUM_THREADS=1`)을 따랐다. 그 PC의 코어는 12개다 |
| `keyboard_teleop/script/`, `keyboard_teleop/window_script/` | 같은 실행 | `teleoperate_the_table_task.py --operator script`(뒤의 것은 `--window`) | 남긴 시도 5개와 2개(`attempt_*.npz`), 시도마다 한 줄인 표(`attempts.csv`), 세션의 기록(`session.json`) |
| `keyboard_teleop/on_another_pc/screen.txt` | 결과를 받은 뒤 | `check_the_recorded_attempts.py`, `replay_the_recorded_attempts.py`, `how_far_off_the_hand_may_be.py`, `try_the_grasps_of_the_scripted_operator.py`, `make_the_video_of_the_guide_in_the_window.py` | 다른 PC의 화면의 원문: 데스크톱이 남긴 시도 7개의 검사와 다시 돌리기(차이 0), 집는 자리를 옮긴 표, 턱의 방향과 잡는 높이를 바꾼 표, 길잡이를 켠 창의 실행 |
| `keyboard_teleop/on_another_pc/model_of_a_person/` | 같은 실행 | `make_the_video_of_the_guide_in_the_window.py` | 길잡이를 따르는 사람의 모형이 남긴 시도 5개와 표. 사람이 조종한 기록이 아니다. 스텝마다 창을 읽느라 실제 시간에 맞춰 돌지 않았으므로, 이 시도들의 실제 시간은 조종의 박자가 아니다 |
| `keyboard_teleop/on_another_pc/guide_in_the_window.mp4` | 같은 실행 | `make_the_video_of_the_guide_in_the_window.py` | 설명이 들어간 영상(67초). 길잡이를 켠 창을 스텝마다 그대로 읽은 것이다 |
| `keyboard_teleop/on_another_pc/guide_in_the_window_moments.png` | 그 뒤 | `ffmpeg` | 위의 영상의 네 장면(블록 위로 가기, 그리퍼 닫기, 상자 위로 가기, 성공) |
| `keyboard_teleop/on_another_pc/recorded_attempts.mp4` | 결과를 받은 뒤 | `look_at_the_recorded_attempts.py` | 데스크톱의 `script/`의 시도 다섯 개를 기록만으로 다시 그린 영상(54초). 띠의 글은 영어다 |
| `keyboard_teleop/on_another_pc/recorded_attempts_explained.mp4` | 그 뒤 | `add_video_explanation.py --list teleop_eval/explanations_of_the_videos.json` | 위의 영상에 설명을 넣은 것 |
| `sim_regression/screen.txt` | 20:17 전(2분 10초) | `pytest`, `check_the_regression_of_the_simulation.py`, 조사 도구(저장소에 넣지 않았다) | 데스크톱의 화면의 원문: 테스트 32개, 견준 것 12개가 모두 통과, MKL이 쓰는 명령어 집합을 바꿔 다시 한 평가 세 번, 가장 작은 차이를 넣었을 때 자란 크기, 시작할 때의 접촉, 접촉의 마찰, 한 곳을 일부러 바꿨을 때 어느 묶음이 알아채는지. 화면의 `<준비물 폴더>`는 도구들을 풀어 둔 폴더다 |
| `sim_regression/on_another_pc/screen.txt` | 결과를 받은 뒤 | `pytest`, `check_the_regression_of_the_simulation.py`(세 번: 그대로, `MKL_ENABLE_INSTRUCTIONS=AVX2`, `MKL_ENABLE_INSTRUCTIONS=SSE4_2`) | 다른 PC의 화면의 원문: 회귀 시험의 테스트 26개, 견준 것 12개가 세 번 모두 통과, 저장된 정책의 평균 오차 0.4406cm, 0.4389cm, 0.4372cm |

## 2026-12-27

SO-101의 손 움직임을 ALLEX 모델의 오른팔로 옮기고(`teleop_eval/`), 토크로 팔을 움직인(`reinforcement_learning/`) 날이다. 데스크톱에서 다른 학습이 돌지 않을 때 돌렸다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `retargeting/screen.txt` | 14:36\~14:40 | `pytest`, `look_at_the_arms_of_so101_and_allex.py`, `look_at_the_retargeting_from_so101_to_allex.py` | 화면의 원문: 테스트 37개, 두 팔의 길이, 방법과 상한마다의 표, 판정, 가장자리, 닿지 않는 목표 |
| `retargeting/arms_in_the_zero_pose.png`, `retargeting/reach_of_the_two_arms.png` | 같은 실행 | `look_at_the_arms_of_so101_and_allex.py` | 관절이 모두 0인 자세의 네 점과, 손이 닿는 범위 |
| `retargeting/retargeting_summary.csv`, `retargeting/retargeting_steps.csv` | 같은 실행 | `look_at_the_retargeting_from_so101_to_allex.py` | 방법과 상한마다의 요약(16줄)과, 판정에 쓴 방법의 스텝마다의 기록(7,200줄) |
| `retargeting/retargeting_errors_and_times.png`, `retargeting/retargeting_moments.png` | 같은 실행 | `look_at_the_retargeting_from_so101_to_allex.py` | 오차, 계산 시간, 몸과의 거리의 그림과, 영상의 네 장면 |
| `retargeting/retargeting_so101_to_allex.mp4` | 같은 실행 | `look_at_the_retargeting_from_so101_to_allex.py` | 두 로봇을 나란히 그린 영상(에피소드 1개, 12초) |
| `retargeting/retargeting_so101_to_allex_explained.mp4` | 결과를 받은 뒤 | `add_video_explanation.py` | 위의 영상에 설명을 넣은 것 |
| `torque_control/screen.txt` | 13:12\~13:24 | `pytest`와 아래의 프로그램 3개 | 화면 기록: 테스트 8개, 여덟 가지 평가의 값과 판정, 제어기 14가지의 평가 |
| `torque_control/torque_control_of_the_allex_arm.csv` | 같은 실행 | `measure_allex_torque_control.py` | ALLEX의 오른팔을 평가한 값(52줄). 2027-01-02에 열 이름만 바꿨다 |
| `torque_control/reach_policy_through_a_torque_controller.csv` | 같은 실행 | `evaluate_reach_policy_with_torque_controller.py` | 제어기마다 평가한 결과(14줄). 2027-01-02에 열 이름만 바꿨다 |
| `torque_control/torque_control_of_the_allex_arm.mp4`, `torque_control/reach_policy_through_a_torque_controller.mp4` | 2027-01-02 | `render_torque_control_videos.py` | 설명을 넣은 영상 2개. 자막을 고치려고 다른 PC에서 다시 만들었다 |
| `torque_control/torque_control_moments.png` | 2027-01-02 | `ffmpeg` | 첫 영상의 두 장면(중력 보상, 벽에 닿기) |
| `go2_locomotion/screen.txt`, `go2_locomotion/server/` | 15:12\~16:03 | `isaaclab train`, `isaaclab play` | 빌린 서버(NVIDIA T4)에서 Go2를 값을 바꿔 가며 5번 학습하고 평가한 기록과 설치 기록 |
| `go2_locomotion/runs/` | 같은 실행 | 폴더마다의 `command.txt` | 실행 20개(학습 5개, 평가 10개, 영상 5개) |
| `go2_locomotion/tables/` | 결과를 받은 뒤 | `summarize_locomotion_trainings.py` | 이틀 동안 실행한 학습 8개의 표와, Go2의 학습 6개의 그림 |
| `go2_locomotion/go2_before_and_after.mp4`, `go2_before_and_after_explained.mp4`, `go2_before_and_after_moment.png` | 결과를 받은 뒤 | `ffmpeg`, `add_video_explanation.py` | 300번과 1,000번 반복해서 학습한 정책을 나란히 놓은 영상, 설명을 넣은 영상, 그 영상의 한 장면 |
| `pick_teacher/screen.txt` | 20:34\~21:22 | `pytest`, 아래의 도구 셋 | 화면의 원문: 테스트 21개, 학습 7개의 진행, 정책마다 300번의 평가와 판정 |
| `pick_teacher/policies/` | 같은 실행 | `train_so101_pick_with_ppo.py` | 학습 7개의 정책 파일과 기록. `middle_`은 절반을 과제의 중간에서, `start_`는 언제나 처음부터 시작한 것 |
| `pick_teacher/pick_policies.csv`, `pick_teacher/pick_trials.csv`, `pick_teacher/pick_learning_curves.png` | 같은 실행 | `look_at_the_pick_policies.py` | 정책마다의 결과(7줄), 시도마다의 결과(2,100줄), 학습 곡선 |
| `pick_teacher/block_into_the_box.mp4` | 같은 실행 | `make_the_video_of_the_pick_policies.py` | 설명이 들어간 영상. 왼쪽은 `start_seed_1`, 오른쪽은 `middle_seed_1` |
| `pick_teacher/block_into_the_box_moments.png` | 결과를 받은 뒤 | `ffmpeg` | 위의 영상의 두 장면(자리 1번과 5번) |
| `pick_teacher/actions_with_noise/` | 결과를 받은 뒤 | `look_at_the_pick_policies.py --noise-of-the-actions 0.3` | 행동에 잡음을 더해 다시 평가한 표와 화면. 다른 PC에서 돌렸다 |

정책과 팔 사이의 안전 장치도 만들어 시뮬레이션에서 시험했다. 정책을 배우고 처음 시험한 것은 데스크톱이고, 문제 둘을 고친 뒤에 다시 시험한 것(`on_another_pc/`)은 다른 PC다. 고친 까닭은 `reinforcement_learning/README.md`의 '안 된 것과 고친 것'에 있다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `guard_of_the_arm/screen.txt` | 03:45\~04:01 | `pytest`, 아래의 도구들 | 화면의 원문: 테스트 105개, 정책 다섯을 안전 장치를 켠 채로 배우는 진행, ONNX로 바꾼 확인, 고치기 전의 안전 장치를 시험한 결과와 판정 |
| `guard_of_the_arm/policies/` | 같은 실행 | `train_so101_reach_with_ppo.py` | 안전 장치를 켠 채로 배운 정책 다섯(`with_the_guard`)과 거의 배우지 않은 정책 하나(`hardly_trained`, 4,096스텝)의 파일과 설정, 학습의 기록 |
| `guard_of_the_arm/onnx/` | 같은 실행 | `export_the_policies_to_onnx.py`, `check_the_onnx_policies.py` | 위의 여섯의 ONNX 파일과 확인한 표. 파일에 남아 있던 만든 PC의 경로는 결과를 받은 뒤 `leave_only_the_computation`으로 지웠다. 표의 크기는 지우기 전의 것이다 |
| `guard_of_the_arm/before_the_fixes/guard_without_faults.csv`, `guard_of_the_arm/before_the_fixes/guard_with_faults.csv` | 같은 실행 | `try_the_guard.py` | 고치기 전의 시험: 고장이 없을 때 정책마다의 결과(22줄)와, 고장을 넣은 시도마다의 결과(360줄). 정책 셋째(`with_the_guard`의 시드 3)에서 책상에 한 번 닿고 멈췄다 |
| `guard_of_the_arm/on_another_pc/screen.txt` | 11:25\~11:58 | `try_the_guard.py` | 고친 뒤의 시험을 돌린 화면의 원문 |
| `guard_of_the_arm/on_another_pc/guard_without_faults.csv`, `guard_of_the_arm/on_another_pc/guard_with_faults.csv` | 같은 실행 | `try_the_guard.py` | 고친 뒤의 시험. 형식은 위와 같다. 폴더의 설명서의 표는 이것으로 만들었다 |
| `guard_of_the_arm/the_arm_with_and_without_the_guard.mp4` | 11:59\~12:01 | `make_the_video_of_the_guard.py` | 설명이 들어간 영상. 안전 장치가 없는 팔과 있는 팔을, 관절이 막힌 때, 책상 아래에 목표를 준 때, 고장이 없는데 제 몸에 닿는 때의 셋으로 견준다. 고친 안전 장치로 다른 PC에서 만들었다 |
| `guard_of_the_arm/the_arm_with_and_without_the_guard_moment.png` | 같은 때 | `ffmpeg` | 위의 영상의 13초 |

휴머노이드 G1이 사람의 동작 3가지를 온몸으로 따라 하도록 학습했다(`reinforcement_learning/`). 데스크톱(노트북의 GPU)에서 실행했고, 더 세게 미는 평가(`on_another_pc/`)만 다른 PC에서 실행했다. 시뮬레이션이다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `g1_follows_a_person/screen.txt` | 04:01\~10:30 | `pytest`, 아래의 프로그램들 | 화면에 출력된 그대로의 기록: 테스트 35개, 세 동작을 로봇의 동작으로 바꾸고 측정한 값, 로봇의 수마다 학습 속도와 GPU 메모리, 정책 3개를 학습하는 과정, 밀면서 에피소드 100개씩 평가한 결과와 판정. 프로그램의 이름은 실행할 때의 이름이다 |
| `g1_follows_a_person/moved_motions/` | 같은 실행 | `retarget_motion_to_g1.py` | 로봇의 동작으로 바꾼 결과를 측정한 값(발이 미끄러진 속도, 바닥 아래로 내려간 깊이, 팔다리 방향의 차이, 관절의 가장 빠른 속도). 동작 파일은 넣지 않았다. 내려받는 스크립트와 이 명령으로 다시 만들 수 있다 |
| `g1_follows_a_person/speeds_by_the_number_of_robots.csv` | 같은 실행 | `mujoco_playground.rl.rsl_rl.train` | 로봇이 2,048대일 때와 4,096대일 때의 초당 스텝 수와 GPU 메모리 |
| `g1_follows_a_person/tracking_training.csv`, `g1_follows_a_person/tracking_training.png` | 같은 실행 | `extract_tracking_training_log.py` | 학습 기록(동작마다 4,000행)과 그 그림 |
| `g1_follows_a_person/policies/` | 같은 실행 | `g1_tracking_policy.py` | 정책 3개. 학습 파일에서 명령을 계산하는 신경망만 꺼낸 것이다 |
| `g1_follows_a_person/tracking_of_the_motions.csv`, `g1_follows_a_person/tracking_trials.csv` | 같은 실행 | `evaluate_tracking_policies.py` | 동작과 조건마다의 결과(9행)와, 밀면서 실행한 에피소드마다의 결과(300행) |
| `g1_follows_a_person/g1_follows_a_person_36_02.mp4`, `g1_follows_a_person/g1_follows_a_person_13_29.mp4`, `g1_follows_a_person/g1_follows_a_person_61_01.mp4` | 결과를 받은 뒤 | `render_tracking_video.py` | 설명이 들어간 영상. 사람, 관절 각도만 받은 로봇, 학습한 로봇을 나란히 보여 준다. 순서대로 걷다가 돌아서기, 팔 벌려 뛰기와 몸통 비틀기, 살사 춤(2배 빠른 속도)이다 |
| `g1_follows_a_person/g1_follows_a_person_13_29_moment.png` | 결과를 받은 뒤 | `ffmpeg` | 위의 두 번째 영상의 8초 장면 |
| `g1_follows_a_person/on_another_pc/pushes_of_the_g1.csv`, `g1_follows_a_person/on_another_pc/pushes_of_the_g1.png` | 12:13\~12:15 | `evaluate_g1_push_recovery.py` | 7가지 세기, 8개 방향, 5개 시각으로 한 번씩 민 결과(동작마다 280행)와 그 그림 |

## 2026-12-29

카메라만 보는 student 정책을 가르치고 평가했다. 실제 팔의 기록에서 모터의 값을 찾고, 그 팔에서 블록 집어 넣기를 다시 배웠다(`reinforcement_learning/`). 데스크톱에서 돌렸다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `pick_student/screen.txt` | 12:10\~12:51 | `pytest`, 아래의 도구 셋 | 화면의 원문: 테스트 24개, student 7개를 가르친 진행, teacher와 student마다 300번의 평가와 판정 |
| `pick_student/students/` | 같은 실행 | `train_the_student_of_the_pick_task.py` | student 7개의 정책 파일과 회마다의 기록. `both_`는 카메라 둘, `wrist_`는 손목 카메라만, `top_`은 위쪽 카메라만 본다 |
| `pick_student/students.csv`, `pick_student/student_trials.csv`, `pick_student/students.png` | 같은 실행 | `look_at_the_students_of_the_pick_task.py` | 정책마다의 결과(8줄, 첫 줄은 teacher), 시도마다의 결과(2,400줄), 성공 비율의 그림 |
| `pick_student/student_with_and_without_its_cameras.mp4` | 결과를 받은 뒤 | `make_the_video_of_the_student.py` | 설명이 들어간 영상(`both_seed_1`). 넣은 횟수가 바로 올라가게 고친 뒤 다른 PC에서 다시 그렸다 |
| `pick_student/student_with_and_without_its_cameras_moments.png` | 결과를 받은 뒤 | `ffmpeg` | 위의 영상의 두 장면(자리 1번과 3번) |
| `real_motors/screen.txt` | 16:38\~17:42 | `pytest`, 아래의 도구들 | 화면의 원문: 테스트 46개, 모터의 값 찾기와 판정, 정책 9개를 배우는 진행, 정책 14개를 세 팔에서 300번씩 시험한 결과와 판정 |
| `real_motors/motors/` | 같은 실행 | `identify_the_motors_of_the_so101.py` | 찾은 모터의 값(배울 때 쓰는 것과 시험할 때 쓰는 것), 오차의 표(24줄), 그림 둘 |
| `real_motors/real_arm_and_two_simulations.mp4` | 같은 실행 | `make_the_video_of_the_replays.py` | 설명이 들어간 영상. 실제 팔의 기록(초록)에 로봇 파일의 모터와 찾은 모터의 팔(노랑)을 겹쳤다. 확인하는 쪽의 에피소드 하나 |
| `real_motors/policies/` | 같은 실행 | `train_so101_pick_with_ppo.py` | 정책 9개의 파일과 학습의 기록. `records_`는 찾은 모터, `robot_file_`은 로봇 파일의 모터로 배웠고, `shaken_`이 붙은 것은 에피소드마다 값을 바꿨다 |
| `real_motors/policies_on_three_arms.csv`, `real_motors/trials_on_three_arms.csv` | 같은 실행 | `try_the_pick_policies_on_three_arms.py` | 정책과 팔마다의 결과(42줄), 시도마다의 결과(12,600줄). 로봇 파일의 모터로 배운 다섯은 `2026-12-27/pick_teacher/`의 `middle_`이다 |
| `real_motors/policies_on_three_arms.png` | 결과를 받은 뒤 | 같은 도구 | 위의 표의 그림. 숫자가 점에 가려 자리를 옮겨 다시 그렸다 |
| `real_motors/the_same_policy_on_two_arms.mp4` | 같은 실행 | `make_the_video_of_the_pick_policies_on_two_arms.py` | 설명이 들어간 영상. 앞의 반은 `middle_seed_3`을 두 팔에서, 뒤의 반은 기록의 팔에서 `middle_seed_3`과 `records_shaken_seed_2`를 돌린 것 |
| `real_motors/real_arm_and_two_simulations_moment.png`, `real_motors/the_same_policy_on_two_arms_moments.png` | 결과를 받은 뒤 | `ffmpeg` | 두 영상의 장면(22초, 13초와 84초) |
| `real_motors/on_another_pc/` | 결과를 받은 뒤 | 위의 도구 둘 | 다른 PC에서 다시 한 것. 모터의 값을 다시 찾으며 MuJoCo Playground의 파일을 더해 쟀다(25줄. 다른 24줄의 오차는 소수 넷째 자리까지 같다). 정책 셋도 다시 시험했다(9줄. 기록의 팔에서 성공한 횟수가 같다) |

카메라 장면을 다른 프로세스로 넘기는 시간을 쟀다(`teleop_eval/picture_ring/`). 데스크톱과 다른 PC에서 돌렸다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `passing_of_pictures/screen.txt` | 21:51\~22:01 | `check_the_cpp_code.sh`, 아래의 도구 둘 | 화면의 원문: C++ 테스트 86개를 보통 빌드와 검사기 둘을 넣은 빌드에서 돌린 것, 재는 진행, 표와 판정 |
| `passing_of_pictures/latency.csv`, `passing_of_pictures/latency_on_a_busy_computer.csv`, `passing_of_pictures/throughput.csv`, `passing_of_pictures/slow_receiver.csv` | 같은 실행 | `summary_of_the_passing_of_pictures.py` | 방법과 크기마다의 지연, 바쁜 PC에서의 지연, 처리량, 읽는 쪽이 느릴 때 카메라가 밀린 장면 |
| `passing_of_pictures/judgements.csv` | 같은 실행 | 같은 도구 | 재기 전에 정한 기준 여섯 개와 잰 값 |
| `passing_of_pictures/runs_of_the_measurement.zip` | 같은 실행 | `measure_the_passing_of_pictures.py` | 장면마다 한 줄씩 적은 판마다의 기록. 풀어서 위의 도구에 주면 같은 표가 나온다 |
| `passing_of_pictures/time_to_pass_a_picture.png`, `passing_of_pictures/camera_with_a_slow_reader.png` | 결과를 받은 뒤 | `draw_the_passing_of_pictures.py` | 크기에 따른 넘기는 시간, 읽는 쪽이 느릴 때 카메라가 낸 장면의 수 |
| `passing_of_pictures/passed_pictures.mp4` | 결과를 받은 뒤 | `make_the_video_of_the_passed_pictures.py` | 설명이 들어간 영상: 읽는 도중에 덮이는 것, 넘기는 시간, 읽는 쪽이 느릴 때의 카메라 |
| `passing_of_pictures/on_another_pc/` | 21:45\~21:55 | 위의 도구들, `read_pictures_with_and_without_borrowing.py` | 다른 PC에서 잰 표와 판정. 그냥 읽은 그림과 빌려 읽은 그림의 표(`pictures_seen.csv`)와 그림(`pictures_the_readers_saw.png`) |

## 2026-12-30

실제 팔에서 처음 돌릴 팔 뻗기를 맞춘 팔에서 다시 배우고, 정책을 ONNX로 바꿨다(`reinforcement_learning/`). 데스크톱에서 돌렸다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `reach_on_the_real_motors/screen.txt` | 03:17\~03:45 | `pytest`, 아래의 도구들 | 화면의 원문: 테스트 84개, 정책 15개를 배우는 진행, 정책 20개를 세 팔에서 목표 300개씩으로 시험한 결과와 판정, ONNX 정책 11개의 확인. 마지막 단계는 다음 일에 쓸 카메라 그림을 뽑은 것이고, 그림은 넣지 않았다 |
| `reach_on_the_real_motors/policies/` | 같은 실행 | `train_so101_reach_with_ppo.py` | 정책 15개의 파일과 설정, 학습의 기록. `records`는 찾은 모터, `shaken`은 에피소드마다 값을 바꿈, `measured`는 실제 팔에서 얻을 수 있는 관측만 씀 |
| `reach_on_the_real_motors/reach_policies_on_three_arms.csv`, `reach_on_the_real_motors/reach_targets_on_three_arms.csv`, `reach_on_the_real_motors/reach_policies_on_three_arms.png` | 같은 실행 | `try_the_reach_policies_on_three_arms.py` | 정책과 팔마다의 결과(60줄), 목표마다의 결과(18,000줄), 닿은 비율의 그림. 로봇 파일의 팔로 배운 다섯은 `2026-12-25/reach_variants/ppo/discount_0.9/`의 정책이다 |
| `reach_on_the_real_motors/before_and_after_on_the_same_arm.mp4` | 같은 실행 | `make_the_explained_videos_of_the_reach_policies.py` | 설명이 들어간 영상. 같은 팔에서 앞의 정책(시드 1)과 다시 배운 정책(`records_shaken_measured`의 시드 1)을 돌린 것 |
| `reach_on_the_real_motors/before_and_after_on_the_same_arm_moment.png` | 결과를 받은 뒤 | `ffmpeg` | 위의 영상의 18.4초 |
| `reach_on_the_real_motors/onnx/onnx_policies.csv` | 같은 실행 | `export_the_policies_to_onnx.py`, `check_the_onnx_policies.py` | ONNX로 바꾼 정책 11개의 확인(팔 뻗기 다섯, 블록 집어 넣기 셋, 카메라만 보는 student 셋) |
| `reach_on_the_real_motors/onnx/reach_seed_1/` \~ `reach_seed_5/` | 같은 실행 | `export_the_policies_to_onnx.py` | 실제 팔에 올릴 팔 뻗기의 ONNX 파일과, 확인할 때 쓰는 관측 2,000개와 답. 파일에 남아 있던 만든 PC의 경로는 결과를 받은 뒤 `leave_only_the_computation`으로 지웠고, 지운 파일도 답이 같은지 다른 PC에서 다시 확인했다. 표의 크기는 지우기 전의 것이다. 다른 정책 여섯의 ONNX는 크기 때문에 넣지 않았다(`policy.pt`에서 다시 만들 수 있다) |

학습한 정책으로 ROS 2의 팔을 실제 시간으로 움직이고, 고장을 내고, 다시 살아나는지 쟀다(`teleop_eval/ros2/`). 시뮬레이션의 팔이고, 데스크톱과 다른 PC에서 돌렸다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `arm_on_ros2/screen.txt` | 14:35\~16:52 | `set_up.sh`, `check_the_ros2_code.sh`, 아래의 도구들 | 화면의 원문: 설치, 빌드와 시험, 재는 진행, 판정 |
| `arm_on_ros2/delays/` | 같은 실행 | `measure_the_delay_the_policy_bears.py` | 지연 여섯 가지와 정책 둘의 성공률(12줄)과 시도마다의 결과 |
| `arm_on_ros2/before/`, `arm_on_ros2/after/` | 같은 실행 | `measure_the_running_arm.sh` | 찍힌 순간의 팔을 보는 정책과 앞을 내다보는 정책: 시도, 장면에서 모터까지의 시간, 목표를 끊고 멈춘 시간, 판정. `motion_2.npz`는 2번째 시도의 움직임이다 |
| `arm_on_ros2/delays_of_the_cameras.csv` | 같은 실행 | `find_the_delays_of_the_cameras.py` | 카메라를 늦춘 시간과 기록에서 찾은 지연, 세 번 |
| `arm_on_ros2/faults/` | 같은 실행 | `try_the_faults.sh` | 일곱 가지 고장을 10번씩: 멈춘 때, 더 간 거리, 알아챈 때, 되살아난 때 |
| `arm_on_ros2/task_with_faults/`, `arm_on_ros2/task_of_the_weaker_policy/` | 같은 실행 | `put_the_blocks_into_the_box.sh` | 행동 트리로 넣은 블록 28개(두 개에 한 번씩 고장)와, 지연을 모르는 정책으로 넣은 15개. `block_*.npz`는 블록 2, 10, 12, 20의 움직임과 상태다 |
| `arm_on_ros2/publishing/` | 같은 실행의 끝(다음 날 11:32\~11:34) | `time_the_publishing.py` | 노드가 죽고 새로 켜지는 동안 그림을 내는 데 걸린 시간(CycloneDDS). Fast DDS는 돌아오지 않아, 끄기 전에 남긴 프로세스의 목록이다 |
| `arm_on_ros2/success_by_delay.png`, `arm_on_ros2/block_pushed.png` | 결과를 받은 뒤 | `draw_the_running_arm.py` | 지연에 따른 성공률, 같은 자리의 블록이 집히기 전에 밀려난 거리 |
| `arm_on_ros2/times_after_a_fault.png`, `arm_on_ros2/blocks_and_attempts.png`, `arm_on_ros2/time_to_publish.png` | 결과를 받은 뒤 | `draw_the_recovery.py` | 고장 뒤의 시간, 블록을 몇 번 만에 넣었는지, 그림을 내는 데 걸린 시간(이것만 다른 PC에서 잰 것이다) |
| `arm_on_ros2/videos/before_and_after.mp4`, `arm_on_ros2/videos/recovery.mp4` | 결과를 받은 뒤 | `make_the_video_of_the_running_arm.py`, `make_the_video_of_the_recovery.py` | 설명이 들어간 영상. 데스크톱의 기록을 다시 그렸다 |
| `arm_on_ros2/videos/`의 나머지 14개 | 2026-12-30 | `teleop_eval/ros2/README.md`의 '기록을 영상으로' | 설명이 들어간 영상. 다른 PC의 기록을 다시 그렸다 |
| `arm_on_ros2/on_another_pc/` | 2026-12-30 | 위의 도구들 | 다른 PC에서 잰 표와 판정. 지연은 한 칸에 100번씩이다 |

## 2026-12-31

손가락이 여럿인 두 손(LEAP 손, ALLEX의 오른손)으로 정육면체를 돌리는 정책 9개를 학습하고 평가했다(`reinforcement_learning/`). 데스크톱에서 실행했다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `cube_on_the_hands/screen.txt` | 12월 30일 23:23\~31일 03:34 | `pytest`, 아래의 프로그램들 | 화면에 출력된 그대로의 기록: 테스트 43개, 학습하기 전의 확인, 정책 9개를 학습하는 과정, 평가와 판정. 프로그램의 이름은 실행할 때의 이름이다 |
| `cube_on_the_hands/leap/hand_policies.csv`, `cube_on_the_hands/allex/hand_policies.csv` | 같은 실행 | `evaluate_cube_rotation_policies.py` | 세 조건(원래 모델, 물리 계산의 시간 간격을 절반으로 줄인 모델, 값을 바꾼 모델)에서 정책마다 돌린 바퀴 수와 떨어뜨린 비율 |
| `cube_on_the_hands/leap/hand_trials.csv`, `cube_on_the_hands/allex/hand_trials.csv` | 같은 실행 | `evaluate_cube_rotation_policies.py` | 에피소드마다 한 행 |
| `cube_on_the_hands/leap/speed_of_the_joints.csv`, `cube_on_the_hands/allex/speed_of_the_joints.csv` | 결과를 받은 뒤 | `measure_finger_joint_speeds.py` | 손가락 관절이 움직인 속도. 위의 평가에서 정책마다 기록한 에피소드 8개의 움직임으로 측정했다 |
| `cube_on_the_hands/leap/policies/`, `cube_on_the_hands/allex/policies/` | 같은 실행 | `train_cube_rotation_with_ppo.py` | 정책 파일, 설정, 학습하는 동안의 기록. `by_feel`은 정육면체를 보지 않은 것, `by_sight`는 본 것이다 |
| `cube_on_the_hands/leap/learning_of_the_hand.png`, `cube_on_the_hands/allex/learning_of_the_hand.png` | 결과를 받은 뒤 | `plot_cube_rotation_learning.py` | 학습하는 동안의 바퀴 수와 떨어뜨린 비율, 학습한 뒤의 평가 결과 |
| `cube_on_the_hands/leap/cube_on_the_hand_of_leap.mp4`, `cube_on_the_hands/allex/cube_on_the_hand_of_allex.mp4` | 결과를 받은 뒤 | `render_cube_rotation_video.py` | 설명이 들어간 영상: 무작위로 움직이는 손과 학습한 손. 움직임은 위의 평가에서 기록한 것이다 |
| `cube_on_the_hands/moment.png` | 결과를 받은 뒤 | `ffmpeg` | 두 영상의 14초 장면 |

다른 PC에서 실행한 것도 있다. 학습하기 전에 자세를 찾은 기록과, 2026-12-27에 학습한 블록 집기 정책을 물리 계산의 시간 간격을 줄여서 다시 평가한 결과다.

| 파일 | 명령 | 내용 |
|---|---|---|
| `on_another_pc/pose_of_the_hand_of_allex/` | `search_cube_holding_pose.py` | ALLEX의 손이 정육면체를 받쳐 드는 자세를 찾은 기록 |
| `on_another_pc/pick_policies_with_finer_physics/` | `try_the_pick_policies_with_finer_physics.py` | 2026-12-27에 학습한 블록 집기 정책 5개를 평가한 결과. 물리를 1/300초, 1/600초, 1/1200초 간격으로 계산하면서 에피소드 300개씩 실행했다 |

살사 춤을 따라 하는 정책을 4,000번 더 학습시키고, 실패하는 원인을 찾았다(`reinforcement_learning/`). 학습과 평가는 데스크톱에서, 원인을 찾는 계산은 다른 PC에서 실행했다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `salsa_again/screen.txt` | 03:34\~05:47 | 학습, 아래의 프로그램들 | 화면에 출력된 그대로의 기록: 추가로 학습하는 과정, 에피소드 100개의 평가, 세게 밀기 |
| `salsa_again/tracking_training.csv` | 같은 실행 | `extract_tracking_training_log.py` | 반복마다 넘어지지 않고 따라 한 시간, 보상, 몸체 위치의 차이(4,000번\~7,999번) |
| `salsa_again/tracking_of_the_motions.csv`, `salsa_again/tracking_trials.csv` | 같은 실행 | `evaluate_tracking_policies.py` | 평가의 요약과, 에피소드마다 한 행 |
| `salsa_again/pushes_of_the_g1.csv`, `salsa_again/pushes_of_the_g1.png` | 같은 실행 | `evaluate_g1_push_recovery.py` | 학습할 때보다 세게 한 번 민 결과 |
| `salsa_again/policies/61_01.npz` | 같은 실행 | `g1_tracking_policy.py` | 8,000번 학습한 정책 |
| `salsa_again/on_another_pc/friction_the_motions_need.csv` | 결과를 받은 뒤 | `analyze_motion_friction.py` | 세 동작을 그대로 따라 하는 데 필요한 마찰 계수 |
| `salsa_again/on_another_pc/trials_on_the_floors.csv` | 결과를 받은 뒤 | `analyze_motion_friction.py` | 에피소드 400개마다, 바닥의 마찰 계수와 끝까지 갔는지. 마찰 계수는 에피소드의 시드로 다시 구한 것이다 |
| `salsa_again/on_another_pc/friction_and_the_trials.png`, `salsa_again/on_another_pc/screen.txt` | 결과를 받은 뒤 | `analyze_motion_friction.py` | 위의 두 표를 그린 그림과, 화면에 출력된 그대로의 기록 |

실제 책상의 이미지로 카메라의 위치, 관절의 영점, 블록과 상자의 위치를 추정했다(`reinforcement_learning/`). 데스크톱에서 실행했다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `camera_and_zeros/screen.txt` | 05:55\~06:04 | `pytest`와 아래의 프로그램들 | 화면 기록: 테스트 33개, 값을 추정하는 과정, 확인 4가지와 판정. 이름을 바꾸기 전의 코드로 실행한 기록이다 |
| `camera_and_zeros/scene_of_the_pictures.json` | 같은 실행 | `estimate_camera_and_joint_zeros.py` | 추정한 값: 카메라, 관절마다 더할 각도, 이미지의 지연, 상자와 블록 48개의 위치와 방향. 2027-01-02에 항목 이름만 바꿨다 |
| `camera_and_zeros/misfits_of_the_pictures.csv` | 같은 실행 | `estimate_camera_and_joint_zeros.py` | 이미지마다 팔의 윤곽 사이의 거리(추정용 53장, 검증용 48장, 검증용 48장에 영점을 더하지 않았을 때). 2027-01-02에 열 이름만 바꿨다 |
| `camera_and_zeros/search_with_known_answers.csv` | 같은 실행 | `validate_scene_estimation.py` | 정답을 아는 이미지에서 추정한 값과 정답. 2027-01-02에 열 이름만 바꿨다 |
| `camera_and_zeros/reach_with_and_without_the_zeros.csv` | 같은 실행 | `try_the_zeros_of_the_real_arm.py` | 정책 다섯이 목표마다 남긴 거리. 코드가 여긴 거리와 진짜 거리 |
| `camera_and_zeros/arm_on_the_pictures.png` | 2027-01-02 | `draw_arm_overlay.py` | 시뮬레이션의 팔을 실제 이미지의 팔에 겹친 그림. 실제 이미지에서는 팔, 블록, 상자의 색만 남겼다. 글자를 고치려고 다른 PC에서 다시 그렸다 |

사진은 `2026-12-12/`의 데이터셋에서 꺼냈고, 이 저장소에 넣지 않았다.

Isaac Lab에서 배운 걷기 정책 셋을 MuJoCo로 옮겨 걷게 했다(`reinforcement_learning/`). 물리와 정책 모두 CPU로 셈했다. 결과는 다른 PC에서 나온 것이다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `walk_in_mujoco/walk_in_mujoco.csv` | 평가하기 전에 합격 기준을 정함 | `evaluate_walking_in_mujoco.py --episodes 200` | 로봇과 조건마다 한 줄. 넘어진 비율, 명령한 속도와 실제 속도의 차이 |
| `walk_in_mujoco/walks.csv` | 같은 날 | 위와 같음 | 에피소드마다 한 줄(시드, 넘어졌는지, 몇 초 동안 걸었는지) |
| `walk_in_mujoco/falls_when_things_change.png` | 결과를 받은 뒤 | `plot_walking_evaluation.py` | 조건을 하나씩 바꿨을 때 넘어진 비율 |
| `walk_in_mujoco/walk_in_mujoco.mp4`, `walk_in_mujoco/scenes_walk_in_mujoco.jpg` | 결과를 받은 뒤 | `render_sim_to_sim_walking_video.py` | 설명이 들어간 영상과 그 장면들 |

2027-01-01에 소스의 이름을 바꾸면서(`docs/decisions/0030-write-plain-korean-and-name-with-domain-terms.md`) 위 두 표의 열 이름도 함께 바꿨다: `walks` → `episodes`, `percent_of_falls` → `fall_rate_percent`, `miss_of_the_speed` → `velocity_error_mps`, `miss_of_the_turning` → `yaw_rate_error_radps`, `seconds` → `duration_s`. 값은 바뀌지 않았다. 그래프와 영상은 같은 표와 같은 시드로 다시 만들었고, 달라진 것은 화면의 글뿐이다.

실제 팔의 시범에서 시작하는 강화학습의 결과다(`reinforcement_learning/`). 시범은 실제 팔로 기록한 것이고, 학습과 평가는 모두 시뮬레이션에서 했다. 데스크톱에서 실행했다.

표의 열 이름과, 정책 파일(`correction.pt`, `follower.pt`)에 함께 저장된 학습 설정의 항목 이름은 소스의 이름을 바꿀 때 함께 바꿨다(`docs/decisions/0030-write-plain-korean-and-name-with-domain-terms.md`). 값과 신경망의 가중치는 실행했을 때의 것 그대로다. 화면 기록(`training_screen.txt`)은 이름을 바꾸기 전의 코드가 출력한 것이라, 옛 파일 이름과 옛 표현이 들어 있다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `learning_from_the_demonstrations/desk/replays_on_two_desks.csv` | 06:05\~11:27 | `compare_demonstration_replay_on_two_scenes.py` | 시범마다 두 가지 책상에서 재생한 결과. 관절의 기록만으로 추정한 책상과 사진에서 측정한 책상이다 |
| `learning_from_the_demonstrations/policies/imitation/` | 같은 실행 | `train_act_on_demonstrations.py` | 시범을 모방하도록 학습한 정책(ACT)의 학습 기록과, 학습에 쓴 시범의 목록. 신경망 파일(`act.pt`)은 91MB라서 넣지 않았다 |
| `learning_from_the_demonstrations/policies/corrected/` | 같은 실행 | `train_residual_policy_with_ppo.py` | 모방 정책의 출력에 더하는 보정. 시드마다 신경망(`correction.pt`), 학습 기록, 화면 기록이 있다 |
| `learning_from_the_demonstrations/policies/follower/` | 같은 실행 | `train_tracking_policy_with_ppo.py` | 시범을 따라가도록 학습한 정책. 시드마다 신경망(`follower.pt`), 기준 동작으로 쓴 시범의 목록, 학습 기록이 있다 |
| `learning_from_the_demonstrations/policies/scratch_success/`, `learning_from_the_demonstrations/policies/scratch_stages/` | 같은 실행 | `train_residual_policy_with_ppo.py` | 비교 대상 둘. 모방 정책 없이 같은 보상으로 학습한 정책과, 사람이 다섯 단계로 설계한 보상으로 학습한 정책이다 |
| `learning_from_the_demonstrations/policies_on_the_real_desk.csv`, `learning_from_the_demonstrations/learning_from_the_demonstrations.png` | 같은 실행. 그림은 2027-01-02에 다시 그림 | `evaluate_policies_on_real_table.py`, `plot_learning_from_demonstrations.py` | 정책마다 두 구역에서 에피소드 300개씩 평가한 성공률과 그 그림. 그림은 같은 표로 다시 그렸고, 달라진 것은 글자뿐이다 |
| `learning_from_the_demonstrations/following_of_the_demonstrations.csv` | 같은 실행 | `evaluate_demonstration_tracking.py` | 정책이 기준 동작에서 벗어난 거리와 각도 |
| `learning_from_the_demonstrations/imitation_and_correction.mp4`, `learning_from_the_demonstrations/replay_and_following.mp4` | 2027-01-02 | `render_demonstration_learning_videos.py` | 설명이 들어간 영상. 자막을 고치려고 같은 정책 파일과 같은 평가 에피소드로 다시 만들었다 |

언어 모델이 강화학습의 보상을 쓰고 고친 실험의 기록이다(`reinforcement_learning/`). 모두 시뮬레이션이다. 데스크톱에서 실행했다.

표의 열 이름, 학습 결과 파일(`result.json`)의 항목 이름, 대화 기록(`conversation.jsonl`)에서 프로그램이 붙인 항목 이름(걸린 시간, 도구 호출, 토큰 수)은 소스의 이름을 바꿀 때 함께 바꿨다(`docs/decisions/0030-write-plain-korean-and-name-with-domain-terms.md`). 값과 신경망의 가중치는 그대로다. 에이전트에게 준 글과 에이전트가 쓴 글, 학습할 때 화면에 나온 글(`training_screen.txt`)도 실행했을 때 그대로다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `agent_that_writes_rewards/experiment/` | 13:58\~21:59 | `run_agent_reward_experiment.py` | 회차마다 에이전트가 쓴 보상 코드(`reward.py.txt`. 언어 모델이 쓴 그대로다. 저장소의 코드 규칙 검사를 받지 않도록 .txt를 붙였다), 환경 설정, 학습 결과, 주고받은 메시지(`conversation.jsonl`), 후보 목록(`candidates.csv`) |
| `agent_that_writes_rewards/policies/` | 같은 실행 | `train_candidate.py` | 에이전트가 고른 후보와 사람이 설계한 보상으로 끝까지 학습한 정책. 시드마다 신경망, 학습 기록, 화면 기록이 있다 |
| `agent_that_writes_rewards/adaptation/` | 같은 실행 | `run_agent_arm_adaptation.py` | 학습한 정책을 모터 값이 다른 팔에 맞춘 기록. 회차마다의 모터 값, 정책, 결과가 있다 |
| `agent_that_writes_rewards/scene/scene_of_the_records.json` | 같은 실행 | 이전 결과를 복사 | 실험에 쓴 시뮬레이션의 책상. 시범의 관절 기록에서 추정한 배치다 |
| `agent_that_writes_rewards/rewards_of_the_agent_and_a_person.csv` | 같은 실행 | `compare_agent_and_human_rewards.py` | 두 보상으로 학습한 정책을 같은 평가 에피소드로 비교한 표 |
| `agent_that_writes_rewards/work_of_the_agent.png` | 2027-01-02에 다시 그림 | `plot_agent_experiment.py` | 실험 결과를 그린 그림. 같은 기록으로 그렸다 |
| `agent_that_writes_rewards/work_of_the_agent.mp4` | 2027-01-02 | `render_agent_experiment_video.py` | 설명이 들어간 영상. 자막을 고치려고 같은 정책과 기록으로 다시 만들었다 |

## 2027-01-01

손의 과제에서 하나씩 빼고 다시 학습한 결과다(`reinforcement_learning/`). 빼지 않고 학습한 것은 `2026-12-31`의 결과다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `parts_of_the_hand_task/leap/policies/`, `parts_of_the_hand_task/allex/policies/` | 12월 31일 22:00\~1월 1일 07:45 | `train_cube_rotation_with_ppo.py` | 뺀 것과 시드마다 폴더 하나. 정책, 학습 기록, 화면에 출력된 기록 |
| `parts_of_the_hand_task/leap/hand_policies.csv`, `parts_of_the_hand_task/allex/hand_policies.csv` | 같은 실행 | `evaluate_cube_rotation_policies.py` | 정책마다 25초짜리 에피소드 1,024개로 평가한 결과 |
| `parts_of_the_hand_task/comparison/` | 결과를 받은 뒤, 다른 PC에서 | `compare_cube_rotation_ablations.py` | 바퀴 수, 떨어뜨린 비율, 처음으로 기준을 통과한 시점을 비교한 표와 그림. 저장한 정책과 학습을 마쳤을 때의 정책을 따로 적는다 |

살사 춤의 재생 속도를 바로잡고 다시 학습시켰다(`reinforcement_learning/`). 데스크톱에서 실행했다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `salsa_right_speed/screen.txt` | 1월 1일 00:21\~약 05:20 | 학습, 아래의 프로그램들 | 화면에 출력된 그대로의 기록: 재생 속도 확인, 로봇의 동작으로 바꾸기, 학습하는 과정, 에피소드 100개의 평가, 세게 밀기 |
| `salsa_right_speed/tracking_training.csv`, `salsa_right_speed/tracking_training.png` | 결과를 받은 뒤 | `extract_tracking_training_log.py` | 반복마다 넘어지지 않고 따라 한 시간, 보상, 몸체 위치의 차이 |
| `salsa_right_speed/tracking_of_the_motions.csv`, `salsa_right_speed/tracking_trials.csv` | 같은 실행 | `evaluate_tracking_policies.py` | 평가의 요약과, 에피소드마다 한 행 |
| `salsa_right_speed/pushes_of_the_g1.csv`, `salsa_right_speed/pushes_of_the_g1.png` | 같은 실행 | `evaluate_g1_push_recovery.py` | 학습할 때보다 세게 한 번 민 결과 |
| `salsa_right_speed/friction_the_motions_need.csv` | 같은 실행 | `analyze_motion_friction.py` | 속도를 바로잡은 춤을 그대로 따라 하는 데 필요한 마찰 계수 |
| `salsa_right_speed/policies/61_01.npz` | 같은 실행 | `g1_tracking_policy.py` | 8,000번 학습한 정책 |
| `salsa_right_speed/g1_follows_a_person_61_01_right_speed.mp4` | 결과를 받은 뒤 | `render_tracking_video.py` | 속도를 바로잡은 춤을 따라 하는 로봇 |
| `salsa_right_speed/salsa_wrong_speed_and_right_speed.mp4` | 결과를 받은 뒤 | `render_wrong_speed_video.py` | 무엇이 문제였고, 바로잡은 뒤 어떻게 달라졌는지 |

보행 정책을 추가로 학습시키고 평가했다(`reinforcement_learning/`). 물리 계산과 신경망의 학습 모두 CPU로 했다. 데스크톱에서 실행했다.

표와 학습 기록의 열 이름은 소스의 이름을 바꿀 때 함께 바꿨다(`docs/decisions/0030-write-plain-korean-and-name-with-domain-terms.md`). 값은 실행했을 때의 것 그대로다. 화면 기록(`screen.txt`)은 이름을 바꾸기 전의 코드가 출력한 것이라, 옛 파일 이름과 옛 표현이 들어 있다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `walk_with_delay/before/walk_in_mujoco.csv` | 13:27\~20:06 | `evaluate_walking_in_mujoco.py` | 추가 학습 전의 정책을 평가한 표. 조건마다 에피소드 200번. 같은 실행에서 평가한 울퉁불퉁한 바닥의 줄(`bumps_*`)도 들어 있다 |
| `walk_with_delay/policies/*/` | 같은 실행 | `train_walking_with_action_delay.py` | 정책(`policy.pt`), 학습 기록(`training_log.csv`), 학습의 요약(`facts_of_the_training.json`). 폴더 이름은 로봇, 학습 방법, 시드 순서다. 저장소에 넣을 때 `policy.pt`에서 소스 파일의 경로 기록을 지웠다(`strip_source_paths`). 정책의 출력은 그대로다 |
| `walk_with_delay/walks/*/` | 같은 실행 | `evaluate_walking_in_mujoco.py --policy` | 추가 학습한 정책마다 평가한 표. 에피소드마다 한 줄인 표와 조건마다 한 줄인 표 |
| `walk_with_delay/walk_with_delay.csv`, `walk_with_delay/falls_with_delay.png` | 같은 실행. 그래프는 2027-01-01에 다시 그림 | `compare_walking_with_action_delay.py` | 학습 방법을 비교한 표와 그래프. 그래프는 같은 표로 다시 그렸고, 달라진 것은 글자뿐이다 |
| `walk_with_delay/walk_with_delay.mp4` | 2027-01-02, 다른 PC | `render_walking_video_with_action_delay.py` | 설명이 들어간 영상. 자막을 고치려고 같은 정책 파일과 같은 시드로 다른 PC에서 다시 만들었다 |

같은 날, 이전에 올린 정책 파일 11개(`2026-12-25/isaac_lab/`, `2026-12-26/isaac_sim/`, `2026-12-26/locomotion/`, `2026-12-27/go2_locomotion/` 아래의 `exported/policy.pt`)에서 소스 파일의 경로 기록을 지웠다(`strip_source_paths`). 파일마다 같은 입력을 넣어 출력이 지우기 전과 같은지 확인했다.

울퉁불퉁한 바닥에서 보행 정책을 추가로 학습시키고 평가했다(`reinforcement_learning/`). 물리 계산과 신경망의 학습 모두 CPU로 했다. 데스크톱에서 실행했고, 영상만 다른 PC에서 만들었다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `walk_on_bumps/before/walk_in_mujoco.csv` | 13:27\~20:06 | `evaluate_walking_in_mujoco.py` | 추가 학습 전의 정책을 평가한 표. 조건마다 에피소드 200번. `walk_with_delay/before/`의 표와 같은 파일이다 |
| `walk_on_bumps/policies/*/` | 같은 실행 | `train_walking_on_uneven_terrain.py` | 정책(`policy.pt`), 학습 기록(`training_log.csv`), 학습의 요약(`facts_of_the_training.json`). 폴더 이름은 로봇, `bumps`, 시드 순서다. 저장소에 넣을 때 `policy.pt`에서 소스 파일의 경로 기록을 지웠다(`strip_source_paths`) |
| `walk_on_bumps/walks/*/` | 같은 실행 | `evaluate_walking_in_mujoco.py --policy` | 추가 학습한 정책마다 평가한 표. 에피소드마다 한 줄인 표와 조건마다 한 줄인 표 |
| `walk_on_bumps/walk_on_bumps.csv`, `walk_on_bumps/falls_on_bumps.png` | 같은 실행. 그래프는 2027-01-01에 다시 그림 | `compare_walking_on_uneven_terrain.py` | 정책을 비교한 표와 그래프. 그래프는 같은 표로 다시 그렸고, 달라진 것은 글자뿐이다 |
| `walk_on_bumps/walk_on_bumps.mp4` | 2027-01-02, 다른 PC | `render_walking_video_on_uneven_terrain.py` | 설명이 들어간 영상. 왼쪽은 지연을 넣어 추가 학습한 정책(시드 1), 오른쪽은 위의 정책(시드 1)이다. 데스크톱에서 만든 영상은 추가 학습 전의 정책이 넘어지는 에피소드를 40번 안에서만 찾아서, H1과 G1은 왼쪽과 오른쪽이 똑같이 걸었다. 400번까지 찾도록 고친 뒤 다른 PC에서 다시 만들었다 |

## 2027-01-02

말로 지시하면 세 계층(상위 모델, 검출, 강화학습 정책)이 나눠서 수행하는 것을 평가한 기록이다(`reinforcement_learning/`). 모두 시뮬레이션이다. 데스크톱에서 실행했다.

지시 문장과 상위 모델이 답한 글(`three_layers.jsonl`)은 실행했을 때의 글 그대로다. 지시의 종류(`kind`)와 끝난 이유(`outcome`)에 적힌 이름은 실행한 뒤에 알기 쉬운 말로 바꿨다(예: 빗대기 → 비유). 숫자는 바꾸지 않았다.

| 파일 | 시각 | 명령 | 내용 |
|---|---|---|---|
| `three_layers/model_rl/`, `three_layers/model_act_and_rl/` | 10:45\~12:10 | `evaluate_three_layer_system.py --planner model` | 상위 모델이 계획을 세운 지시 60개. 지시마다 한 행인 표(`three_layers.csv`), 집으러 간 시도마다 한 행인 표(`three_layers_picks.csv`), 상위 모델이 답한 계획과 시도마다의 결과(`three_layers.jsonl`) |
| `three_layers/answer_rl/`, `three_layers/answer_act_and_rl/`, `three_layers/answer_act/` | 같은 실행 | `evaluate_three_layer_system.py --planner answer` | 같은 지시를, 상위 모델 대신 정답으로 만든 계획으로 수행한 것. 하위 계층만의 결과다 |
| `three_layers/what_the_upper_layer_sees.csv` | 같은 실행 | `evaluate_planner_perception.py` | 상위 모델이 이미지에서 답한 블록의 이름, 경계 상자의 위치, 상자 안에 있는지 |
| `three_layers/error_the_policy_takes_rl.csv`, `three_layers/error_the_policy_takes_act_and_rl.csv` | 같은 실행 | `evaluate_localization_error_tolerance.py` | 카메라 위치에 오차를 주어서 블록의 위치를 틀리게 검출하게 했을 때의 집기 성공률 |
| `three_layers/seeds_that_were_chosen.csv` | 같은 실행 | 실행 스크립트 | 하위 계층에 쓴 정책의 시드. 정책의 신경망과 책상의 배치는 `2026-12-31/learning_from_the_demonstrations/`에 있다 |
| `three_layers/three_layers.png` | 같은 실행 | `plot_three_layer_results.py` | 결과를 그린 그림 |
| `three_layers/three_layers.mp4` | 같은 실행 | `render_three_layer_video.py --planner recorded` | 설명이 들어간 영상. 상위 모델의 계획은 평가할 때 기록한 것을 다시 실행했다 |
