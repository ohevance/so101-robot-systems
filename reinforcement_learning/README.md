# reinforcement_learning: 시뮬레이션 환경과 강화학습

SO-101과 실제 과제(블록을 집어 상자에 넣기)의 책상을 MuJoCo로 옮긴 장면이다. 그 위에 과제 환경을 만들었다. 블록을 집어 상자에 넣는 에피소드 하나를 실제 평가와 같은 규칙으로 실행하고, 성공을 자동으로 판정한다. 강화학습의 첫 과제인 팔 뻗기의 환경과 PPO, SAC 학습도 여기에 있다. 하이퍼파라미터와 과제 설정을 하나씩 바꿔 비교한 결과도 여기에 있다.

![MuJoCo로 옮긴 SO-101과 책상](../results/2026-12-23/scene_overview.png)

## 파일

| 파일 | 하는 일 |
|---|---|
| `fetch_so101_model.sh` | SO-101의 MuJoCo 모델을 MuJoCo Menagerie에서 정해 둔 커밋으로 받는다 |
| `so101_table_scene.py` | 로봇 모델을 읽고 책상, 조명, 위쪽 카메라, 블록, 상자를 추가해 MuJoCo 모델을 만든다 |
| `check_table_scene.py` | 장면의 치수와 상태를 출력하고, 물리 계산의 속도를 측정하고, 이미지 3장과 영상 하나를 저장한다. MuJoCo의 창으로 장면을 볼 수도 있다 |
| `so101_table_judgment.py` | 블록이 상자 안에 있는지를 조건 세 가지로 판정한다(숫자만 받는 함수) |
| `so101_table_environment.py` | 과제 환경(Gymnasium)이다. 블록을 집어 상자에 넣는 한 에피소드를 실제 평가와 같은 규칙으로 실행한다 |
| `look_at_the_table_environment.py` | 과제 환경을 실행해 판정 결과를 출력하고, 화면 아래에 판정이 나오는 영상 하나와 이미지 3장, 표 하나를 저장한다 |
| `so101_reach_environment.py` | 팔 뻗기 환경(Gymnasium)이다. 손끝을 목표 위치로 보내고 그 위치에 머물게 한다. 목표는 4초마다 바뀐다 |
| `ppo.py` | PPO 알고리즘이다. 액터와 크리틱의 신경망, 어드밴티지(GAE) 계산, 손실, 신경망 업데이트(PyTorch) |
| `so101_reach_policy.py` | 학습한 정책을 저장하고 불러오고, 고정한 목표들로 탐색 잡음 없이 평가한다 |
| `train_reach_policy_with_ppo.py` | 팔 뻗기를 PPO로 학습한다. 정책 파일과 학습 기록(표)을 저장한다 |
| `evaluate_reach_policy.py` | 학습한 정책을 목표 300개로 평가하고, 그래프 2장과 영상 하나, 표 하나를 저장한다 |
| `inspect_reach_episode.py` | 평가의 에피소드 하나를 다시 실행해 0.5초마다 손끝, 관절 각도, 접촉한 부분을 출력하고 영상으로 저장한다 |
| `render_reach_policy_videos.py`, `explained_videos_of_the_reach_policies.json` | 정책을 다시 실행해 설명이 들어간 영상을 만든다. json은 만들 영상의 목록이다 |
| `explained_video.py`, `reach_policy_replay.py` | 위의 프로그램이 쓰는 모듈이다. 설명 카드와 색을 그리고, 스텝마다 정상인지 문제인지 판단한다 |
| `add_video_explanation.py`, `explanations_of_other_videos.json` | 이미 만든 영상에 설명을 넣는다. json에는 영상마다 넣을 글이 들어 있다 |
| `so101_pick_environments.py` | 블록 집어 넣기를 학습하는 환경이다. 환경 여러 개를 `mujoco.rollout`으로 동시에 계산한다. 관측, 명령(action), 보상이 들어 있다 |
| `starting_states_of_the_pick_task.py` | 학습을 과제의 중간에서 시작할 때 쓰는 상태를, 미리 정한 동작으로 만든다 |
| `train_pick_policy_with_ppo.py`, `so101_pick_policy.py` | 블록 집어 넣기를 PPO로 학습한다. 정책을 저장하고 불러오고, 과제 환경에서 평가한다 |
| `evaluate_pick_policies.py`, `render_pick_policy_video.py` | 정책마다 에피소드 300개로 평가해 판정하고, 표와 그래프, 설명이 들어간 영상을 만든다 |
| `pictures_of_the_pick_task.py`, `so101_student_policy.py` | 카메라 2대의 작은 이미지를 렌더링한다. student는 그 이미지와 관절의 값만 입력으로 받는 정책이다 |
| `train_pick_student.py` | PPO로 학습한 정책을 teacher로 삼아 student를 학습시킨다(DAgger) |
| `evaluate_pick_students.py`, `render_student_video.py` | teacher와 같은 에피소드 300개로 student를 평가해 판정하고, 표와 그래프, 설명이 들어간 영상을 만든다 |
| `motors_of_the_so101.py` | 모터의 값(버티는 힘, 움직임을 늦추는 힘, 마찰, 회전자의 관성, 지연)과 그 값을 모델에 적용하는 함수다. 에피소드마다 값을 무작위로 바꾸는 코드도 여기에 있다 |
| `joint_records_of_the_follower.py`, `extract_joint_records.py` | 실제 팔의 관절 기록을 읽는다. 두 번째 프로그램은 LeRobot 데이터셋에서 숫자만 꺼내 그 기록을 만든다(`pyarrow`가 있어야 한다) |
| `joint_record_replay.py`, `identify_so101_motors.py` | 기록된 명령으로 시뮬레이션의 팔을 움직여 실제 기록과의 차이를 측정하고, 그 차이가 가장 작아지는 모터의 값을 찾아 판정한다 |
| `evaluate_pick_policies_on_three_arms.py` | 블록 집어 넣기 정책을 모터의 값이 다른 팔 3가지에서 에피소드 300개씩 평가해 판정한다 |
| `evaluate_reach_policies_on_three_arms.py`, `draw_arm_comparison_bars.py` | 팔 뻗기 정책을 같은 팔 3가지에서 목표 300개로 평가해 판정한다. 두 번째 파일은 두 평가가 함께 쓰는 막대그래프를 그린다 |
| `policies_in_onnx.py`, `export_policies_to_onnx.py` | 정책을 ONNX로 변환하고, 같은 에피소드를 PyTorch와 ONNX로 실행해 결과를 비교한다. 다른 기기에서 확인할 때 쓸 관측과 정답도 저장한다 |
| `check_onnx_policies.py` | 저장해 둔 관측에서 ONNX 정책이 같은 명령을 내는지, 계산에 시간이 얼마나 걸리는지 확인한다. numpy와 ONNX Runtime만 쓰므로 Jetson에서도 실행된다 |
| `render_replay_video.py`, `render_pick_policies_on_two_arms_video.py` | 기록을 재생한 결과와, 모터의 값이 다른 팔 2가지에서 실행한 정책을 설명하는 영상을 만든다 |
| `run_reach_policy_on_arm.py`, `follower_of_the_so101.py` | ONNX로 변환한 팔 뻗기 정책으로 팔을 움직인다. 실제 팔과 시뮬레이션의 팔을 같은 코드로 움직인다 |
| `arm_guard.py`, `arm_watchdog.py`, `gap_keeper.py`, `guard_limits.py` | 정책과 팔 사이의 안전 장치다. 순서대로, 목표를 통과시킬지 고칠지 멈출지 판단하는 코드, 비정상인 스텝을 세는 코드, 틈이 남는 목표를 계산하는 코드, 한계값과 그 근거 |
| `arm_shape.py` | 손끝의 위치, 목표를 주었을 때 팔이 도달할 자세, 팔과 책상 사이의 틈, 팔의 두 부분 사이의 틈을 계산한다 |
| `evaluate_guard.py`, `guard_episodes.py`, `arm_faults.py` | 시뮬레이션의 팔에 고장을 넣어 안전 장치를 평가하고 판정한다 |
| `render_guard_video.py` | 안전 장치가 없는 팔과 있는 팔을 나란히 보여 주는, 설명이 들어간 영상을 만든다 |
| `estimate_camera_and_joint_zeros.py` | 실제 책상의 이미지와 관절의 기록으로 카메라의 위치, 관절의 영점, 블록과 상자의 위치를 추정한다 |
| `scene_in_the_pictures.py` | 그 값들을 한꺼번에 고치는 계산이다. 시뮬레이션의 윤곽과 이미지의 윤곽 사이의 거리를 줄인다 |
| `overhead_camera.py`, `color_segmentation.py`, `arm_silhouette.py`, `cuboid_outline.py` | 그 계산에 쓰는 모듈이다. 카메라, 이미지에서 색이 끝나는 곳, 팔의 윤곽, 상자와 블록의 윤곽을 계산한다 |
| `validate_scene_estimation.py`, `synthetic_images.py` | 정답을 아는 이미지를 시뮬레이션으로 그리고, 같은 방법으로 정답을 찾는지 확인한다 |
| `evaluate_joint_zero_effect.py` | 영점을 알 때와 모를 때, 팔 뻗기 정책이 목표에 얼마나 가까이 도달하는지 비교한다 |
| `draw_arm_overlay.py` | 시뮬레이션의 팔을 실제 이미지의 팔에 겹친 그림을 그린다. 실제 이미지에서는 팔, 블록, 상자의 색만 남긴다 |
| `allex_torque_control.py` | ALLEX 모델의 오른팔을 토크로 움직인다(중력 보상, 임피던스 제어, 힘 제어) |
| `measure_allex_torque_control.py` | 그 팔을 여덟 가지로 평가하고 이론값과 비교한다 |
| `evaluate_reach_policy_with_torque_controller.py` | 학습한 정책과 모터 사이에 토크 제어기를 넣고, 강성과 제어 주기를 바꿔 가며 평가한다 |
| `render_torque_control_videos.py` | 토크 제어를 설명하는 영상 2개를 만든다 |
| `isaaclab_runs.py`, `summarize_isaaclab_trainings.py` | Isaac Lab에서 실행한 학습의 기록을 읽어서 표와 그림으로 정리한다 |
| `locomotion_runs.py`, `summarize_locomotion_trainings.py` | Isaac Lab에서 실행한 보행 학습의 기록을 읽어서 걷는지 판정하고, 표와 그림으로 정리한다 |
| `walking_robots.py` | Isaac Lab에서 보행을 학습한 로봇 세 종류(H1, G1, Go2)의 정보: 관절의 순서, 기본 자세, 모터 설정값, 걸으라고 주는 속도의 범위 |
| `mujoco_walking_simulation.py` | MuJoCo에서 로봇 한 대를 시뮬레이션한다. 정책에 넣을 관측(observation)을 만들고, 정책이 낸 명령(action)을 관절에 보낸다. 미는 속도, 바닥의 마찰, 몸통의 무게, 명령의 지연, 관측의 잡음을 바꿀 수 있다 |
| `evaluate_walking_in_mujoco.py` | 조건마다 에피소드 200번을 실행하고, 넘어진 비율과 명령한 속도와 실제 속도의 차이를 표로 저장한다 |
| `plot_walking_evaluation.py`, `render_sim_to_sim_walking_video.py` | 조건을 하나씩 바꿨을 때 넘어진 비율의 그래프와, 두 시뮬레이터에서 걷는 모습을 나란히 보이는 영상을 만든다 |
| `walking_rewards.py` | Isaac Lab에서 보행을 학습할 때 쓴 보상(reward)을 MuJoCo에서 똑같이 계산한다. 보상 항목과 가중치가 학습할 때의 설정과 같은지는 테스트가 확인한다 |
| `parallel_walking_environment.py` | 같은 로봇 여러 대를 동시에 시뮬레이션하는 환경(environment). 물리 계산은 CPU 스레드들이 나눠서 하고, 명령(action)이 모터에 늦게 도착하는 스텝 수를 에피소드마다 다르게 한다 |
| `convex_hull_meshes.py` | 충돌 계산에 쓰는 메시(mesh)에서 볼록 껍질(convex hull)의 꼭짓점만 남겨 모델의 크기를 줄인다. 몸통의 무게마다 모델을 하나씩 만들기 때문에 필요하다 |
| `walking_actor_critic.py`, `train_walking_with_action_delay.py` | 이미 학습한 액터(actor)와 크리틱(critic)을 불러와 입력을 늘리고, 지연을 무작위로 넣어 PPO로 추가 학습한다. 저장하는 정책 파일에는 학습한 PC의 폴더 이름을 남기지 않는다 |
| `compare_walking_with_action_delay.py`, `render_walking_video_with_action_delay.py` | 학습 방법마다 넘어진 비율을 비교하는 표와 그래프, 추가 학습 전과 후를 나란히 보이는 영상을 만든다 |
| `uneven_terrain.py` | 울퉁불퉁한 바닥을 만든다. 20cm 간격의 점마다 높이를 무작위로 정하고, 로봇을 놓을 높이를 계산한다 |
| `train_walking_on_uneven_terrain.py` | 지연을 넣어 추가 학습한 신경망에서 시작해, 바닥의 높이 차이를 조금씩 올리면서 PPO로 추가 학습한다 |
| `compare_walking_on_uneven_terrain.py`, `render_walking_video_on_uneven_terrain.py` | 바닥의 높이 차이에 따라 넘어진 비율을 비교하는 표와 그래프, 추가 학습 전과 후를 나란히 보이는 영상을 만든다 |
| `motion_capture_file.py`, `fetch_human_motions.sh` | 사람의 모션 캡처 파일(BVH)을 내려받고 읽는다. 프레임마다 몸의 관절들의 위치와 방향을 계산한다 |
| `retarget_motion_to_g1.py`, `g1_retargeting_solver.py`, `footstep_retargeting.py`, `retargeted_motion_quality.py` | 사람의 동작을 G1의 동작으로 바꾼다(모션 리타겟팅). 발을 디딜 위치를 정하고, 관절 각도를 찾고, 결과가 학습에 쓸 만한지 측정한다 |
| `g1_tracking_policy.py`, `extract_tracking_training_log.py` | 학습이 끝난 파일에서 정책만 꺼내고, 학습하면서 화면에 출력한 글에서 숫자를 읽어 표와 그림으로 만든다 |
| `g1_tracking_simulation.py`, `tracking_episodes.py`, `evaluate_tracking_policies.py` | 정책으로 G1이 기준 동작을 따라 하게 한다. 바닥과 몸의 값을 바꾸고 밀면서 에피소드 100개로 평가해서 합격 여부를 판정한다 |
| `evaluate_g1_push_recovery.py` | 학습할 때보다 세게 밀어서, 어느 세기까지 넘어지지 않는지 평가한다 |
| `analyze_motion_friction.py` | 동작을 그대로 따라 하는 데 필요한 바닥의 마찰 계수를 학습하기 전에 계산하고, 실패한 에피소드가 바닥 때문인지 확인한다 |
| `check_recording_frame_rate.py`, `required_friction.py` | 모션 캡처 파일의 재생 속도가 맞는지 확인한다. 그 속도로 움직일 때 사람에게 필요한 마찰을 계산해서 판단한다. 로봇의 동작으로 바꾸기 전에 먼저 한다 |
| `foot_slip.py` | 바닥을 딛고 있는 발이 미끄러진 거리를 측정한다 |
| `render_wrong_speed_video.py` | 2배 빠른 춤을 학습한 로봇이 왜 넘어졌는지, 속도를 바로잡으면 어떻게 달라지는지 보여 주는 영상을 만든다 |
| `render_tracking_video.py` | 사람, 정책이 없는 로봇, 학습한 로봇을 나란히 보여 주는, 설명이 들어간 영상을 만든다 |
| `cube_rotation_environment.py` | 손바닥 위의 정육면체를 돌리는 과제의 시뮬레이션 환경이다. 환경 1,024개를 CPU의 여러 스레드가 나눠서 계산한다. 관측, 보상, 에피소드가 끝나는 조건, 환경마다 바꾸는 값이 들어 있다 |
| `rotation_hand.py`, `leap_hand.py`, `allex_hand.py`, `hand_options.py` | 과제에 쓰는 손이다. 모델, 처음 자세, 모터의 값, 정육면체의 크기, 물리 계산의 시간 간격이 손마다 다르다 |
| `fetch_leap_hand_model.sh` | LEAP 손의 모델을 내려받고, 정해 둔 버전인지 확인한다 |
| `search_cube_holding_pose.py`, `check_hand_simulation.py` | 정육면체를 받쳐 드는 자세를 찾고, 학습하기 전에 시뮬레이션이 믿을 만한지 확인한다 |
| `hand_policy.py`, `train_cube_rotation_with_ppo.py`, `evaluate_cube_rotation_policies.py` | 손의 정책이다. PPO로 학습하고, 에피소드 1,024개로 평가해서 합격 여부를 판정한다 |
| `plot_cube_rotation_learning.py`, `render_cube_rotation_video.py` | 학습하는 과정의 그림과, 무작위로 움직이는 손과 학습한 손을 나란히 보여 주는 영상을 만든다 |
| `measure_finger_joint_speeds.py` | 학습한 손의 손가락 관절이 얼마나 빨리 움직이는지 측정한다 |
| `evaluate_pick_policies_with_finer_physics.py` | 물리 계산의 시간 간격을 줄여도, 학습한 블록 집기 정책이 같은 성공률을 내는지 확인한다 |
| `count_desk_contacts.py` | 평가의 목표마다 팔이 책상에 닿아 있던 스텝의 수를 센다 |
| `sac.py` | SAC 알고리즘이다. 정책과 행동 가치의 신경망, 경험을 저장하는 버퍼(replay buffer), 학습 목표값, 신경망 업데이트(PyTorch) |
| `train_reach_policy_with_sac.py` | 팔 뻗기를 SAC로 학습한다. 정책 파일과 학습 기록(표)을 저장한다 |
| `train_with_multiple_seeds.py` | 같은 학습을 시드만 바꿔서 여러 개 동시에 실행한다 |
| `measure_update_speed.py` | 신경망 계산을 CPU와 GPU에서 1초에 몇 번 할 수 있는지 측정한다 |
| `compare_ppo_and_sac.py` | PPO와 SAC의 결과를 시드마다 비교하는 표와 그래프를 만든다 |
| `compare_same_seed_trainings.py` | 같은 시드로 실행한 두 학습의 기록이 같은지 확인한다 |
| `count_error_excursions.py`, `plot_sac_error_excursions.py` | 오차가 줄어든 뒤에 다시 크게 튄 구간을, 미리 정한 규칙으로 세고 그래프로 그린다 |
| `classify_large_misses.py` | 크게 빗나간 목표 가운데, 팔이 책상에 닿아 있던 목표가 몇 개인지 센다 |
| `estimate_chance_separation.py` | 두 그룹의 차이가 우연히도 나올 수 있는 확률을 계산한다(순열 검정) |
| `command_line_settings.py` | 학습을 실행할 때 주는 `--setting 이름=값`(알고리즘)과 `--task 이름=값`(과제)을 설정에 반영한다 |
| `training_variants.py` | 하나씩 바꿔 볼 설정값의 목록이다(PPO 16가지, SAC 10가지, 과제 14가지) |
| `train_variants.py` | 목록의 설정마다 시드 여러 개로 학습하고 평가한다. 이미 끝난 학습은 건너뛴다 |
| `compare_variants.py` | 설정마다의 결과를 기본값과 비교하는 표와 학습 곡선을 만든다 |
| `analyze_ppo_variant_trainings.py`, `plot_policy_change_and_error.py` | PPO의 학습 기록에서, 신경망을 한 번 업데이트할 때 정책이 바뀐 크기, 클리핑된 비율, 탐색의 표준편차를 읽고 그래프로 그린다 |
| `analyze_sac_variant_trainings.py`, `plot_sac_instability_and_error.py` | SAC의 학습 기록에서 오차가 다시 튄 구간, 예측한 행동 가치의 크기, 엔트로피를 읽고 그래프로 그린다 |
| `measure_target_arrival.py` | 정책마다 목표 300개를 다시 실행해, 목표에 도착했는지와 도착한 뒤에 머물렀는지를 측정한다 |
| `analyze_errors_by_curriculum_order.py` | 평가의 목표를, 학습할 때 커리큘럼에 그 목표가 나오기 시작한 순서로 나눠서 오차를 비교한다 |
| `summarize_four_trainings.py`, `list_large_misses.py` | 여러 학습 그룹의 결과를 시드마다의 값과 중앙값으로 한 표에 정리한다. 두 번째 프로그램은 평가에서 크게 빗나간 목표(오차가 5cm 초과)를 모두 출력한다 |
| `compare_cube_rotation_ablations.py` | 손의 과제에서 하나씩 빼고 학습한 정책들을, 빼지 않고 학습한 정책과 비교하는 표와 그림을 만든다 |
| `demonstration_replay.py`, `estimate_scene_from_joint_records.py`, `compare_demonstration_replay_on_two_scenes.py`, `plot_recovered_table_scene.py` | 실제 팔의 시범을 시뮬레이션의 책상에서 재생한다. 관절의 기록만으로 추정한 책상과 사진에서 측정한 책상을 비교한다 |
| `real_table_environment.py`, `demonstration_selection.py` | 실제 책상에 맞춘 과제 환경(배치, 모터 값, 팔의 시작 자세)과, 그 환경에서 재생이 성공해서 학습에 쓸 수 있는 시범을 고르는 코드 |
| `act_imitation_policy.py`, `action_chunk_queue.py`, `train_act_on_demonstrations.py` | 시범을 모방하도록 학습하는 정책(LeRobot의 ACT). 한 번에 출력한 여러 스텝의 목표(명령 묶음)를 한 스텝씩 꺼내 쓴다 |
| `residual_action.py`, `residual_policy_training.py`, `normalized_policy.py`, `train_residual_policy_with_ppo.py` | 모방 정책의 출력에 더하는 작은 보정(residual)을 PPO로 학습한다. 보상은 블록을 상자에 넣었을 때만 준다 |
| `demonstration_tracking_environment.py`, `train_tracking_policy_with_ppo.py`, `evaluate_demonstration_tracking.py` | 시범과 같이 움직일수록 보상을 많이 주는 환경과 그 학습, 그리고 시범을 얼마나 잘 따라가는지 평가하는 코드 |
| `evaluate_policies_on_real_table.py` | 시범으로 학습한 정책들을 같은 평가 에피소드로 비교한다 |
| `plot_learning_from_demonstrations.py`, `episode_video_panels.py`, `render_demonstration_learning_videos.py` | 결과를 그림 한 장으로 그리고, 두 정책을 나란히 보여 주는 영상을 만든다 |
| `run_agent_reward_experiment.py`, `agent_conversation.py`, `agent_prompts.py`, `reward_experiment_tools.py` | 에이전트가 보상 코드와 환경 설정을 쓰고, 학습을 실행하고, 결과를 읽고 고치는 일을 반복한다. 호출할 수 있는 도구와 그 한도는 정해져 있다 |
| `local_language_model.py`, `check_language_model_tool_calls.py` | 이 PC에서 실행하는 공개 언어 모델에 요청을 보내고 답을 받는다. 모델이 도구를 호출할 수 있는지, 얼마나 빠른지 미리 확인한다 |
| `candidate_reward.py`, `reward_along_demonstrations.py`, `candidate_environment.py`, `train_candidate.py` | 에이전트가 쓴 보상 코드를 검사하고, 시범을 따라가는 동안 보상이 계속 커지는지 확인하고, 학습시키고 평가한다 |
| `run_agent_arm_adaptation.py`, `arm_adaptation_tools.py`, `hidden_motor_arm.py`, `motor_parameter_search.py` | 학습한 정책을 모터 값이 다른 팔에 맞춘다. 그 팔의 모터 값은 에이전트에게 알려 주지 않는다 |
| `human_designed_reward.py`, `compare_agent_and_human_rewards.py` | 사람이 설계한 보상으로 학습한 정책과 같은 평가 에피소드로 비교한다 |
| `plot_agent_experiment.py`, `render_agent_experiment_video.py` | 에이전트가 한 실험의 결과를 그림 한 장과 영상으로 만든다 |
| `three_layer_system.py`, `vision_language_planner.py`, `block_detector.py`, `lower_layers.py` | 말로 지시하면 세 계층이 나눠서 수행한다. 상위 모델(비전 언어 모델)은 이미지를 보고 상자에 넣을 블록을 순서대로 답하고, 검출은 블록의 위치와 방향을 이미지에서 다시 구하고, 정책은 블록 하나를 집어서 상자에 넣는다 |
| `multi_block_table_environment.py`, `pick_instructions.py` | 블록 여러 개가 놓인 책상의 시뮬레이션 환경과, 평가에 쓰는 지시들. 정답은 블록의 배치에서 정한다 |
| `evaluate_planner_perception.py`, `evaluate_localization_error_tolerance.py` | 계층마다 따로 평가한다. 상위 모델이 이미지에서 블록을 얼마나 정확하게 알아보는지, 검출한 위치에 오차가 얼마나 있어도 정책이 블록을 집는지 |
| `evaluate_three_layer_system.py`, `plot_three_layer_results.py`, `render_three_layer_video.py` | 지시 60개로 평가하고, 결과를 그림 한 장과 영상으로 만든다 |

테스트는 `tests/`의 `test_so101_table_scene.py`, `test_so101_table_judgment.py`, `test_so101_table_environment.py`에 있다. MuJoCo나 Gymnasium이 없거나 로봇 모델을 내려받지 않은 PC에서는 건너뛴다.

팔 뻗기와 PPO의 테스트는 `test_so101_reach_environment.py`, `test_ppo.py`, `test_so101_reach_policy.py`에 있다. PyTorch가 없는 PC에서는 뒤의 두 파일을 건너뛴다. SAC의 테스트는 `test_sac.py`, `test_so101_reach_sac.py`에, 여러 시드로 학습하고 비교하는 프로그램의 테스트는 `test_train_with_multiple_seeds.py`, `test_compare_ppo_and_sac.py`, `test_training_analysis.py`에 있다.

설정값을 하나씩 바꿔 학습하는 코드의 테스트는 `test_command_line_settings.py`, `test_training_variants.py`, `test_reach_task_settings.py`, `test_compare_variants.py`에 있다. 그 결과를 분석하는 프로그램의 테스트는 `test_analyze_ppo_variant_trainings.py`, `test_analyze_sac_variant_trainings.py`, `test_measure_target_arrival.py`, `test_analyze_errors_by_curriculum_order.py`, `test_summarize_four_trainings.py`, `test_list_large_misses.py`에 있다.

모터의 값과, 기록에서 그 값을 찾는 코드의 테스트는 `test_so101_motors.py`, `test_identify_so101_motors.py`, `test_policies_on_three_arms.py`에 있다.

모터의 값을 실제 팔에 맞춘 시뮬레이션에서 팔 뻗기를 학습하는 코드의 테스트는 `test_reach_with_real_motors.py`에, ONNX의 테스트는 `test_policies_in_onnx.py`에 있다. ONNX 테스트는 `requirements_of_the_onnx.txt`의 패키지가 없으면 건너뛴다.

안전 장치의 테스트는 `test_arm_guard.py`와 `test_guard_episodes.py`에 있다. 정책으로 팔을 움직이는 코드의 테스트는 `test_run_reach_policy_on_arm.py`에, 이미지로 카메라의 위치와 영점을 추정하는 코드의 테스트는 `test_camera_and_joint_zeros.py`에 있다.

보행 정책을 MuJoCo에서 실행하는 부분의 테스트는 `test_mujoco_walking_simulation.py`에 있다. 로봇 모델을 내려받지 않은 PC에서는 일부 테스트를 건너뛴다.

지연을 넣어 추가 학습하는 부분의 테스트는 `test_walking_with_action_delay.py`에 있다. 보상 항목이 학습할 때의 설정과 같은지, 입력을 늘린 신경망이 추가 학습 전에는 원래 정책과 같은 값을 내는지, 저장한 정책 파일에 PC의 폴더 이름이 남지 않는지를 확인한다.

울퉁불퉁한 바닥에서의 보행 테스트는 `test_walking_on_uneven_terrain.py`에 있다. 바닥의 높이 차이가 설정한 값과 같은지, 로봇마다 정해 준 종류의 바닥에서 걷는지, 학습이 진행되면서 바닥이 조금씩 더 울퉁불퉁해지는지를 확인한다.

사람의 동작을 따라 하는 G1의 테스트는 `test_motion_capture_file.py`, `test_footstep_retargeting.py`, `test_retarget_motion_to_g1.py`, `test_extract_tracking_training_log.py`, `test_g1_tracking_policy.py`, `test_g1_tracking_simulation.py`, `test_analyze_motion_friction.py`, `test_required_friction.py`, `test_check_recording_frame_rate.py`, `test_foot_slip.py`에 있다. G1의 모델이나 `requirements_of_the_tracking.txt`의 패키지가 없는 PC에서는 그것이 필요한 테스트를 건너뛴다.

손으로 정육면체를 돌리는 코드의 테스트는 `test_cube_rotation.py`에 있다. 물리 계산의 시간 간격을 줄여서 블록 집기 정책을 평가하는 코드의 테스트는 `test_evaluate_pick_policies_with_finer_physics.py`에 있다. LEAP 손이나 ALLEX의 모델을 받지 않은 PC에서는 그 모델이 필요한 테스트를 건너뛴다.

손의 과제에서 하나씩 빼고 비교하는 코드의 테스트는 `test_compare_cube_rotation_ablations.py`와 `test_cube_rotation.py`에 있다.

시범에서 시작하는 강화학습의 테스트는 `test_demonstration_replay.py`, `test_real_table_environment.py`, `test_act_imitation_policy.py`, `test_residual_action.py`, `test_demonstration_tracking_environment.py`, `test_render_demonstration_learning_videos.py`에 있다. ACT를 쓰는 테스트는 LeRobot이 설치된 가상 환경에서만 실행된다.

보상을 쓰는 에이전트의 테스트는 `test_agent_reward_experiment.py`에, 학습한 정책을 다른 팔에 맞추는 에이전트의 테스트는 `test_agent_arm_adaptation.py`에 있다. 언어 모델 대신, 미리 정해 둔 답을 돌려주는 가짜 서버로 실행한다. 영상의 마지막 카드는 `test_render_agent_experiment_video.py`에서 확인한다.

세 계층을 연결한 부분의 테스트는 `test_three_layer_system.py`에 있다. 상위 모델의 답을 계획으로 바꾸기, 이미지에서 블록을 검출해서 경계 상자와 짝짓기, 쥐고 있는 블록의 위치 추적, 계획을 순서대로 수행하기, 지시의 정답을 확인한다.

## 실행 방법

저장소의 맨 위 폴더에서, 가상 환경을 켠 뒤 실행한다.

```bash
pip install -e ".[rl,dev]"
bash reinforcement_learning/fetch_so101_model.sh
pytest tests/test_so101_table_scene.py tests/test_so101_table_judgment.py tests/test_so101_table_environment.py
MUJOCO_GL=egl python reinforcement_learning/check_table_scene.py --output-directory outputs/table_scene
python reinforcement_learning/check_table_scene.py --window-duration-s 15 --output-directory outputs/table_scene
MUJOCO_GL=egl python reinforcement_learning/look_at_the_table_environment.py --output-directory outputs/table_environment
pytest tests/test_so101_reach_environment.py tests/test_ppo.py tests/test_so101_reach_policy.py
python reinforcement_learning/train_reach_policy_with_ppo.py --output outputs/reach_ppo --steps 1000000 --seed 1
MUJOCO_GL=egl python reinforcement_learning/evaluate_reach_policy.py --directory outputs/reach_ppo
python reinforcement_learning/inspect_reach_episode.py --directory outputs/reach_ppo --episode 0
python reinforcement_learning/count_desk_contacts.py --directory outputs/reach_ppo
```

- `MUJOCO_GL`은 화면 없이 렌더링하는 방식이다(`egl`, `osmesa`, `glfw`). 데스크톱(WSL2 Ubuntu 24.04)에서는 세 가지가 모두 된다.
- 넷째 줄은 장면의 치수와 상태를 출력하고 이미지 3장과 영상 하나를 `outputs/table_scene`에 저장한다. 영상을 만들려면 `ffmpeg`가 필요하다.
- 다섯째 줄은 MuJoCo의 창을 15초 동안 띄운다.
- 여섯째 줄은 과제 환경을 실행해 판정 결과를 출력하고, 화면 아래에 판정이 나오는 영상 하나와 이미지 3장, 표 하나를 `outputs/table_environment`에 저장한다.
- 일곱째 줄은 팔 뻗기 환경, PPO, 정책의 테스트 43개를 실행한다.
- 여덟째 줄은 팔 뻗기를 PPO로 100만 스텝 학습하고 `outputs/reach_ppo`에 정책 파일(`policy.pt`)과 학습 기록(`training_log.csv`)을 저장한다. CPU 스레드 1개로 데스크톱에서 326초가 걸렸다.
- 아홉째 줄은 그 정책을 목표 300개로 평가하고 그래프 2장, 영상 하나, 평가 표를 같은 폴더에 저장한다.
- 열째 줄은 평가의 에피소드 하나(여기서는 0번)를 다시 실행해 0.5초마다 손끝의 위치, 관절 각도, 접촉한 부분을 출력한다. `--video`로 파일 이름을 주면 영상도 저장한다(그때는 앞에 `MUJOCO_GL=egl`을 붙인다).
- 마지막 줄은 평가의 목표마다 팔이 책상에 닿아 있던 스텝의 수를 센다.

## 모델

- 로봇 모델은 MuJoCo Menagerie의 `robotstudio_so101`이다(Apache-2.0). 받는 커밋과 `so101.xml`의 sha256은 `fetch_so101_model.sh`에 적혀 있다. 고른 이유는 [`docs/decisions/0007-so101-mujoco-model.md`](../docs/decisions/0007-so101-mujoco-model.md)에 있다.
- 내려받은 폴더는 `reinforcement_learning/external/`에 두고 저장소에는 넣지 않는다.

## 장면

- 좌표: 원점은 팔의 밑동이고 x축은 팔의 앞쪽, y축은 팔의 왼쪽, z축은 위쪽이다. 단위는 m, kg이다.
- 블록은 한 변 3cm에 17.5g이고, 상자는 안쪽 12×15×6.5cm에 벽과 바닥의 두께가 5mm다. 실제 과제에 쓴 물건의 치수다.
- 블록을 놓는 위치 5곳은 실제 팔로 시범을 수집할 때의 배치 규칙과 같다(2번이 기준이고, 1번이 상자에 가까운 쪽이다).
- 다음 3가지는 실제 책상에서 측정하기 전에 정한 값이다: 팔의 밑동에서 블록 위치 2번까지의 거리, 밑동에서 상자까지의 거리, 위쪽 카메라의 위치. `so101_table_scene.py`의 상수 `BLOCK_POSITION_TWO`, `CENTER_OF_THE_BOX`, `TOP_CAMERA_POSITION`이다.

![위쪽 카메라에서 본 장면](../results/2026-12-23/scene_top.png)

## 과제 환경

`so101_table_environment.py`의 `So101TableEnvironment`는 Gymnasium 환경이다. 블록을 집어 상자에 넣는 에피소드 하나를 실제 평가와 같은 규칙으로 실행한다. 규칙과 근거는 [`docs/decisions/0008-so101-table-environment.md`](../docs/decisions/0008-so101-table-environment.md)에 있다.

```python
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment

environment = So101TableEnvironment(build_the_model_of_the_environment())
observation, information = environment.reset(seed=0, options={"position_number": 3})
observation, reward, terminated, truncated, information = environment.step(environment.action_space.sample())
```

| 항목 | 내용 |
|---|---|
| 명령(action) | -1에서 1 사이의 값 6개다. 관절마다 움직일 수 있는 범위의 아래 끝이 -1, 위 끝이 1이고, 이 값을 관절의 목표 각도로 바꿔서 모터에 보낸다 |
| 관측(observation) | 값 22개: 관절 각도 6개(rad), 관절 속도 6개(rad/s), 그리퍼의 위치 3개(m), 블록의 위치 3개(m), 블록의 방향 4개(쿼터니언) |
| 보상(reward) | 에피소드가 성공으로 끝나는 스텝에 1, 나머지 스텝에는 0 |
| 에피소드가 끝나는 조건 | 블록이 상자 안에 1초 동안 계속 있으면 성공으로 끝난다(terminated). 40초가 지나면 그 시점의 판정을 남기고 끝난다(truncated) |
| 제어 주기 | 1초에 30번이다. 물리 계산의 시간 간격은 1/300초이고, 명령 하나마다 10스텝을 계산한다 |
| 시작 | 팔은 시작 자세에 있고, 블록은 위치 5곳 가운데 한 곳에 놓인다(`options`로 정하지 않으면 무작위) |

성공의 판정(`so101_table_judgment.py`)에는 조건이 3가지 있다. 3가지가 모두 참이어야 "상자 안"으로 판정한다.

1. 블록의 중심이 상자의 네 벽 사이에 있다.
2. 블록의 중심이 상자의 벽 윗면(7cm)보다 낮다.
3. 팔이 블록에 닿아 있지 않다.

`information`에는 현재의 판정(`is_success`)과 조건 세 가지, 블록 위치의 번호, 에피소드의 시간이 들어 있다.

시작 자세는 실제 팔이 쉬고 있을 때의 관절 각도를 모델에 옮긴 값이다(`START_POSE_OF_THE_ARM_IN_RADIANS`). 실제 팔에서 관절의 방향과 영점을 확인하기 전에 정했다.

![판정의 첫 경우: 상자 위에서 떨어뜨린 블록](../results/2026-12-23/judgment_case_1_dropped_above_the_box.png)

## 팔 뻗기와 PPO

강화학습의 첫 과제다. 손끝(로봇 모델의 `gripperframe`)을 목표 위치로 보내고 그 위치에 머물게 한다. `so101_reach_environment.py`의 `So101ReachEnvironment`가 환경이고, `ppo.py`가 학습 알고리즘이다. 과제의 구성은 Isaac Lab의 reach 과제를, PPO의 하이퍼파라미터는 CleanRL의 `ppo_continuous_action.py`의 기본값을 따랐다. 정한 것과 근거는 [`docs/decisions/0009-so101-reach-task-and-ppo.md`](../docs/decisions/0009-so101-reach-task-and-ppo.md)에 있다.

| 항목 | 내용 |
|---|---|
| 장면 | 책상 장면에서 블록과 상자를 빼고, 목표를 보여 주는 초록 공을 추가했다. 공은 다른 물체와 충돌하지 않는다 |
| 목표 | x 0.15\~0.30m, y -0.15\~0.25m, 높이 0.015\~0.18m 안에서 무작위로 고른다(균등 분포). 4초마다 바뀐다 |
| 에피소드 | 12초(목표 3개, 제어 360스텝). 시간이 다 되면 끝난다(truncated) |
| 명령(action) | -1에서 1 사이의 값 5개다. 관절 5개의 목표 각도를 한 스텝에 얼마나 옮길지를 나타내고, 1이 0.05rad이다. 집게는 시작 자세로 고정한다 |
| 관측(observation) | 값 21개: 관절 각도 5개, 관절 속도 5개, 관절의 목표와 실제 각도의 차이 5개, 목표의 위치 3개, 손끝에서 목표까지의 벡터 3개 |
| 보상(reward) | 네 항의 합: 목표까지의 거리, 목표에 가까울 때 주는 보상, 명령의 크기, 관절 속도 |
| 성공 | 손끝에서 목표까지의 거리가 1.5cm(블록의 한 변의 반) 이하 |
| PPO | 환경 8개에서 256스텝씩 모아 2,048스텝마다 신경망을 업데이트한다. 모두 100만 스텝(업데이트 488번)이고, 은닉층은 64개짜리 2개, CPU 스레드는 1개다 |

2026-12-24에 데스크톱에서 학습하고 평가한 값이다. 합격 기준은 측정하기 전에 정했다: 고정한 목표 300개의 마지막 오차의 평균이 1.5cm 이하.

| 확인한 것 | 결과 |
|---|---|
| 테스트 | 43개 통과(환경 27개, PPO 11개, 정책 5개) |
| 학습 | 999,424스텝에 326.0초(1초에 3,070스텝) |
| 목표 300개의 마지막 오차 | 평균 0.44cm, 중앙값 0.33cm, 95% 지점 0.86cm, 가장 큰 값 18.62cm |
| 판정(평균이 1.5cm 이하인가) | 통과 |
| 4초가 끝났을 때 기준 오차 안 | 299개(99.7%) |
| 마지막 1초 동안 계속 기준 오차 안 | 299개(99.7%) |
| 비교 대상: 시작 자세에서 움직이지 않을 때 | 평균 14.85cm, 기준 오차 안 0개 |

![팔 뻗기의 학습 곡선](../results/2026-12-24/reach_ppo/learning_curve.png)

![목표 300개의 마지막 오차](../results/2026-12-24/reach_ppo/errors_of_the_evaluation.png)

학습한 정책의 영상: [`reach_policy.mp4`](../results/2026-12-24/reach_ppo/reach_policy.mp4)

안 된 것이 두 가지 있다.

1. 목표 300개 가운데 1개(평가의 에피소드 88의 첫 목표, 높이 1.5cm)는 오차가 18.62cm였다. 정책이 손끝을 먼저 책상 높이까지 내렸고, 집게가 책상에 닿은 채 4초 동안 거의 움직이지 못했다. 다시 실행한 기록은 [`episode_88.txt`](../results/2026-12-24/reach_ppo/episode_88.txt), 영상은 [`episode_88.mp4`](../results/2026-12-24/reach_ppo/episode_88.mp4), 목표마다 책상에 닿은 스텝의 수는 [`desk_contacts.txt`](../results/2026-12-24/reach_ppo/desk_contacts.txt)에 있다. 이 보상에는 책상에 닿는 것을 막는 항이 없다.
2. 목표에 도착한 뒤에도 관절이 계속 움직이는 경우가 있다. 마지막 1초 동안 관절 속도가 1rad/s를 넘은 목표가 52개다(모두 기준 오차 안).

두 가지 모두 이 단계에서는 고치지 않았다. 보상과 커리큘럼을 시드 여러 개로 비교할 때 다룬다(아래의 '하나씩 바꾸기').

## PPO와 SAC의 비교

같은 팔 뻗기를 SAC로도 학습하고, PPO와 시드 1\~5로 5번씩 비교했다. `sac.py`의 하이퍼파라미터는 CleanRL의 `sac_continuous_action.py`의 기본값이다. 정한 것과 근거는 [`docs/decisions/0010-sac-and-ppo-with-five-seeds.md`](../docs/decisions/0010-sac-and-ppo-with-five-seeds.md)에 있다. 2026-12-24에 데스크톱에서 학습하고 평가한 값이다. 괄호 안은 시드 5개의 최솟값과 최댓값이다.

| 항목 | PPO | SAC |
|---|---|---|
| 경험을 쓰는 방식 | 방금 모은 2,048스텝으로 10번 반복해서 학습하고 버린다 | 모두 버퍼에 저장하고, 스텝마다 256개를 무작위로 골라 학습한다 |
| 시드마다 학습한 스텝 | 999,424 | 307,200 |
| 학습에 걸린 시간(5개를 동시에) | 7.6분 | 86.1분 |
| 기준(평균 1.5cm 이하)에 처음으로 통과한 스텝 | 184,320(102,400\~204,800) | 225,280(184,320\~245,760) |
| 그 시점까지 걸린 시간 | 101.5초(58.5\~112.3) | 3,826.9초(3,015.0\~4,091.4) |
| 학습을 마친 정책의 평균 오차(목표 300개) | 0.37cm(0.34\~0.44) | 1.19cm(0.66\~7.94) |
| 판정(평균 1.5cm 이하)을 통과한 시드 | 5개 가운데 5개 | 5개 가운데 3개 |
| 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간 | 0개 | 12개 |

![PPO와 SAC의 학습 곡선. 가는 선이 시드 하나, 굵은 선이 중앙값](../results/2026-12-24/reach_ppo_and_sac/ppo_and_sac.png)

- 이 표에서는 오차와 시간 모두 PPO가 더 좋다. 다만 학습한 스텝의 수가 다르다. 스텝의 수를 같게 하면 오차에서는 차이를 확인할 수 없고, 시간과 오차가 다시 튄 구간의 수에서만 차이가 남는다(아래의 '같은 스텝으로 다시 비교하기'). 기준을 처음으로 통과한 스텝은 두 알고리즘의 범위가 겹쳐서, 시드 5개로는 차이가 있다고 말할 수 없다.
- 판정을 통과한 시드의 수(5개와 3개)는, 두 알고리즘이 같더라도 44.4%의 확률로 나오는 차이다. 그래서 근거로 쓰지 않는다.
- 이 크기의 신경망에서는 GPU(RTX 5070 Laptop)보다 CPU 스레드 1개가 빨랐다. SAC의 한 스텝을 CPU에서는 1초에 98번, GPU에서는 61번 계산했다.
- 시간은 Python의 `time.monotonic()`으로 측정했다. 데스크톱(WSL)에서는 이 시계가 bash의 시계보다 2\~8% 빨리 갔다. 그래서 여기 적은 시간은 실제보다 그만큼 길게, 속도는 그만큼 느리게 적혔을 수 있다.

합격한 SAC 정책(시드 1)의 영상: [`reach_policy.mp4`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_1/reach_policy.mp4)

SAC의 시드 3과 4는 기준에 못 미쳤다(평균 오차 4.99cm, 7.94cm).

1. 학습이 끝나기 몇천 스텝 전까지 오차가 1cm쯤이었는데 다시 커졌고, 그 시점의 정책이 저장됐다. 아래 그래프에서 색을 칠한 곳이 오차가 다시 튄 구간이다. 그 구간에서는 받은 보상(초록)이 먼저 줄고, 예측한 행동 가치(보라)는 그 뒤에 커진다.
2. 크게 빗나간 목표(5cm 넘음)는 시드 3에서 63개 모두, 시드 4에서 94개 가운데 93개에서 팔이 책상에 1초 넘게 닿아 있었다. 시드 4에서 팔이 책상에 걸린 첫 에피소드를 다시 실행해 보면, 손끝이 1초 만에 목표에서 1.12cm 떨어진 곳까지 갔다가 머물지 않고 손목을 돌리며 내려가 책상을 누른다. 기록은 [`episode_2.txt`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.txt), 영상은 [`episode_2.mp4`](../results/2026-12-24/reach_ppo_and_sac/sac/seed_4/episode_2.mp4)에 있다.

오차가 왜 다시 튀는지는 이 비교에서 찾지 못했다. 하이퍼파라미터를 하나씩 바꾸면서 튄 구간의 수를 센 결과가 아래의 '하나씩 바꾸기'에 있다. 팔이 책상에 걸리는 문제는 보상에 벌점을 넣어 봤지만 없애지 못했다(같은 절).

![SAC의 시드마다 오차와 행동 가치](../results/2026-12-24/reach_ppo_and_sac/excursions_of_sac.png)

학습부터 다시 실행하는 명령이다. 앞의 두 줄이 학습이고, 데스크톱에서 두 시간 가까이 걸린다.

```bash
python reinforcement_learning/train_with_multiple_seeds.py --script reinforcement_learning/train_reach_policy_with_ppo.py --output outputs/ppo --steps 1000000 --seeds 1 2 3 4 5
python reinforcement_learning/train_with_multiple_seeds.py --script reinforcement_learning/train_reach_policy_with_sac.py --output outputs/sac --steps 307200 --seeds 1 2 3 4 5
for folder in outputs/ppo/seed_* outputs/sac/seed_*; do
  MUJOCO_GL=egl python reinforcement_learning/evaluate_reach_policy.py --directory "$folder" --video-episodes 0
  python reinforcement_learning/count_desk_contacts.py --directory "$folder" > "$folder/desk_contacts.txt"
done
python reinforcement_learning/compare_ppo_and_sac.py --ppo outputs/ppo --sac outputs/sac --image outputs/ppo_and_sac.png
python reinforcement_learning/count_error_excursions.py outputs/ppo outputs/sac
python reinforcement_learning/classify_large_misses.py outputs/ppo outputs/sac
```

뒤의 세 줄은 학습 없이도 저장소의 결과로 실행할 수 있다. `outputs/ppo`와 `outputs/sac` 대신 `results/2026-12-24/reach_ppo_and_sac/ppo`와 `results/2026-12-24/reach_ppo_and_sac/sac`을 준다.

### 같은 스텝으로 다시 비교하기

위의 표에서는 학습한 스텝의 수가 다르다(PPO 999,424, SAC 307,200). 그래서 SAC의 시드 3과 4가 기준에 못 미친 원인이 SAC 자체인지, 학습이 부족한 것인지 위의 결과로는 알 수 없다. SAC를 같은 999,424스텝까지 학습해서 다시 비교했다. 2026-12-24 22:57부터 데스크톱에서 3시간 54분이 걸렸다. PPO는 위의 결과를 그대로 썼다. 괄호 안은 시드 5개의 최솟값과 최댓값이다.

| 비교한 것 | PPO | SAC | 두 알고리즘이 같아도 이만큼 차이가 날 확률 | 해석 |
|---|---|---|---|---|
| 판정(평균 1.5cm 이하)을 통과한 시드 | 5개 가운데 5개 | 5개 가운데 5개 | - | 같다 |
| 학습을 마친 정책의 평균 오차(목표 300개) | 0.37cm(0.34\~0.44) | 0.40cm(0.32\~0.88) | 84.1% | 차이를 확인하지 못했다 |
| 기준에 처음으로 통과한 스텝 | 184,320(102,400\~204,800) | 225,280(184,320\~245,760) | 11.9% | 차이를 확인하지 못했다 |
| 그 시점까지 걸린 시간 | 101.5초(58.5\~112.3) | 3,070.3초(2,422.7\~3,320.6) | 0.8% | PPO가 더 빨리 학습한다 |
| 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간 | 0개 | 20개(시드마다 2\~6개) | 0.8% | SAC에서 오차가 더 자주 튄다 |
| 마지막 1초에도 팔이 움직이던 목표(300개 가운데) | 시드마다 4\~52개 | 시드마다 0\~1개 | 0.8% | SAC가 목표 앞에서 더 잘 멈춘다. 실행하기 전에 정한 비교가 아니므로 결론으로 쓰지 않는다 |

![같은 스텝까지 학습한 PPO와 SAC의 학습 곡선. 가는 선이 시드 하나, 굵은 선이 중앙값](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/ppo_and_sac.png)

- SAC의 시드 5개가 모두 통과했다(0.32, 0.88, 0.40, 0.45, 0.32cm). 처음 307,200스텝의 학습 기록(150줄)은 시드 5개 모두 위의 학습과 같다([`sac_and_the_shorter_trainings.txt`](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac_and_the_shorter_trainings.txt)). 달라진 것은 스텝의 수뿐이다. 그러므로 시드 3과 4가 기준에 못 미친 원인은 학습이 부족한 것이었다.
- 위의 표에서 PPO의 오차가 더 작았던 것은, 학습이 부족한 SAC와 비교했기 때문이다. 스텝의 수를 같게 하면 오차에서는 둘의 차이를 확인할 수 없다.
- 남는 차이는 시간과, 오차가 다시 튄 구간의 수다. SAC는 학습 하나에 13,675초가 걸렸다. PPO는 12월 24일 저녁에 451초가 걸렸고, 12월 25일 아침에 같은 계산을 다시 했을 때는 353초가 걸렸다. 어느 값으로 계산해도 SAC가 30배 넘게 오래 걸린다.
- 튄 구간 20개 가운데 12개는 307,200스텝 전에, 8개는 그 뒤에 나왔다. 가장 늦은 구간은 776,192스텝에서 끝났다. 기준을 처음으로 통과한 뒤의 평가에서 다시 기준을 넘은 횟수는 PPO가 205번 가운데 3번, SAC가 192번 가운데 17번이다(`ppo_and_sac.txt`의 '그 뒤에 기준을 넘은 평가'). 그래서 SAC는 학습을 언제 멈추는지에 따라 저장되는 정책의 성능이 달라진다.
- 시드 2에서는 목표 7개의 오차가 5cm를 넘었고, 7개 모두 팔이 책상에 닿아 있었다(`misses_and_the_desk.txt`).
- 할인율을 0.9로 낮추면 튄 구간이 없어진다. 같은 999,424스텝까지 학습해도 그랬다(튄 구간 0개, 평균 오차 0.27\~0.60cm). 아래의 '할인율 0.9의 SAC를 같은 스텝까지 학습하기'에 있다.

위에서 팔이 책상에 걸렸던 에피소드(시드 4의 에피소드 2)를 999,424스텝의 정책으로 다시 실행했다. 목표는 같다. 목표 3개까지의 마지막 거리가 15.07, 27.30, 22.73cm에서 0.52, 0.26, 0.42cm로 줄었다. 기록은 [`episode_2.txt`](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac/seed_4/episode_2.txt), 두 정책을 나란히 보여 주는 영상은 [`episode_2_of_seed_4_before_and_after.mp4`](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after.mp4)에 있다.

![시드 4의 에피소드 2의 1초, 4초, 8초, 12초. 두 줄이 한 쌍이고, 위가 307,200스텝까지 학습한 정책, 아래가 999,424스텝까지 학습한 정책](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/episode_2_of_seed_4_before_and_after_moments.png)

999,424스텝까지 학습한 SAC의 시드 1의 영상: [`reach_policy.mp4`](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac/seed_1/reach_policy.mp4)

![999,424스텝까지 학습한 SAC의 시드마다 오차와 행동 가치](../results/2026-12-24/reach_ppo_and_sac_at_equal_steps/excursions_of_sac.png)

학습부터 다시 실행하는 명령이다. 첫 줄이 학습이고, 데스크톱에서 네 시간 가까이 걸린다.

```bash
python reinforcement_learning/train_with_multiple_seeds.py --script reinforcement_learning/train_reach_policy_with_sac.py --output outputs/sac_longer --steps 1000000 --seeds 1 2 3 4 5
for folder in outputs/sac_longer/seed_*; do
  MUJOCO_GL=egl python reinforcement_learning/evaluate_reach_policy.py --directory "$folder" --video-episodes 0
  python reinforcement_learning/count_desk_contacts.py --directory "$folder" > "$folder/desk_contacts.txt"
done
python reinforcement_learning/compare_ppo_and_sac.py --ppo results/2026-12-24/reach_ppo_and_sac/ppo --sac outputs/sac_longer --image outputs/ppo_and_sac.png
python reinforcement_learning/count_error_excursions.py outputs/sac_longer
python reinforcement_learning/classify_large_misses.py outputs/sac_longer
python reinforcement_learning/compare_same_seed_trainings.py --first outputs/sac_longer/seed_1 --second results/2026-12-24/reach_ppo_and_sac/sac/seed_1
```

뒤의 네 줄은 학습 없이도 저장소의 결과로 실행할 수 있다. `outputs/sac_longer` 대신 `results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac`을 준다.

## 하이퍼파라미터와 과제 설정을 하나씩 바꿔 비교하기

설정값을 한 번에 하나씩만 바꿔서 시드 1\~5로 학습하고, 기본값(위의 비교에서 쓴 PPO와 SAC의 결과)과 비교했다. PPO는 설정값 8가지에서 16개, SAC는 6가지에서 10개, 과제는 보상·커리큘럼·명령·관측에서 14개를 바꿨다. 학습은 모두 200번이다(PPO와 과제는 999,424스텝, SAC는 307,200스텝). 정한 것과 근거는 [`docs/decisions/0011-settings-changed-one-at-a-time.md`](../docs/decisions/0011-settings-changed-one-at-a-time.md)에 있다. 2026-12-25\~26에 데스크톱에서 실행한 결과는 `results/2026-12-25/reach_variants/`에 있다.

- 합격 기준은 위와 같다(고정한 목표 300개의 평균 오차가 1.5cm 이하).
- 시드 5개의 범위가 기본값의 범위와 겹치지 않을 때만 차이가 있다고 판단한다. 이 경우를 표에 '모두 큼'이나 '모두 작음'으로 적었고, 나머지는 '겹침'으로 적었다.
- 표의 숫자는 시드 5개의 중앙값이고, 괄호 안은 최솟값과 최댓값이다. 튄 구간은 오차가 5cm 이하로 내려온 뒤에 다시 10cm를 넘은 구간이고, 시드 5개의 합이다.
- 합격 기준과 위의 규칙, 그리고 40가지의 결과 예상을 학습하기 전에 적었다. 예상은 14개가 맞았고, 13개는 일부만 맞았고, 13개는 틀렸다.
- 기본값을 그대로 두고 다시 학습하면 저장소의 결과와 같다. PPO의 시드 1은 학습 기록 488줄이, SAC의 시드 1은 처음 10줄이 모두 같다(시간을 적은 열 2개는 제외했다).

### PPO의 설정 16가지

| 바꾼 값 | 통과 | 평균 오차(cm) | 기준을 처음 통과한 스텝 | 튄 구간 | 오차를 기본값과 비교 |
| --- | --- | --- | --- | --- | --- |
| 기본값 | 5/5 | 0.37(0.34\~0.44) | 184,320(102,400\~204,800) | 0개 | - |
| 학습률 1e-4 | 5/5 | 0.38(0.35\~0.43) | 163,840(143,360\~348,160) | 0개 | 겹침 |
| 학습률 1e-3 | 2/5 | 1.84(1.02\~2.97) | 163,840(163,840\~184,320), 3개만 통과 | 1개 | 모두 큼 |
| 학습률 3e-3 | 0/5 | 4.31(2.43\~5.45) | 모두 통과하지 못함 | 10개 | 모두 큼 |
| 학습률을 줄이지 않고 고정 | 4/5 | 0.66(0.54\~1.91) | 122,880(122,880\~348,160), 4개만 통과 | 0개 | 모두 큼 |
| 미니배치 8개 | 5/5 | 0.35(0.30\~0.41) | 225,280(143,360\~307,200) | 0개 | 겹침 |
| 미니배치 128개 | 4/5 | 0.89(0.49\~3.15) | 194,560(163,840\~348,160), 4개만 통과 | 0개 | 모두 큼 |
| 반복(epoch) 3번 | 5/5 | 0.39(0.36\~0.50) | 204,800(163,840\~245,760) | 0개 | 겹침 |
| 반복(epoch) 30번 | 0/5 | 5.40(2.20\~6.39) | 225,280, 1개만 통과 | 3개 | 모두 큼 |
| 할인율 0.9 | 5/5 | 0.18(0.12\~0.20) | 102,400(81,920\~102,400) | 0개 | 모두 작음 |
| 할인율 0.999 | 3/5 | 0.55(0.42\~2.81) | 368,640(307,200\~532,480), 3개만 통과 | 1개 | 겹침 |
| 클리핑 0.1 | 5/5 | 0.30(0.25\~0.43) | 204,800(163,840\~512,000) | 0개 | 겹침 |
| 클리핑 0.4 | 4/5 | 0.49(0.46\~2.13) | 122,880(61,440\~163,840), 4개만 통과 | 0개 | 모두 큼 |
| 클리핑 100 | 0/5 | 5.50(4.26\~9.09) | 모두 통과하지 못함 | 13개 | 모두 큼 |
| GAE 람다 0 | 0/5 | 6.66(3.64\~7.05) | 모두 통과하지 못함 | 0개 | 모두 큼 |
| GAE 람다 1 | 4/5 | 0.69(0.60\~2.56) | 286,720(184,320\~532,480), 4개만 통과 | 1개 | 모두 큼 |
| 엔트로피 보너스의 가중치 0.01 | 5/5 | 0.41(0.34\~0.50) | 184,320(102,400\~471,040) | 0개 | 겹침 |

![PPO의 설정값을 하나씩 바꾼 학습 곡선. 검은색이 기본값이고, 선은 시드 5개의 중앙값, 색칠한 띠는 최솟값에서 최댓값까지다](../results/2026-12-25/reach_variants/variants_of_ppo.png)

- 학습률, 반복(epoch) 횟수, 미니배치의 수, 클리핑 범위는 모두 신경망을 한 번 업데이트할 때 정책이 얼마나 바뀌는지를 정한다. 학습 기록의 `approximate_kl_divergence`가 그 크기다. 이 값이 0.016 이하인 설정 5가지에서는 학습 25번이 모두 기준을 통과했고, 0.19 이상인 설정 4가지에서는 20번 가운데 2번만 통과했다.
- 정책이 적게 바뀌게 하는 설정(학습률 1e-4, 미니배치 8개, 반복 3번, 클리핑 0.1)에서는 학습이 느려질 것으로 예상했는데, 4가지 모두 예상이 틀렸다. 오차와 통과한 스텝 모두 기본값과 차이를 확인하지 못했다. 학습 시간은 반복 3번이 기본값의 0.59배, 미니배치 8개가 0.60배다.
- 학습 시간은 같은 날 아침에 실행한 것끼리만 비교한다. 표 파일(`variants_of_ppo.txt`)에서 기본값의 학습 시간 451초는 12월 24일 저녁에 측정했다. 그날 저녁에는 같은 계산의 시간이 더 길게 측정됐다([`0010`](../docs/decisions/0010-sac-and-ppo-with-five-seeds.md)의 조건). 그대로 비교하면 설정을 바꿔서 빨라진 것으로 잘못 읽게 된다. 계산량이 기본값과 같은 설정 12가지(학습률, 할인율, 클리핑, 람다, 엔트로피를 바꾼 것)의 학습 시간은 12월 25일 아침에 334\~384초였고, 중앙값은 353초다. 위의 0.59배와 0.60배는 이 353초와 비교한 값이다.
- 학습률을 0까지 줄이지 않고 고정해도 오차가 튄 구간은 0개였다. 다만 마지막 오차가 0.37cm에서 0.66cm로 커졌다. 학습률을 줄이는 것은 오차가 튀는 것을 막는 데가 아니라, 학습의 마지막에 오차를 더 줄이는 데 도움이 된다.
- 할인율을 0.9로 낮추면 오차가 0.18cm로 줄었다. 이 과제에서는 스텝마다 목표까지의 거리로 보상을 주고, 목표가 4초(120스텝)마다 바뀐다. 할인율이 0.99이면 120스텝 뒤의 보상도 30%만큼 반영되므로, 다음 목표에서 받을 보상까지 계산에 들어간다(추정이고, 직접 측정하지는 않았다).
- 람다가 0이면 시드 5개가 모두 목표에서 5cm쯤 떨어진 곳에 멈췄다. 클리핑 범위를 100으로 해서 사실상 없애면, 업데이트 한 번에 정책이 5.2만큼 바뀌어서 시드 5개가 모두 기준에 못 미쳤다.

![신경망을 한 번 업데이트할 때 정책이 바뀐 크기와 마지막 오차. 점 하나가 학습 하나다](../results/2026-12-25/reach_variants/change_of_the_policy_and_the_error.png)

### SAC의 설정 10가지

| 바꾼 값 | 통과 | 평균 오차(cm) | 기준을 처음 통과한 스텝 | 튄 구간 | 오차를 기본값과 비교 | 스텝을 기본값과 비교 |
| --- | --- | --- | --- | --- | --- | --- |
| 기본값 | 3/5 | 1.19(0.66\~7.94) | 225,280(184,320\~245,760) | 12개 | - | - |
| 행동 가치 신경망의 학습률 3e-4 | 5/5 | 1.10(0.71\~1.44) | 225,280(184,320\~266,240), 4개만 통과 | 1개 | 겹침 | 겹침 |
| 학습률을 0까지 줄임 | 2/5 | 1.61(1.13\~3.20) | 266,240, 2개만 통과 | 18개 | 겹침 | 모두 큼 |
| 타깃 신경망의 업데이트 비율 0.001 | 2/5 | 2.06(0.81\~22.81) | 163,840(143,360\~184,320), 3개만 통과 | 8개 | 겹침 | 겹침 |
| 타깃 신경망의 업데이트 비율 0.025 | 5/5 | 0.78(0.54\~1.07) | 143,360(102,400\~245,760) | 14개 | 겹침 | 겹침 |
| 할인율 0.9 | 5/5 | 0.69(0.46\~0.93) | 81,920(81,920\~102,400) | 0개 | 겹침 | 모두 작음 |
| 할인율 0.999 | 0/5 | 14.00(8.27\~25.69) | 모두 통과하지 못함 | 4개 | 모두 큼 | 모두 큼 |
| 엔트로피 계수 0.001 | 4/5 | 1.40(0.85\~2.10) | 225,280(225,280\~307,200), 3개만 통과 | 9개 | 겹침 | 겹침 |
| 엔트로피 계수 0.2 | 0/5 | 4.01(3.90\~4.70) | 모두 통과하지 못함 | 4개 | 겹침 | 모두 큼 |
| 배치 크기 64 | 4/5 | 1.06(1.00\~1.61) | 225,280(204,800\~286,720) | 10개 | 겹침 | 겹침 |
| 배치 크기 1,024 | 2/5 | 3.95(0.75\~17.57) | 215,040(184,320\~245,760), 2개만 통과 | 26개 | 겹침 | 겹침 |

![SAC의 설정값을 하나씩 바꾼 학습 곡선](../results/2026-12-25/reach_variants/variants_of_sac.png)

- 앞의 비교에서 남은 질문은 SAC의 오차가 왜 다시 튀는가였다. 학습률을 0까지 줄이면 튄 구간이 18개로 늘었고, 엔트로피 계수를 0.001로 고정하면 9개, 배치 크기를 4배로 키우면 26개였다. 튄 구간이 거의 없어진 설정은 할인율 0.9(0개)와 행동 가치 신경망의 학습률 3e-4(1개)다. 둘 다 행동 가치를 학습하는 데 쓰는 설정이다.
- 원인은 직접 측정하지 못했다. SAC는 다음 스텝의 예측 가치를 써서 현재의 학습 목표값을 만든다. 그래서 한 상태에서 예측이 틀리면 그 오차가 다른 상태로 퍼진다고 본다(추정). 학습 기록에는 배치의 평균만 있어서, 어느 상태에서 예측이 틀렸는지는 알 수 없다.
- 오차가 튄 구간이 길었던 학습은 마지막 결과도 나빴다. 튄 구간이 학습의 30% 이상인 13번 가운데 2번만 통과했고, 10% 미만인 29번 가운데 23번이 통과했다(아래 그래프).
- 타깃 신경망의 업데이트 비율은 튄 구간의 수보다, 튄 오차가 다시 줄어드는 데 걸리는 시간을 바꿨다. 0.001이면 한 번 튄 오차가 253,952스텝 뒤에야 다시 줄었고, 0.025이면 가장 긴 구간이 18,432스텝이었다.
- 엔트로피 계수를 0.2로 고정하면, 학습이 끝난 뒤에도 명령의 무작위성이 크게 남아(정책의 엔트로피 +2.98) 목표에서 3cm쯤 떨어진 곳에 멈춘다. 엔트로피 보너스(스텝마다 0.60)가 보상의 최댓값(0.5)보다 크기 때문이다.
- 학습률을 0까지 줄이는 것은 PPO에서와 반대의 결과를 냈다(통과한 시드가 3개에서 2개로 줄었다). 307,200스텝은 SAC가 아직 학습하는 중인 시점이다. 999,424스텝까지 학습하면 기본값의 시드 5개가 모두 통과한다(위의 '같은 스텝으로 다시 비교하기').
- 범위가 겹치는지로 판단하는 규칙으로는, SAC에서 거의 아무 차이도 확인하지 못했다. 기본값의 시드 5개가 0.66\~7.94cm로 넓게 퍼져 있기 때문이다.

![SAC의 학습마다 튄 구간의 비율(왼쪽)과 학습을 마친 정책의 오차(오른쪽). 속이 찬 점이 기준을 통과한 학습이다](../results/2026-12-25/reach_variants/excursions_and_the_error_of_sac.png)

### 할인율 0.9의 SAC를 같은 스텝까지 학습하기

위의 SAC 표는 307,200스텝까지 학습한 결과다. 할인율 0.9에서 튄 구간이 없었던 것이, 학습이 짧아서 아직 튀지 않은 것인지는 그 결과로 알 수 없다. 그래서 할인율만 0.9로 바꾼 SAC를 PPO와 같은 999,424스텝까지 학습했다(`--setting discount=0.9`, 시드 1\~5). 2026-12-26 19:31부터 데스크톱에서 4시간 2분이 걸렸다. 학습하기 전에 정한 질문은 '끝까지 학습해도 오차가 튀지 않는가'이고, PPO(할인율 0.99)와 비교하기로 정했다.

결과: 오차가 튀지 않았다. 튄 구간이 시드 5개 모두 0개다(기본값의 SAC는 같은 스텝에서 20개이고, 우연히 이만큼 차이가 날 확률은 0.8%다). 시드 5개가 모두 기준을 통과했다(0.27, 0.32, 0.60, 0.38, 0.28cm). 처음 307,200스텝의 학습 기록(150줄)은 시드 5개 모두 12월 25일의 학습과 같다([`screen.txt`](../results/2026-12-26/reach_variants_at_equal_steps/screen.txt)의 6단계). 그러므로 달라진 것은 스텝의 수뿐이다.

999,424스텝까지 학습한 네 그룹을 비교했다([`four_trainings.txt`](../results/2026-12-26/reach_variants_at_equal_steps/four_trainings.txt)). 괄호 안은 시드 5개의 최솟값과 최댓값이다.

| 비교한 것 | PPO 0.99(기본값) | PPO 0.9 | SAC 0.99(기본값) | SAC 0.9 |
|---|---|---|---|---|
| 판정(평균 1.5cm 이하)을 통과한 시드 | 5개 | 5개 | 5개 | 5개 |
| 평균 오차의 중앙값(목표 300개) | 0.37cm(0.34\~0.44) | 0.18cm(0.12\~0.20) | 0.40cm(0.32\~0.88) | 0.32cm(0.27\~0.60) |
| 기준을 처음 통과한 스텝의 중앙값 | 184,320 | 102,400 | 225,280 | 81,920 |
| 기준을 통과한 뒤의 평가 가운데 기준을 다시 넘은 횟수 | 205번 가운데 3번 | 221번 가운데 0번 | 192번 가운데 17번 | 223번 가운데 6번 |
| 오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간 | 0개 | 0개 | 20개 | 0개 |
| 오차가 5cm를 넘은 목표(1,500개 가운데) | 2개 | 0개 | 7개 | 12개 |
| 마지막 1초에도 팔이 움직이던 목표(시드마다) | 4\~52개 | 0\~2개 | 0\~1개 | 6\~18개 |

![PPO(할인율 0.99)와 할인율 0.9의 SAC의 학습 곡선. 가는 선이 시드 하나, 굵은 선이 중앙값](../results/2026-12-26/reach_variants_at_equal_steps/ppo_and_sac.png)

- 학습하기 전에 정한 비교(PPO 0.99와 SAC 0.9): 오차에서는 차이를 확인하지 못했다(0.37cm와 0.32cm, 우연히 이만큼 차이가 날 확률 42.1%). 기준은 SAC 0.9가 더 적은 스텝에 통과했다(184,320과 81,920, 2.4%). 튄 구간은 둘 다 0개다.
- 학습한 뒤에 추가한 비교 7가지는 결론으로 쓰지 않는다([`chance.txt`](../results/2026-12-26/reach_variants_at_equal_steps/chance.txt)에 나눠 적었다). 할인율이 둘 다 0.9이면 PPO가 더 정확했다(0.18cm와 0.32cm, 0.8%). SAC 0.9는 기본값의 SAC보다 마지막 1초에도 팔이 움직이던 목표가 많았다(0\~1개와 6\~18개, 0.8%). 앞의 비교에서 다시 확인하기로 한 'SAC가 목표 앞에서 더 잘 멈춘다'는 결과는 할인율 0.9에서는 나오지 않았다.
- 크게 빗나간 목표(4초가 끝났을 때 오차가 5cm 초과)는 네 그룹 가운데 SAC 0.9가 가장 많다. 모두 12개이고, 시드 2가 1개, 시드 3이 8개, 시드 4가 3개다. 307,200스텝까지 학습한 정책(23개)보다는 줄었다.
- 그 12개를 하나씩 다시 실행했다([`large_misses.txt`](../results/2026-12-26/reach_variants_at_equal_steps/large_misses.txt)). 10개에서는 팔이 접혀서 아래팔이 자기 어깨에 닿아 있었다(`lower_arm - shoulder`). 1개에서는 아무것에도 닿지 않았지만 어깨 관절(shoulder\_lift)이 움직일 수 있는 범위의 끝에서 멈췄고, 1개에서는 손목 카메라의 받침대가 책상에 닿아 있었다. 목표의 위치는 팔의 밑동에 가까운 곳이 8개, 옆으로 멀고 낮은 곳이 4개다.
- 이 문제는 고치지 않았다. 이 과제의 관측에는 팔이 자기 몸에 닿았는지가 없고, 보상에도 그것을 막는 항이 없다(책상에 닿으면 벌점을 주는 항은 있지만 기본 가중치가 0이다). 할인율이 아니라 과제의 관측과 보상을 바꿔야 하는 문제로 남긴다. `misses_and_the_desk.txt`는 책상에 닿은 경우만 세므로, 이 12개 가운데 1개만 찾아낸다.
- 학습 시간은 비교하지 않는다. 이 실행에서는 학습 프로그램이 쓰는 시계(`time.monotonic()`)가 보정하지 않은 시계보다 4.14% 빨리 갔고(`screen.txt`의 3단계), 학습하는 동안 같은 데스크톱에서 다른 프로그램도 실행되고 있었다.

크게 빗나간 경우 두 가지를 에피소드 하나씩 다시 실행했다. 팔이 아무것에도 닿지 않은 채 멈춘 경우는 시드 3의 에피소드 20의 첫 번째 목표다(기록 [`episode_20.txt`](../results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_3/episode_20.txt), 영상 [`episode_20.mp4`](../results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_3/episode_20.mp4)). 아래팔이 어깨에 닿은 채 목표에서 9.6cm 떨어져 멈춘 경우는 시드 4의 에피소드 0의 세 번째 목표다(기록 [`episode_0.txt`](../results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_4/episode_0.txt), 영상 [`episode_0.mp4`](../results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_4/episode_0.mp4)).

![위는 시드 3의 에피소드 20의 1초와 3.5초, 아래는 시드 4의 에피소드 0의 9초와 12초. 초록 공이 목표다](../results/2026-12-26/reach_variants_at_equal_steps/two_kinds_of_large_misses.png)

999,424스텝까지 학습한 할인율 0.9의 SAC의 시드 1의 영상: [`reach_policy.mp4`](../results/2026-12-26/reach_variants_at_equal_steps/sac/discount_0.9/seed_1/reach_policy.mp4)

![시드 1의 첫 에피소드의 0.03초, 0.7초, 4초, 4.53초, 8초, 12초. 8초의 장면에는 다음 목표의 공이 이미 그려져 있다](../results/2026-12-26/reach_variants_at_equal_steps/reach_policy_of_seed_1_moments.png)

![999,424스텝까지 학습한 SAC 둘(위가 할인율 0.9, 아래가 기본값)에서 튄 구간의 비율과 평균 오차. 점 하나가 시드 하나다](../results/2026-12-26/reach_variants_at_equal_steps/excursions_and_the_error_of_sac.png)

학습부터 다시 실행하는 명령이다. 첫 줄이 학습이고, 데스크톱에서 네 시간쯤 걸린다.

```bash
python reinforcement_learning/train_with_multiple_seeds.py --script reinforcement_learning/train_reach_policy_with_sac.py --output outputs/sac_at_equal_steps/discount_0.9 --steps 1000000 --seeds 1 2 3 4 5 --setting discount=0.9
for folder in outputs/sac_at_equal_steps/discount_0.9/seed_*; do
  MUJOCO_GL=egl python reinforcement_learning/evaluate_reach_policy.py --directory "$folder" --video-episodes 0
  python reinforcement_learning/count_desk_contacts.py --directory "$folder" > "$folder/desk_contacts.txt"
done
python reinforcement_learning/summarize_four_trainings.py --group 'PPO 할인율 0.99(기본값)=results/2026-12-24/reach_ppo_and_sac/ppo' --group 'PPO 할인율 0.9=results/2026-12-25/reach_variants/ppo/discount_0.9' --group 'SAC 할인율 0.99(기본값)=results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac' --group 'SAC 할인율 0.9=outputs/sac_at_equal_steps/discount_0.9'
python reinforcement_learning/count_error_excursions.py outputs/sac_at_equal_steps/discount_0.9
python reinforcement_learning/list_large_misses.py --directory outputs/sac_at_equal_steps/discount_0.9
python reinforcement_learning/analyze_sac_variant_trainings.py --default results/2026-12-24/reach_ppo_and_sac_at_equal_steps/sac --variants outputs/sac_at_equal_steps
MUJOCO_GL=egl python reinforcement_learning/inspect_reach_episode.py --directory outputs/sac_at_equal_steps/discount_0.9/seed_4 --episode 0 --video outputs/episode_0_of_seed_4.mp4
```

뒤의 다섯 줄은 학습 없이도 저장소의 결과로 실행할 수 있다. `outputs/sac_at_equal_steps` 대신 `results/2026-12-26/reach_variants_at_equal_steps/sac`을 준다.

### 과제 설정 14가지

알고리즘은 기본값의 PPO다.

| 분류 | 바꾼 것 | 통과 | 평균 오차(cm) | 기준을 처음 통과한 스텝 | 오차를 기본 과제와 비교 |
| --- | --- | --- | --- | --- | --- |
| - | 기본 과제 | 5/5 | 0.37(0.34\~0.44) | 184,320(102,400\~204,800) | - |
| 보상 항을 뺌 | 목표까지의 거리 | 5/5 | 0.34(0.29\~0.47) | 348,160(122,880\~614,400) | 겹침 |
| 보상 항을 뺌 | 목표에 가까울 때 주는 보상 | 5/5 | 1.15(0.74\~1.28) | 471,040(409,600\~778,240) | 모두 큼 |
| 보상 항을 뺌 | 큰 명령에 주는 벌점 | 5/5 | 0.68(0.62\~0.77) | 122,880(61,440\~614,400) | 모두 큼 |
| 보상 항을 뺌 | 관절 속도에 주는 벌점 | 5/5 | 0.41(0.40\~0.44) | 266,240(102,400\~512,000) | 겹침 |
| 다른 보상 | 책상에 닿으면 벌점 0.5 | 5/5 | 0.47(0.32\~0.70) | 245,760(102,400\~614,400) | 겹침 |
| 다른 보상 | 성공했을 때만 1 | 0/5 | 14.74(10.31\~16.90) | 모두 통과하지 못함 | 모두 큼 |
| 커리큘럼 | 목표의 범위를 학습의 30% 시점까지 넓힘 | 4/5 | 0.91(0.49\~1.60) | 593,920(532,480\~921,600), 4개만 통과 | 모두 큼 |
| 커리큘럼 | 목표의 범위를 학습의 60% 시점까지 넓힘 | 3/5 | 0.48(0.44\~2.83) | 450,560(430,080\~798,720), 3개만 통과 | 겹침 |
| 명령 | 관절의 목표 각도를 바로 줌 | 5/5 | 0.99(0.93\~1.23) | 184,320(143,360\~655,360) | 모두 큼 |
| 명령 | 한 스텝에 0.025rad까지 | 5/5 | 0.69(0.59\~0.99) | 389,120(286,720\~839,680) | 모두 큼 |
| 명령 | 한 스텝에 0.1rad까지 | 5/5 | 0.42(0.38\~0.44) | 348,160(81,920\~368,640) | 겹침 |
| 관측 | 관절 속도를 뺌 | 5/5 | 0.33(0.29\~0.42) | 184,320(81,920\~266,240) | 겹침 |
| 관측 | 목표까지의 벡터를 뺌 | 1/5 | 1.63(1.30\~2.69) | 모두 통과하지 못함 | 모두 큼 |
| 관측 | 남은 시간을 추가 | 4/5 | 1.08(0.64\~1.57) | 184,320(102,400\~962,560) | 모두 큼 |

![과제를 하나씩 바꾼 학습 곡선](../results/2026-12-25/reach_variants/variants_of_task.png)

- 보상: 목표에 가까울 때 주는 보상은 마지막 1cm를 줄인다. 이 항을 빼면 목표에 가장 가까웠던 거리가 0.20cm에서 0.74cm로 커진다. 큰 명령에 주는 벌점은 목표 앞에서 팔이 멈추게 한다. 이 항을 빼면 목표 300개 가운데 298개에서 마지막 1초에도 팔이 움직인다. 목표까지의 거리 항과 관절 속도에 주는 벌점은 빼도 차이를 확인하지 못했다.
- 성공했을 때만 보상을 주면 시드 5개가 모두 학습하지 못했다. 성공을 한 번도 경험하지 못하면 받는 것이 큰 명령에 주는 벌점뿐이므로, 움직이지 않는 정책이 됐다.
- 커리큘럼(가까운 목표부터 학습하기)은 이 과제에서 결과를 나쁘게 했다. 기준에 못 미친 시드는 학습 초반에 나온 가까운 목표에서는 오차가 작고, 나중에 나온 먼 목표일수록 오차가 컸다(`curriculum.txt`). 쉬운 목표만 나오는 동안 탐색의 표준편차가 먼저 줄었기 때문이다(30만 스텝에서 기본 과제는 0.42, 60% 시점까지 넓힌 커리큘럼은 0.23).
- 명령: 관절의 목표 각도를 바로 주면 목표에 더 빨리 도착하지만(0.30초), 목표 300개 모두에서 마지막 1초에도 팔이 움직인다. 한 스텝에 옮길 수 있는 각도가 팔의 최고 속도를 정하므로, 그 값에 따라 도착하는 시간이 달라진다(0.025, 0.05, 0.1rad에서 1.27초, 0.57초, 0.30초).
- 관측: 목표까지의 벡터를 빼면 오차를 1cm 안으로 줄이지 못한다. 남은 시간을 넣으면 목표에 더 가까이 도착했다가(0.14cm), 멈추지 않고 한 방향으로 계속 움직여 목표를 지나친다(`task/with_the_time_left/seed_2/episode_0.txt`). 관절 속도는 빼도 차이를 확인하지 못했다.
- 안 된 것: 책상에 닿을 때 벌점을 줘도 팔이 책상에 걸리는 일이 없어지지 않았다. 팔이 1초 넘게 책상에 닿은 목표가 시드마다 1, 0, 4, 0, 0개이고, 기본 과제에서는 1, 2, 3, 1, 1개다(`task/desk_penalty/seed_?/desk_contacts.txt`).

### 목표에 도착했는가, 도착한 뒤에 머물렀는가

평가 표에는 목표 하나에 준 4초가 끝났을 때의 거리만 있다. 그래서 정책마다(기본값 10개와 설정을 바꾼 200개) 같은 목표 300개를 다시 실행해서, 도착한 목표(오차가 기준 안에 한 번이라도 들어온 목표)의 수, 가장 가까웠던 거리, 마지막 거리, 도착했다가 다시 멀어진 목표의 수를 측정했다(`arrival_and_stay_of_ppo.txt`, `arrival_and_stay_of_task.txt`, `arrival_and_stay_of_sac.txt`). 아래는 시드 5개의 중앙값이다.

| 정책 | 도착한 목표(300개 가운데) | 가장 가까웠던 거리 | 마지막 거리 | 다시 멀어진 목표 |
|---|---|---|---|---|
| PPO의 기본값 | 299개 | 0.20cm | 0.33cm | 4개 |
| PPO: 할인율 0.9 | 299개 | 0.08cm | 0.12cm | 2개 |
| PPO: 학습률 3e-3 | 173개 | 1.28cm | 3.51cm | 273개 |
| SAC의 기본값 | 279개 | 0.64cm | 0.92cm | 74개 |
| SAC: 할인율 0.9 | 294개 | 0.20cm | 0.38cm | 33개 |

307,200스텝을 학습한 SAC가 100만 스텝을 학습한 PPO만큼 목표에 가까이 도착한 설정은 할인율 0.9 하나다. 기준을 통과한 설정에서도, SAC는 도착했다가 다시 멀어지는 목표가 PPO보다 많다.

### 영상 보는 법

| 화면에 보이는 것 | 뜻 |
|---|---|
| 초록 고리와 분홍 점 | 고리는 목표이고 점은 손끝이다. 점이 고리 안에 들어가면 목표에 도착한 것이다 |
| 초록 '정상' | 손끝이 목표에서 1.5cm 안에 있다(과제의 성공 기준) |
| 빨강 '문제' | 손끝이 목표에서 1.5cm 넘게 떨어져 있고, 0.5초 동안 1cm도 가까워지지 않았다. 팔이 멈춘 것이다 |
| 파랑 '가는 중' | 위의 두 경우가 아닐 때다. 팔이 목표로 움직이고 있다 |
| 빨간 고리 '여기가 닿음' | 팔이 멈췄을 때 다른 물체나 자기 몸에 닿아 있는 위치다. 닿은 부분의 이름이 아래에 나온다 |

목표 하나의 결과는 평가와 같은 규칙으로, 4초가 끝났을 때의 거리로 정한다. 목표에 도착했으면 1초, 도착하지 못했으면 3초 동안 화면을 멈춘다. 영상을 다시 만드는 명령은 아래와 같다(한글 글꼴이 있어야 한다. Ubuntu에서는 `fonts-noto-cjk`).

```bash
cd reinforcement_learning
MUJOCO_GL=egl python render_reach_policy_videos.py --list explained_videos_of_the_reach_policies.json --results ../results --only episode_88
```

### 여러 정책을 나란히 보여 주는 영상

정책 4개가 같은 목표 3개(평가의 에피소드 0)로 움직이는 모습을 한 화면에 나란히 놓았다. 설정마다 시드 5개 가운데 오차가 중앙값인 정책을 골랐다. 영상에 쓸 시드와 에피소드는 영상을 보기 전에 정했다.

- PPO: [`reach_variants_of_ppo.mp4`](../results/2026-12-25/reach_variants/reach_variants_of_ppo.mp4)
- 과제: [`reach_variants_of_task.mp4`](../results/2026-12-25/reach_variants/reach_variants_of_task.mp4)
- SAC: [`reach_variants_of_sac.mp4`](../results/2026-12-25/reach_variants/reach_variants_of_sac.mp4). 기본값, 할인율 0.9, 할인율 0.999, 엔트로피 계수 0.2다. 할인율 0.9의 정책은 세 번째 목표에서 오차가 9.66cm다(관절의 목표 각도가 움직일 수 있는 범위의 끝에 있다). 평균 오차가 0.69cm인 정책도 300개 가운데 6개는 오차가 5cm를 넘는다.

![SAC의 정책 4개. 위에서부터 4초, 8초, 12초의 장면](../results/2026-12-25/reach_variants/reach_variants_of_sac_moments.png)

### 실행 방법

처음 두 줄이 학습과 비교다. `ppo` 대신 `sac`이나 `task`를 줄 수 있다(`task`를 비교할 때도 기본값은 `ppo`의 결과다). 데스크톱에서 `ppo`와 `task`는 3시간 20분, `sac`은 14시간쯤 걸린다. 이미 끝난 학습은 건너뛰므로, 중간에 멈췄다가 같은 명령으로 이어서 실행할 수 있다.

```bash
python reinforcement_learning/train_variants.py --variant-kind ppo --output outputs/variants/ppo --seeds 1 2 3 4 5
python reinforcement_learning/compare_variants.py --variant-kind ppo --default results/2026-12-24/reach_ppo_and_sac/ppo --variants outputs/variants/ppo --image outputs/variants/variants_of_ppo.png
python reinforcement_learning/analyze_ppo_variant_trainings.py --default results/2026-12-24/reach_ppo_and_sac/ppo --variants results/2026-12-25/reach_variants/ppo
python reinforcement_learning/analyze_sac_variant_trainings.py --default results/2026-12-24/reach_ppo_and_sac/sac --variants results/2026-12-25/reach_variants/sac
python reinforcement_learning/measure_target_arrival.py results/2026-12-25/reach_variants/sac/discount_0.9/seed_?
python reinforcement_learning/analyze_errors_by_curriculum_order.py results/2026-12-25/reach_variants/task/widen_until_60_percent/seed_?
python reinforcement_learning/train_reach_policy_with_ppo.py --output outputs/reach_ppo_discount_0.9 --steps 1000000 --seed 1 --setting discount=0.9
```

- 셋째 줄부터 여섯째 줄까지는 학습 없이 저장소의 결과로 실행한다.
- 마지막 줄은 설정값 하나를 바꿔 학습하는 명령이다. 알고리즘의 설정값은 `--setting 이름=값`, 과제의 설정값은 `--task 이름=값`으로 준다(예: `--task nearness_weight=0`). 이름은 `ppo.py`의 `PpoSettings`, `sac.py`의 `SacSettings`, `so101_reach_environment.py`의 `ReachTaskSettings`에 있다. 없는 이름이면 학습 전에 멈춘다.

## Isaac Lab: 로봇 수천 대로 동시에 학습하기

Isaac Lab v3.1.0에 들어 있는 SO-101의 팔 뻗기 과제(`Isaac-Reach-SO101-MDP2`)를, 빌린 서버의 NVIDIA T4 1개로 학습했다. 위의 MuJoCo 과제와는 다른 과제다. 손끝이 목표의 2cm 안에 들어가면 그 위치에서 성공으로 끝난다. 물리는 Newton(MuJoCo Warp)으로 계산하고, 학습은 RSL-RL의 PPO로 한다.

```bash
# Isaac Lab v3.1.0의 폴더에서
uv run isaaclab train --rl_library rsl_rl --task Isaac-Reach-SO101-MDP2 --num_envs 4096 --max_iterations 300 --seed 1 physics=newton_mjwarp
uv run --extra ovphysx isaaclab train --rl_library rsl_rl --task Isaac-Reach-SO101-MDP2 --num_envs 4096 --max_iterations 300 --seed 1 physics=ovphysx
# 이 저장소에서: 기록을 읽어서 표와 그림을 만든다
python reinforcement_learning/summarize_isaaclab_trainings.py --runs-directory results/2026-12-25/isaac_lab/runs --output-directory outputs/isaac_lab
```

환경 수만 바꿔서 학습한 결과다. 300번 반복했고, 환경 수마다 시드 5개의 중앙값이다(괄호 안은 범위). 성공률은 성공으로 끝난 환경의 비율이다.

| 환경 수 | 초당 스텝 | 마지막 성공률 | 성공률이 0.99가 될 때까지 걸린 시간 | 그때까지의 스텝 |
|---|---|---|---|---|
| 64 | 10,380 | 0.08(0.03\~0.09) | 0.99가 되지 못함 | - |
| 256 | 34,534 | 1.00 | 46.6초 | 155만 |
| 1,024 | 121,646 | 1.00 | 17.2초 | 197만 |
| 4,096 | 315,253 | 1.00 | 19.9초 | 570만 |

![환경 수만 다른 학습](../results/2026-12-25/isaac_lab/tables/isaaclab_environments_side_by_side.png)

- 환경을 늘리면 스텝을 더 많이 쓰지만, 스텝 하나를 계산하는 시간은 짧아진다. 환경 4,096개가 1,024개보다 먼저 0.99에 도달하지는 않았다.
- 물리 엔진만 PhysX(ovphysx)로 바꿔도 0.99가 되기까지의 반복 수는 거의 같다(57번과 56번). 초당 스텝은 0.54배이고 GPU 메모리는 5.6배를 쓴다.
- 반복을 1,000번까지 늘려도, 목표에 닿을 때까지 걸리는 스텝은 200번 뒤로 줄지 않는다(8.5\~8.6스텝).

### Isaac Sim을 설치해서 실행하기

Isaac Sim 6.3.0.0을 함께 설치하고 8가지를 실행했다(36분 51초). 같은 과제(Franka의 팔 뻗기, 환경 4,096개)에서 Newton은 1초에 149,361스텝, Isaac Sim의 PhysX는 79,967스텝을 계산한다. 10번 반복하는 학습을 한 번씩 실행해서 측정한 값이다. Isaac Sim의 PhysX로 Franka의 학습을 300번 끝까지 반복했고, RTX 화면의 영상 3개를 만들었다.

![Isaac Sim의 PhysX로 학습한 Franka의 네 장면](../results/2026-12-26/isaac_sim/franka_reach_physx_rtx_view_moments.png)

### 보행: 네 발 로봇과 휴머노이드의 평지 걷기

Isaac Lab에 들어 있는 평지 걷기 과제로 Unitree Go2(네 발), H1과 G1(휴머노이드)을 학습했다. 로봇마다 4,096대를 동시에 실행하고, 명령한 속도대로 걷도록 학습한다. 물리는 Newton으로 계산하고, 학습은 RSL-RL의 PPO로 한다. 모두 시뮬레이션이다.

걷는다고 판정하는 기준은 두 가지다. 정책을 로봇 1,024대에서 20초씩 밀지 않고 실행했을 때, 넘어져서 끝난 비율이 5% 이하여야 한다. 그리고 학습의 마지막 50번에서, 명령한 속도와 실제 속도의 차이가 평균 0.25m/s 이하여야 한다. 제자리에 서 있기만 하면 이 차이가 약 0.75m/s다. 첫날에는 첫째 기준만 정했고, 둘째 기준은 다음 날 학습 5개를 실행하기 전에 더했다.

| 학습 | 반복 | 넘어진 비율(밀지 않음) | 넘어진 비율(밂) | 명령한 속도와 실제 속도의 차이 | 판정 |
|---|---|---|---|---|---|
| H1 | 500 | 0.10% | 0.29% | 0.112m/s | 걸음 |
| G1 | 1,500 | 0.00% | 0.00% | 0.104m/s | 걸음 |
| Go2 | 300 | 19.14% | 34.67% | 0.715m/s | 걷지 못함 |

Go2는 과제에 적힌 반복 수(300번)로는 걷지 못하고 제자리에 서 있었다. 원인의 후보는 세 가지였다. 몸통 높이 보상의 목표(0.4m)가 로봇에게 너무 높거나, 시드의 운이 나빴거나, 반복이 모자란 것이다. 다음 날 값을 바꿔 가며 5번 학습했다.

| 바꾼 것 | 시드 | 반복 | 넘어진 비율(밀지 않음) | 명령한 속도와 실제 속도의 차이 | 판정 |
|---|---|---|---|---|---|
| 목표 높이 0.32m | 1 | 300 | 23.14% | 0.256m/s | 걷지 못함 |
| 시드 | 42 | 300 | 16.60% | 0.693m/s | 걷지 못함 |
| 목표 높이 0.32m와 시드 | 42 | 300 | 16.70% | 0.222m/s | 걷지 못함 |
| 높이 보상을 거의 끔(가중치 −30 → −0.001) | 1 | 300 | 14.26% | 0.232m/s | 걷지 못함 |
| **반복** | 1 | 1,000 | **4.10%** | **0.122m/s** | **걸음** |

![왼쪽은 300번, 오른쪽은 1,000번 학습한 Go2](../results/2026-12-27/go2_locomotion/go2_before_and_after_moment.png)

![Go2의 학습 6개의 과정](../results/2026-12-27/go2_locomotion/tables/locomotion_trainings.png)

- 걷지 못한 원인은 반복이 모자란 것이었다. 과제를 바꾸지 않고 1,000번 반복하면 걷는다. 시드의 운은 원인이 아니었다.
- 처음에는 목표 높이가 원인이라고 생각했다. 그런데 목표를 낮춘 학습 2개도 기준에 못 미쳐서, 그 생각은 확인되지 않았다.
- 목표를 낮추거나 높이 보상을 끈 학습에서는, 명령한 속도와 실제 속도의 차이가 300번 안에 0.22\~0.26m/s까지 줄었다. 높은 목표가 학습을 느리게 하는 것으로 보인다. 이것은 결과를 본 뒤에 더한 해석이고, 따로 확인하지 않았다.

```bash
# Isaac Lab v3.1.0의 폴더에서
uv run --extra video isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 4096 --max_iterations 1000 --seed 1 physics=newton_mjwarp
# 과제의 값을 하나 바꿀 때는 명령의 끝에 붙인다
#   env.rewards.base_height_l2.params.target_height=0.32
# 이 저장소에서: 기록을 읽어서 표와 그림을 만든다
python reinforcement_learning/summarize_locomotion_trainings.py --runs-directory results/2026-12-26/locomotion/runs --runs-directory results/2026-12-27/go2_locomotion/runs --output-directory outputs/locomotion --task Go2
```

영상: [Go2의 300번과 1,000번](../results/2026-12-27/go2_locomotion/go2_before_and_after_explained.mp4), [H1](../results/2026-12-26/locomotion/runs/h1_video/h1_explained.mp4), [G1](../results/2026-12-26/locomotion/runs/g1_video/g1_explained.mp4)

남은 것: 1,000번 반복한 결과는 시드 1개의 것이다. 실제 로봇에서는 확인하지 않았다. 학습한 정책을 다른 시뮬레이터에서 실행한 결과와, 울퉁불퉁한 바닥에서 추가로 학습한 결과는 [아래](#학습한-보행-정책을-다른-시뮬레이터에서-실행하기-sim-to-sim)에 있다.

### 안 된 것

- 환경 64개로는 300번 반복해도 학습되지 않았다. 스텝이 46만 개뿐이었다. 반복을 늘리면 학습되는지는 실행해 보지 않았다.
- SO-101의 팔 뻗기 과제에는 Isaac Sim의 PhysX 설정이 없어서 Franka의 과제로 대신했다.
- SO-101의 영상 2개에는 목표가 화면에 표시되지 않는다. 손끝이 목표에 닿았는지 영상으로는 알 수 없다. 목표를 표시해서 다시 찍지는 않았다.
- 블록 쌓기는 무작위 명령으로 장면만 확인했다. 학습하지 않았다.
- Isaac Sim(Kit) 안에서 실행하는 방법은 Isaac Lab 3.2에서 없어진다고 콘솔에 나온다. 이 방법은 3.1까지만 쓸 수 있다.

결과: [`results/2026-12-25/isaac_lab/`](../results/2026-12-25/isaac_lab/), [`results/2026-12-26/isaac_sim/`](../results/2026-12-26/isaac_sim/)

## 학습한 보행 정책을 다른 시뮬레이터에서 실행하기 (sim-to-sim)

Isaac Lab에서 학습한 보행 정책 세 개(H1, G1, Go2)를 다시 학습시키지 않고 MuJoCo(CPU)에서 실행한다. 학습한 시뮬레이터에서만 걷는 정책이라면 다른 시뮬레이터로 옮기자마자 넘어진다. 실제 로봇에 올리기 전에 하는 첫 번째 확인이다.

![Isaac Lab과 MuJoCo에서 실행한 같은 정책](../results/2026-12-31/walk_in_mujoco/scenes_walk_in_mujoco.jpg)

영상: [두 시뮬레이터에서 실행한 같은 정책, 모델의 값 하나 때문에 넘어진 Go2, 걷는 도중에 밀기](../results/2026-12-31/walk_in_mujoco/walk_in_mujoco.mp4)

| | 학습한 곳 | 옮긴 곳 |
|---|---|---|
| 시뮬레이터 | Isaac Lab 3.1. 물리 계산은 GPU의 Newton(MuJoCo Warp)이 한다 | MuJoCo(CPU) |
| 로봇 모델 | Isaac Lab의 USD | MuJoCo Menagerie의 MJCF. 무게, 충돌 모양, 관절의 마찰, 모터의 최대 힘이 다르다 |
| 바닥 | 발이 닿으면 단단하게 밀어낸다. 버티는 힘(강성)이 160,000, 움직임을 늦추는 힘(감쇠)이 1,100이다. 물리 계산은 2.5ms마다 한다 | 기본 설정에서는 0.02초에 걸쳐 밀어낸다. 물리 계산은 5ms마다 한다 |

합격 기준은 학습할 때와 같다. 20초씩 걷게 했을 때 넘어진 비율이 5% 이하이고, 명령한 속도와 실제 속도의 차이가 평균 0.25m/s 이하이면 통과다. 조건마다 에피소드 200번을 실행했다.

| 로봇 | 옮긴 모델 | 넘어진 횟수 | 명령한 속도와 실제 속도의 차이 | 판정 |
|---|---|---|---|---|
| H1 | 모델에 적힌 그대로 | 200번 가운데 12번(6.0%) | 0.165m/s | 기준에 못 미침 |
| H1 | 바닥을 단단하게 설정 | 200번 가운데 5번(2.5%) | 0.105m/s | 통과 |
| G1 | 모델에 적힌 그대로 | 200번 가운데 0번(0.0%) | 0.088m/s | 통과 |
| G1 | 바닥을 단단하게 설정 | 200번 가운데 1번(0.5%) | 0.080m/s | 통과 |
| Go2 | 모델에 적힌 그대로 | 200번 가운데 196번(98.0%) | 0.514m/s | 기준에 못 미침 |
| Go2 | 관절의 움직임을 늦추는 힘(감쇠)을 로봇을 만든 회사의 값으로 바꿈 | 200번 가운데 3번(1.5%) | 0.147m/s | 통과 |
| Go2 | 거기에 바닥도 단단하게 설정 | 200번 가운데 6번(3.0%) | 0.149m/s | 통과 |

아래는 조건을 하나씩 바꿔 평가한 결과다. 모두 바닥을 단단하게 설정한 모델에서 바꿨다. 그래프의 점선이 합격 기준(5%)이고, 가운데가 빈 점은 조건을 바꾸지 않은 모델이다.

![조건을 하나씩 바꿨을 때 넘어진 비율](../results/2026-12-31/walk_in_mujoco/falls_when_things_change.png)

| 바꾼 조건 | H1 | G1 | Go2 |
|---|---|---|---|
| 바꾸지 않음 | 2.5% | 0.5% | 3.0% |
| 걷는 도중에 최대 0.5m/s로 밀기(학습할 때와 같음) | 2.5% | 0.5% | 2.5% |
| 걷는 도중에 최대 1.0m/s로 밀기 | 11.0% (기준에 못 미침) | 12.0% (기준에 못 미침) | 4.0% |
| 걷는 도중에 최대 1.5m/s로 밀기 | 27.0% (기준에 못 미침) | 29.0% (기준에 못 미침) | 12.5% (기준에 못 미침) |
| 걷는 도중에 최대 2.0m/s로 밀기 | 42.5% (기준에 못 미침) | 40.5% (기준에 못 미침) | 23.0% (기준에 못 미침) |
| 바닥의 마찰 계수 0.8 | 2.5% | 0.5% | 3.0% |
| 바닥의 마찰 계수 0.6 | 2.5% | 0.0% | 3.5% |
| 바닥의 마찰 계수 0.4 | 6.0% (기준에 못 미침) | 1.0% | 13.5% (기준에 못 미침) |
| 바닥의 마찰 계수 0.2 | 95.5% (기준에 못 미침) | 60.5% (기준에 못 미침) | 58.5% (기준에 못 미침) |
| 몸통의 무게 0.7배 | 2.0% | 1.5% | 0.5% |
| 몸통의 무게 1.3배 | 6.0% (기준에 못 미침) | 0.0% | 6.0% (기준에 못 미침) |
| 몸통의 무게 1.6배 | 8.5% (기준에 못 미침) | 1.0% | 10.0% (기준에 못 미침) |
| 명령(action)이 모터에 20ms 늦게 도착 | 7.0% (기준에 못 미침) | 28.0% (기준에 못 미침) | 2.0% |
| 명령이 모터에 40ms 늦게 도착 | 66.0% (기준에 못 미침) | 96.0% (기준에 못 미침) | 43.0% (기준에 못 미침) |
| 명령이 모터에 60ms 늦게 도착 | 100.0% (기준에 못 미침) | 100.0% (기준에 못 미침) | 97.5% (기준에 못 미침) |
| 관측(observation)에 학습할 때와 같은 잡음을 넣음 | 2.0% | 1.5% | 3.5% |

학습할 때 겪은 조건(최대 0.5m/s로 밀기, 관측의 잡음)에서는 다른 시뮬레이터로 옮긴 뒤에도 넘어진 비율이 합격 기준 안에 있다. 몸통의 무게는 학습할 때 0.8\~1.25배 사이에서 바꿨는데, 0.7배에서는 기준 안이고 1.3배에서는 H1과 Go2가 기준을 조금 넘는다(6.0%). 가장 약한 조건은 정책이 보낸 명령이 모터에 늦게 도착하는 것(지연)이다. 학습할 때는 지연이 없었기 때문이다. 지연이 40ms이면 H1은 66%, G1은 96%, Go2는 43%가 넘어진다.

```bash
# 로봇 모델(저장소에는 넣지 않는다)
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git reinforcement_learning/external/walking_robots
git -C reinforcement_learning/external/walking_robots checkout 75baad4 -- unitree_h1 unitree_go2
git -C reinforcement_learning/external/walking_robots checkout cddb24f -- unitree_g1

python reinforcement_learning/evaluate_walking_in_mujoco.py --episodes 200 --workers 4 --output <폴더>
python reinforcement_learning/plot_walking_evaluation.py --table <폴더>/walk_in_mujoco.csv --figure <폴더>/falls_when_things_change.png
python reinforcement_learning/render_sim_to_sim_walking_video.py --table <폴더>/walk_in_mujoco.csv --output <폴더>/walk_in_mujoco.mp4
```

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| Go2가 옮기자마자 넘어졌다(200번 가운데 196번) | 옮긴 모델에는 관절의 움직임을 늦추는 힘(감쇠)이 2N·m·s/rad로 적혀 있다. 학습할 때의 모델은 0이고, 로봇을 만든 회사의 MuJoCo 모델은 0.1이다 | 이 값 하나를 로봇을 만든 회사의 값으로 바꿨다. 넘어진 횟수가 200번 가운데 3번으로 줄었다 |
| H1이 200번 가운데 12번 넘어져 합격 기준(5%)에 못 미쳤다. 12번 모두 출발하고 3초 안에 넘어졌다 | 학습할 때처럼 바닥에서 조금 뜬 위치에서, 몸통에 초기 속도가 있는 상태로 출발한다. 발이 내려와 바닥에 닿을 때 바닥이 눌리는 정도가 학습할 때와 다르다. 관절의 관성, 관절의 움직임을 늦추는 힘, 모터의 힘은 바꿔 봐도 결과가 같았다 | 바닥이 발을 밀어내는 시간을 0.02초에서 0.005초로 줄이고, 물리 계산의 간격을 학습할 때와 같은 2.5ms로 했다. 넘어진 횟수가 200번 가운데 5번으로 줄었다 |
| G1의 관절이 정책과 맞지 않았다 | Menagerie의 G1이 2024년 12월에 새 모델로 바뀌면서, 관절 수(29개)와 관절이 0도일 때의 자세가 학습할 때의 모델(관절 37개)과 달라졌다 | 바뀌기 전의 모델(2024년 7월)을 쓴다 |

## 명령이 늦게 도착해도 넘어지지 않게 추가 학습하기

다른 시뮬레이터로 옮긴 보행 정책이 가장 약했던 조건은 지연이었다. 정책이 보낸 명령(action)이 모터에 40ms 늦게 도착하면 H1은 68.5%, G1은 95.5%, Go2는 47.0%가 넘어진다. Isaac Lab에서 학습할 때는 명령이 곧바로 모터에 도착했기 때문이다. 이미 학습한 이 정책에서 시작해, MuJoCo에서 지연을 무작위로 넣어 추가로 학습시켰다.

![명령이 모터에 늦게 도착하는 시간에 따라 넘어진 비율](../results/2027-01-01/walk_with_delay/falls_with_delay.png)

영상: [명령이 40ms 늦게 도착할 때, 추가 학습 전과 후](../results/2027-01-01/walk_with_delay/walk_with_delay.mp4)

### 방법

- **이미 학습한 신경망에서 시작한다.** Isaac Lab의 체크포인트(학습 도중의 신경망을 저장한 파일, `model_*.pt`)에 들어 있는 액터(actor)와 크리틱(critic)을 불러온다. 액터는 모터에 보낼 명령을 정하는 신경망(정책)이고, 크리틱은 지금 상태가 얼마나 좋은지 예측하는 신경망이다. 보상 항목과 가중치, 걸으라고 주는 속도, 관측(observation)에 넣는 잡음, 걷는 도중에 로봇을 미는 속도(최대 0.5m/s), 몸통 무게를 바꾸는 범위는 Isaac Lab에서 학습할 때와 같다.
- **학습할 때 지연을 무작위로 넣는다.** 에피소드마다 지연을 0\~3스텝(0\~60ms) 가운데에서 무작위로 고른다. 지연의 최댓값은 0스텝에서 시작해 3스텝까지 조금씩 올린다. 쉬운 조건에서 시작해 조금씩 어렵게 하는 이 방법을 커리큘럼 학습(curriculum learning)이라고 한다.
- **직전에 보낸 명령 3개를 정책의 입력에 넣는다.** 원래 정책은 직전에 보낸 명령 1개만 입력으로 받았다. 3개로 늘리면 아직 모터에 도착하지 않은 명령이 모두 입력에 들어간다. 새로 늘린 입력에 곱하는 가중치는 0에서 시작하므로, 추가 학습을 시작할 때는 원래 정책과 똑같이 걷는다. 지연이 몇 스텝인지는 정책에 알려 주지 않는다.
- **크리틱에는 지금의 지연이 몇 스텝인지도 입력으로 넣는다.** 크리틱은 학습할 때만 쓰는 신경망이다.
- 물리 계산은 CPU 스레드들이 나눠서 한다(`mujoco.rollout`). 로봇 1,024대를 동시에 시뮬레이션하고, 정책 하나를 9,977,856스텝 동안 학습시킨다.

### 결과

합격 기준은 학습하기 전에 정했다. 지연이 없을 때와 40ms일 때 모두, 에피소드 200번 가운데 넘어진 비율이 5% 이하이고 명령한 속도와 실제 속도의 차이가 0.25m/s 이하여야 한다. 시드 2개가 모두 이 기준을 통과해야 한다.

| 로봇 | 학습 방법 | 지연 없음 | 20ms | 40ms | 60ms | 최대 1m/s로 밀기 | 기준을 통과한 시드 |
|---|---|---|---|---|---|---|---|
| H1 | 추가 학습 전 | 2.5% | 7.0% | 68.5% | 100.0% | 11.0% | 0 / 1 |
| H1 | 지연을 넣지 않고 추가 학습 | 1.2% | 7.5% | 58.0% | 100.0% | 11.0% | 0 / 2 |
| H1 | 지연을 넣어 추가 학습 | 1.2% | 0.0% | 0.5% | 7.5% | 11.0% | 2 / 2 |
| H1 | 지연을 넣고, 직전 명령 3개를 입력에 추가 | 1.0% | 0.0% | 0.5% | 7.0% | 13.0% | 2 / 2 |
| G1 | 추가 학습 전 | 0.5% | 28.0% | 95.5% | 100.0% | 12.0% | 0 / 1 |
| G1 | 지연을 넣지 않고 추가 학습 | 0.0% | 2.2% | 46.5% | 100.0% | 8.8% | 0 / 2 |
| G1 | 지연을 넣어 추가 학습 | 0.0% | 0.0% | 0.2% | 12.2% | 5.5% | 2 / 2 |
| G1 | 지연을 넣고, 직전 명령 3개를 입력에 추가 | 0.0% | 0.0% | 0.0% | 7.0% | 2.0% | 2 / 2 |
| Go2 | 추가 학습 전 | 3.0% | 1.5% | 47.0% | 97.5% | 4.0% | 0 / 1 |
| Go2 | 지연을 넣지 않고 추가 학습 | 1.0% | 4.8% | 51.8% | 98.0% | 2.2% | 0 / 2 |
| Go2 | 지연을 넣어 추가 학습 | 1.5% | 1.5% | 2.2% | 6.2% | 2.5% | 2 / 2 |
| Go2 | 지연을 넣고, 직전 명령 3개를 입력에 추가 | 1.0% | 1.0% | 3.0% | 4.8% | 1.2% | 2 / 2 |

표의 숫자는 넘어진 비율이다. 로봇 세 종류 모두 합격 기준을 통과했다. 기준에 못 미쳐 학습을 다시 한 경우는 없다.

- **넘어지지 않게 된 것은 학습할 때 지연을 넣었기 때문이다.** 지연을 넣지 않고 같은 스텝만큼 추가 학습한 정책은 지연이 40ms일 때 여전히 H1 58.0%, G1 46.5%, Go2 51.8%가 넘어졌다. 지연을 넣어 추가 학습한 정책은 0.5%, 0.2%, 2.2%가 넘어졌다.
- **직전에 보낸 명령 3개를 정책의 입력에 넣은 것은, 지연이 40ms일 때는 차이를 만들지 못했다.** 에피소드 400번 가운데 넘어진 횟수가 H1은 2번에서 2번, G1은 1번에서 0번, Go2는 9번에서 12번이 됐다. 지연이 60ms일 때는 세 로봇 모두 넘어진 횟수가 줄었다(30번 → 28번, 49번 → 28번, 25번 → 19번).
- **지연이 60ms일 때는 아직 합격 기준(5%)보다 많이 넘어지는 로봇이 있다.** 추가 학습 전에는 100%, 100%, 97.5%가 넘어졌고, 추가 학습 후에는 7.0%, 7.0%, 4.8%가 넘어진다. 합격 기준은 40ms까지로 정했고, 60ms의 결과는 참고로만 기록하기로 했다.
- **추가 학습 전에 잘하던 것은 그대로다.** 지연이 없을 때 넘어진 비율은 1.0%, 0.0%, 1.0%다(추가 학습 전 2.5%, 0.5%, 3.0%). 명령한 속도와 실제 속도의 차이는, 시드 2개 가운데 큰 쪽이 지연 40ms에서 0.108, 0.151, 0.124m/s이고 지연이 없을 때 0.111, 0.091, 0.102m/s다(기준 0.25m/s).
- 걷는 도중에 최대 1m/s로 밀었을 때는 G1(12.0% → 2.0%)과 Go2(4.0% → 1.2%)가 덜 넘어지고, H1은 나아지지 않았다(11.0% → 13.0%). 학습할 때 미는 속도는 Isaac Lab에서 학습할 때와 같은 최대 0.5m/s로 두었다.

'추가 학습 전'의 줄은 데스크톱에서 같은 코드와 같은 시드로 다시 평가한 것이다. 다른 PC에서 평가한 `results/2026-12-31/walk_in_mujoco/`의 표와는 지연 40ms에서 넘어진 횟수가 조금 다르다(200번 가운데 H1 132번 → 137번, G1 192번 → 191번, Go2 86번 → 94번). 지연이 없을 때(5번, 1번, 6번)와 60ms일 때(200번, 200번, 195번)는 같다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 같은 스텝만큼 더 학습시키기만 해서는 고쳐지지 않았다(지연 40ms에서 58.0%, 46.5%, 51.8%가 넘어짐) | 학습하는 동안 지연을 한 번도 겪지 않는다 | 에피소드마다 지연을 0\~60ms 사이에서 무작위로 넣었다(0.5%, 0.2%, 2.2%) |
| 직전에 보낸 명령 3개를 정책의 입력에 넣어도, 지연이 40ms일 때는 더 나아지지 않았다(400번 가운데 2번 → 2번, 1번 → 0번, 9번 → 12번) | 확인하지 못했다 | 고치지 않았다. 지연이 60ms일 때는 넘어진 횟수가 줄어서(30번 → 28번, 49번 → 28번, 25번 → 19번), 이 정책을 다음 작업(울퉁불퉁한 바닥)의 출발점으로 썼다 |
| 지연이 60ms일 때는 아직 7.0%, 7.0%, 4.8%가 넘어진다 | 확인하지 못했다 | 고치지 않았다. 합격 기준은 평가하기 전에 40ms까지로 정했다 |
| 저장한 정책 파일(`policy.pt`)에 학습한 PC의 폴더 이름이 들어 있었다 | `torch.jit.save`는 계산마다 그 계산이 적힌 소스 파일의 경로를 함께 저장한다 | 저장할 때 그 기록을 지운다(`strip_source_paths`). 남아 있지 않은지는 테스트가 확인한다. 이미 학습한 정책 파일도 같은 함수로 지웠고, 정책의 출력은 그대로다 |
| 이전에 올린 정책 파일 11개(Isaac Lab이 내보낸 `policy.pt`)에도 같은 기록이 있었다. 학습한 서버의 폴더 경로였다 | 위와 같다 | 같은 함수로 지웠다. 파일마다 같은 입력을 넣어 출력이 지우기 전과 같은지 확인했다. `results/` 아래의 모든 정책 파일에 이 기록이 없는지 테스트가 확인한다 |

### 실행 방법

```bash
pytest tests/test_walking_with_action_delay.py
python reinforcement_learning/train_walking_with_action_delay.py --robot h1 --method delay_and_memory --seed 1 --output outputs/walks/policies/h1_delay_and_memory_seed_1
python reinforcement_learning/evaluate_walking_in_mujoco.py --robots h1 --policy outputs/walks/policies/h1_delay_and_memory_seed_1/policy.pt --conditions firm_floor delay_1 delay_2 delay_3 --output outputs/walks/walks/h1_delay_and_memory_seed_1
python reinforcement_learning/compare_walking_with_action_delay.py --baseline <추가 학습 전의 정책을 평가한 표> --evaluations outputs/walks/walks --output outputs/walks
python reinforcement_learning/render_walking_video_with_action_delay.py --table outputs/walks/walk_with_delay.csv --policies outputs/walks/policies --robots h1 --output outputs/walks/walk_with_delay.mp4
```

남은 것: 에피소드 도중에 지연이 바뀌는 경우와 명령이 아예 도착하지 않는 경우는 학습에 넣지 않았다. 실제 로봇에서는 확인하지 못했다.

## 울퉁불퉁한 바닥에서도 걷도록 추가 학습하기

지금까지의 보행 정책은 완전히 평평한 바닥에서만 학습하고 평가했다. 여기서는 20cm 간격의 점마다 높이를 무작위로 정해 울퉁불퉁한 바닥을 만들고, 그 바닥에서 정책을 평가한 뒤 추가로 학습시킨다. 정책은 바닥의 모양을 입력으로 받지 않는다. 관절의 각도와 몸통의 기울기만으로 걸어야 한다.

![바닥의 높이 차이에 따라 넘어진 비율](../results/2027-01-01/walk_on_bumps/falls_on_bumps.png)

영상: [높이 차이가 최대 8cm인 바닥에서, 추가 학습 전과 후](../results/2027-01-01/walk_on_bumps/walk_on_bumps.mp4)

### 방법

- **이미 학습한 신경망에서 시작한다.** [지연을 넣어 추가 학습한](#명령이-늦게-도착해도-넘어지지-않게-추가-학습하기) 액터(actor)와 크리틱(critic)을 불러온다. 보상, 걸으라고 주는 속도, 관측(observation)의 잡음, 걷는 도중에 로봇을 미는 속도는 그대로다.
- **바닥의 높이 차이를 무작위로 고른다.** 에피소드마다 바닥의 높이 차이(가장 낮은 곳과 가장 높은 곳의 차이)를 0, 2, 4, 6, 8, 10cm 가운데에서 무작위로 고른다. 처음에는 평평한 바닥(0cm)에서 시작하고, 학습이 진행되면서 고를 수 있는 높이 차이의 최댓값을 10cm까지 조금씩 올린다. 쉬운 조건에서 시작해 조금씩 어렵게 하는 이 방법을 커리큘럼 학습(curriculum learning)이라고 한다. 출발하는 위치도 에피소드마다 다르다.
- **출발 직후의 상황을 더 자주 학습하게 한다.** 본 실행 전에 해 본 시험 실행에서, 넘어진 경우는 거의 모두 출발하고 2초 안에 있었다. 그래서 학습할 때만, 출발할 때 몸통에 주는 초기 속도의 최댓값을 0.5에서 0.75(m/s, rad/s)로 올리고, 로봇 3대 가운데 1대는 2\~4초마다 다시 출발시킨다. 평가할 때는 이전과 같이 초기 속도를 최대 0.5로 주고 20초 동안 걷게 한다.
- **지연을 넣어 추가 학습하면서 얻은 것을 잃지 않게 한다.** 명령(action)의 지연(0\~60ms)을 계속 무작위로 넣는다. 저장할 정책은, 바닥 6가지와 '평평한 바닥에서 지연 40ms'에서 넘어진 비율을 모두 더한 값이 가장 작았을 때의 것으로 고른다.

### 결과

합격 기준은 학습하기 전에 정했다. 높이 차이 4cm와 8cm에서 에피소드 200번 가운데 넘어진 비율이 5% 이하이고, 명령한 속도와 실제 속도의 차이가 0.25m/s 이하여야 한다. 평평한 바닥과 '평평한 바닥에서 지연 40ms'의 기준도 함께 통과해야 한다. 시드 2개가 모두 통과해야 합격이다. 처음에는 기준을 4cm로만 정했다. 그런데 다른 PC에서 추가 학습 전의 정책을 에피소드 50번씩 평가해 보니, 4cm에서는 세 로봇 모두 이미 기준을 통과했다(넘어진 비율 2%, 0%, 2%). 그래서 학습하기 전에 8cm를 기준에 더했다.

| 로봇 | 정책 | 평평한 바닥 | 2cm | 4cm | 6cm | 8cm | 10cm | 평평한 바닥에서 지연 40ms | 기준을 통과한 시드 |
|---|---|---|---|---|---|---|---|---|---|
| H1 | 평평한 바닥에서만 학습 | 2.5% | 0.5% | 1.0% | 2.5% | 6.5% | 19.0% | 68.5% | 0 / 1 |
| H1 | 거기에 지연을 넣어 추가 학습 | 1.0% | 0.0% | 0.2% | 2.2% | 7.5% | 15.2% | 0.5% | 0 / 2 |
| H1 | **울퉁불퉁한 바닥에서 추가 학습** | 0.2% | 0.0% | 0.0% | 0.2% | 0.8% | 2.8% | 0.0% | 2 / 2 |
| G1 | 평평한 바닥에서만 학습 | 0.5% | 0.5% | 0.5% | 2.5% | 23.0% | 72.0% | 95.5% | 0 / 1 |
| G1 | 거기에 지연을 넣어 추가 학습 | 0.0% | 0.2% | 2.0% | 4.2% | 10.0% | 52.2% | 0.0% | 1 / 2 |
| G1 | **울퉁불퉁한 바닥에서 추가 학습** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.5% | 0.0% | 2 / 2 |
| Go2 | 평평한 바닥에서만 학습 | 3.0% | 2.5% | 6.0% | 11.0% | 35.5% | 69.0% | 47.0% | 0 / 1 |
| Go2 | 거기에 지연을 넣어 추가 학습 | 1.0% | 0.5% | 0.8% | 2.5% | 18.8% | 64.8% | 3.0% | 0 / 2 |
| Go2 | **울퉁불퉁한 바닥에서 추가 학습** | 0.2% | 0.5% | 0.2% | 0.2% | 0.5% | 12.2% | 1.0% | 2 / 2 |

표의 숫자는 넘어진 비율이다. 로봇 세 종류 모두 합격 기준을 통과했다. 기준에 못 미쳐 학습을 다시 한 경우는 없다.

- **높이 차이가 8cm인 바닥에서** 넘어진 비율이 H1은 6.5%에서 0.8%로, G1은 23.0%에서 0.0%로, Go2는 35.5%에서 0.5%로 줄었다(평평한 바닥에서만 학습한 정책 → 울퉁불퉁한 바닥에서 추가 학습한 정책). 명령한 속도와 실제 속도의 차이는 시드 2개 가운데 큰 쪽이 0.135, 0.188, 0.143m/s다(기준 0.25m/s).
- **지연만 넣어 추가 학습한 정책은 울퉁불퉁한 바닥에서는 넘어졌다.** 높이 차이가 8cm일 때 7.5%, 10.0%, 18.8%가 넘어진다. 울퉁불퉁한 바닥에서 직접 학습시켜야 했다.
- **이전에 학습한 것을 잃지 않았다.** 넘어진 비율이 평평한 바닥에서 0.2%, 0.0%, 0.2%이고, 평평한 바닥에서 지연이 40ms일 때 0.0%, 0.0%, 1.0%다.
- **높이 차이 10cm의 결과는 참고로만 기록했다.** 2.8%, 2.5%, 12.2%가 넘어진다. Go2는 시드에 따라 200번 가운데 14번과 35번으로 차이가 컸고, G1도 10번과 0번이었다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 처음 정한 기준(높이 차이 4cm)은 추가 학습 전의 정책도 통과했다. 다른 PC에서 에피소드 50번씩 평가했을 때 넘어진 비율이 2%, 0%, 2%였다 | 평가하기 전에 어림잡은 높이가 너무 낮았다 | 학습하기 전에 판정하는 높이에 8cm를 더했다. 4cm의 기준도 그대로 두었다. 에피소드 200번씩 평가한 결과에서는 Go2가 4cm에서도 6.0%가 넘어진다 |
| 출발하고 1초 만에 넘어지는 로봇이 있었다 | 로봇을 바닥 전체에서 가장 높은 곳의 높이에 맞춰 놓았다. 그래서 낮은 곳에서 출발하는 로봇은 몇 cm를 떨어지면서 출발했다 | 발이 놓일 범위 안에서 가장 높은 곳의 높이에 맞춰 놓는다. 학습할 때와 평가할 때 모두 그렇게 한다 |
| G1은 울퉁불퉁한 바닥에서 학습을 시작하면 메모리가 부족해서 프로그램이 종료됐다 | G1의 모델은 충돌 계산에 쓰는 메시(mesh) 때문에 하나가 55MB다. 몸통의 무게와 바닥 종류마다 하나씩, 모두 96개를 만들었다 | MuJoCo는 메시끼리의 충돌을 메시의 볼록 껍질(convex hull)로만 계산한다. 그래서 볼록 껍질의 꼭짓점만 200개까지 남겼다(`convex_hull_meshes.py`). 모델 하나가 4.5MB가 됐다 |
| 1,000만 스텝을 학습한 H1이 높이 차이 8cm에서 100번 가운데 4번 넘어졌다(시험 실행) | 4번 모두 출발하고 2초 안에 넘어졌다. 에피소드 20초 가운데 출발 직후는 2초뿐이라, 그 상황을 학습할 기회가 적었다 | 학습할 때만 출발할 때의 초기 속도를 더 크게 주고, 로봇 3대 가운데 1대는 2\~4초마다 다시 출발시켰다. 시험 실행에서 8cm일 때 넘어진 횟수가 200번 가운데 3번(1.5%)이 됐다 |
| 높이 차이 10cm에서 Go2는 아직 12.2%가 넘어진다(시드에 따라 200번 가운데 14번과 35번) | 확인하지 못했다 | 고치지 않았다. 합격 기준은 평가하기 전에 8cm로 정했고, 10cm의 결과는 참고로만 기록하기로 했다 |
| 처음 만든 영상에서는 H1과 G1이 왼쪽과 오른쪽에서 똑같이 걸어서, 무엇이 달라졌는지 보이지 않았다 | 추가 학습 전의 정책도 높이 차이 8cm에서 열 번 가운데 아홉 번은 넘어지지 않는다. 그런데 넘어지는 에피소드를 40번 안에서만 찾았다 | 400번까지 찾도록 고쳤다(`MAX_SEARCH_SEEDS_ON_TERRAIN`). 세 로봇 모두 왼쪽 정책이 넘어지는 에피소드로 영상을 다시 만들었다 |

### 실행 방법

```bash
pytest tests/test_walking_on_uneven_terrain.py
python reinforcement_learning/train_walking_on_uneven_terrain.py --robot h1 --seed 1 --start-from outputs/walks/policies/h1_delay_and_memory_seed_1 --output outputs/walks/policies/h1_bumps_seed_1
python reinforcement_learning/evaluate_walking_in_mujoco.py --robots h1 --policy outputs/walks/policies/h1_bumps_seed_1/policy.pt --conditions firm_floor delay_2 bumps_2cm bumps_4cm bumps_6cm bumps_8cm bumps_10cm --output outputs/walks/walks/h1_bumps_seed_1
python reinforcement_learning/compare_walking_on_uneven_terrain.py --baseline <추가 학습 전의 정책을 평가한 표> --evaluations outputs/walks/walks --output outputs/walks
python reinforcement_learning/render_walking_video_on_uneven_terrain.py --table outputs/walks/walk_on_bumps.csv --policies outputs/walks/policies --robots h1 --output outputs/walks/walk_on_bumps.mp4
```

남은 것: 계단처럼 수직으로 솟은 턱과, 센서로 바닥의 모양을 보면서 걷는 것은 하지 않았다. 실제 로봇에서는 확인하지 못했다.

## 사람의 동작을 따라 하는 휴머노이드

앞의 보행 정책은 '이 속도로 걸어라'는 명령을 따랐다. 여기서는 사람의 동작 3가지(걷다가 돌아서기, 팔 벌려 뛰기와 몸통 비틀기, 살사 춤)를 온몸으로 따라 한다. 로봇은 Unitree G1(관절 29개)이고, 시뮬레이션에서만 실행했다.

![왼쪽은 사람의 모션 캡처, 가운데는 관절 각도만 받아서 넘어진 로봇, 오른쪽은 학습한 정책으로 같은 자세를 하고 서 있는 로봇이다](../results/2026-12-30/g1_follows_a_person/g1_follows_a_person_13_29_moment.png)

영상: [걷다가 돌아서기](../results/2026-12-30/g1_follows_a_person/g1_follows_a_person_36_02.mp4), [팔 벌려 뛰기와 몸통 비틀기](../results/2026-12-30/g1_follows_a_person/g1_follows_a_person_13_29.mp4), [살사 춤](../results/2027-01-01/salsa_right_speed/g1_follows_a_person_61_01_right_speed.mp4)

### 사람의 동작을 로봇의 동작으로 바꾸기

사람과 로봇은 뼈의 길이와 관절이 움직이는 범위가 다르다. 그래서 사람의 관절 각도를 그대로 쓰지 않고, 프레임마다 아래의 목표를 가장 잘 맞추는 로봇의 관절 각도를 찾는다(역기구학). 가우스-뉴턴 방법을 프레임마다 10번 반복한다. 이렇게 사람의 동작을 로봇의 동작으로 바꾸는 일을 모션 리타겟팅(motion retargeting)이라고 한다.

- 두 발의 위치: 사람의 발 위치를 다리 길이의 비율(약 0.7)로 줄인 위치.
- 골반, 가슴, 두 발의 방향과, 허벅지, 정강이, 위팔, 아래팔의 방향.
- 로봇의 몸끼리의 간격 1cm. 방향만 맞추면 내린 손이 허벅지와 겹친다.

| 동작 | 길이 | 바닥을 딛고 있는 발이 미끄러진 속도 | 발바닥이 바닥 아래로 내려간 깊이 | 사람과 로봇의 팔다리 방향의 차이 | 관절의 가장 빠른 속도 |
|---|---|---|---|---|---|
| 걷다가 돌아서기(36_02) | 14.0초 | 2.8cm/s | 0.3cm | 2.2도 | 5.5rad/s |
| 팔 벌려 뛰기와 몸통 비틀기(13_29) | 15.0초 | 1.2cm/s | 0.1cm | 3.9도 | 8.0rad/s |
| 살사 춤(61_01) | 37.4초 | 4.8cm/s | 0.5cm | 3.0도 | 8.5rad/s |
| 기준(바꾸기 전에 정함) | | 5cm/s 이하 | 2cm 이하 | 5도 이하 | 20rad/s 이하 |

동작은 카네기멜런 대학의 모션 캡처(mocap.cs.cmu.edu)다. 파일은 저장소에 넣지 않고, 내려받는 스크립트(`fetch_human_motions.sh`)를 두었다.

### 동작을 따라 하도록 학습하기

바꾼 관절 각도를 모터에 그대로 보내면 1.2초 안에 넘어진다. 균형을 잡는 방법은 동작에 들어 있지 않기 때문이다. 그래서 강화학습으로 학습한다. 따라 할 동작(기준 동작)과 가까울수록 보상을 많이 주고, 넘어지면 에피소드를 끝낸다.

- 과제는 MuJoCo Playground 1.1.1의 `G1WholeBodyTracking`(BeyondMimic의 방법)이다. 로봇 4,096대를 GPU에서 동시에 실행하고, 동작마다 학습을 4,000번 반복한다(3억 9천만 스텝, 노트북의 GPU로 약 2시간).
- 정책은 1초에 50번 명령을 낸다. 입력은 기준 동작의 관절 각도와 속도, 몸통의 위치와 방향이 기준 동작과 다른 정도, 자기 관절의 각도와 속도다(숫자 160개). 출력은 관절 29개의 목표 각도다.
- 에피소드는 동작의 무작위 시점에서 시작한다. 자주 넘어지는 구간에서는 더 자주 시작한다.
- 바닥의 마찰과 몸통의 무게중심을 바꾸고, 1\~3초마다 민다.

학습은 MuJoCo Warp에서 하고, 평가는 일반 MuJoCo에서 한다. 물리 엔진이 바뀌어도 동작을 따라 할 수 있는지 함께 확인하려는 것이다.

### 결과

합격 기준은 학습하기 전에 정했다. 바닥의 마찰(0.3\~1.2)과 무게중심을 바꾸고 1\~3초마다 밀면서 에피소드 100개를 실행한다. 95개 이상 끝까지 가고, 몸통에서 본 몸체 14개의 위치가 기준 동작과 평균 6cm 이하로 다르면 통과다.

| 동작 | 관절 각도만 보내면 | 밀면서 끝까지 따라 한 에피소드 | 관절 각도의 차이 | 몸체 위치의 차이 | 판정 |
|---|---|---|---|---|---|
| 걷다가 돌아서기 | 0.6초에 넘어짐 | **100 / 100** | 3.0도 | 2.1cm | 통과 |
| 팔 벌려 뛰기와 몸통 비틀기 | 1.2초에 넘어짐 | **100 / 100** | 4.1도 | 2.5cm | 통과 |
| 살사 춤 | 0.9초에 넘어짐 | 93 / 100 | 5.4도 | 3.1cm | 기준에 못 미침 |

살사 춤은 속도를 바로잡고 다시 학습한 정책의 결과다. 처음에는 춤의 속도가 2배로 잘못되어 있었다(아래의 '살사 춤은 왜 기준에 못 미쳤는가').

![속도를 바로잡기 전의 학습 과정. 왼쪽은 넘어지지 않고 따라 한 시간, 오른쪽은 보상이다. 살사 춤(초록색)만 약 1,000번부터 늘기 시작해서 4,000번에서도 늘고 있다](../results/2026-12-30/g1_follows_a_person/tracking_training.png)

**더 세게 밀기.** 학습할 때는 골반의 속도를 0.5m/s까지만 바꿔서 밀었다. 그보다 세게 한 번 밀고, 3초 뒤에도 서 있는지 확인했다. 세기마다 8개 방향과 동작의 5개 시각에서, 모두 40번 밀었다. 표의 숫자는 서 있던 횟수다.

| 동작 | 0.5m/s | 1.0m/s | 1.5m/s | 2.0m/s | 2.5m/s | 3.0m/s |
|---|---|---|---|---|---|---|
| 걷다가 돌아서기 | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 | 29 / 40 | 16 / 40 |
| 팔 벌려 뛰기와 몸통 비틀기 | 40 / 40 | 39 / 40 | 26 / 40 | 15 / 40 | 4 / 40 | 2 / 40 |
| 살사 춤 | 40 / 40 | 40 / 40 | 40 / 40 | 35 / 40 | 25 / 40 | 15 / 40 |

![미는 세기마다, 3초 뒤에도 서 있는 비율](../results/2026-12-30/g1_follows_a_person/on_another_pc/pushes_of_the_g1.png)

- 학습할 때보다 2배 세게(1m/s) 밀어도, 세 동작 모두 40번 가운데 39번 이상 서 있다.
- 걷다가 돌아서기는 4배(2m/s)로 밀어도 40번 모두 서 있다. 속도를 바로잡은 살사 춤은 1.5m/s까지 40번 모두 서 있고, 2m/s에서는 35번 서 있다.
- 제자리에서 뛰는 동작은 1.5m/s부터 넘어지기 시작한다.
- 살사 춤은 위의 표에서는 기준에 못 미쳤는데 여기서는 잘 버틴다. 이 평가에서는 바닥과 무게중심을 바꾸지 않고, 관측에 잡음도 더하지 않기 때문이다.

### 살사 춤은 왜 기준에 못 미쳤는가

원인은 파일에 적힌 재생 속도였다. 1초에 60프레임으로 찍은 춤에 120프레임이라고 적혀 있어서, 2배 빠른 춤을 학습시켰다. 아래의 순서로 원인을 찾았다.

**1. 학습이 모자랐나.** 학습 곡선이 4,000번에서도 오르고 있어서, 4,000번을 더 학습시켰다(2시간 8분). 보상은 16.7에서 19.0으로 올랐다(마지막 200번의 평균). 그런데 같은 평가에서 끝까지 간 에피소드는 89개에서 85개로 줄었다. 학습이 모자란 것은 원인이 아니었다.

**2. 어떤 에피소드에서 실패하나.** 바닥의 마찰이 작은 에피소드에서 실패했다. 표의 숫자는 끝까지 간 에피소드다.

| 정책 | 바닥의 마찰 계수가 0.45 이하 | 바닥의 마찰 계수가 0.45보다 큼 |
|---|---|---|
| 4,000번 학습 | 5 / 16 | 84 / 84 |
| 8,000번 학습 | 2 / 16 | 83 / 84 |

**3. 춤에 필요한 마찰은 얼마인가.** 무게중심을 수평으로 가속하려면 바닥이 발을 그만큼 수평으로 밀어야 한다. 그 힘은 '마찰 계수 x 위로 받치는 힘'을 넘지 못한다. 그래서 무게중심의 움직임을 보면, 동작을 그대로 따라 하는 데 필요한 마찰 계수를 계산할 수 있다(`analyze_motion_friction.py`). 이 춤은 1.35였다. 걷다가 돌아서기는 0.22, 팔 벌려 뛰기는 0.39다. 마찰 계수가 0.4인 바닥에서는 어떤 정책도 이 춤을 그대로 출 수 없다.

**4. 그러면 사람은 어떻게 췄나.** 사람이 실제로 춘 춤이다. 그래서 로봇의 동작으로 바꾸기 전의 원본에서 사람의 무게중심을 계산했다(`check_recording_frame_rate.py`). 몸을 12개 부분으로 나누고, 부분마다의 위치를 무게에 비례해서 평균 낸 것이다.

| 동작 | 대학의 목록에 적힌 값 | 파일에 적힌 값 | 파일에 적힌 속도일 때 사람에게 필요한 마찰 계수 | 판정 |
|---|---|---|---|---|
| 걷다가 돌아서기(36_02) | 120프레임 | 120프레임 | 0.19 | 맞음 |
| 팔 벌려 뛰기와 몸통 비틀기(13_29) | 120프레임 | 120프레임 | 0.21 | 맞음 |
| 살사 춤(61_01) | 60프레임 | 120프레임 | **1.49** | 2배 빠름 |

마찰 계수 1.49가 필요한 춤은 사람도 출 수 없다(가장 격렬한 운동에도 0.8이면 충분하다고 한다). 파일을 BVH로 바꾼 사람이 모든 파일에 120프레임이라고 적었고, 대학의 목록(mocap.cs.cmu.edu)에는 이 춤이 60프레임으로 적혀 있다. 속도가 2배면 가속도는 4배라서, 필요한 마찰도 그만큼 커진다.

**5. 속도를 바로잡으면 어떻게 되나.** 목록에서 확인한 값을 코드에 적어 파일의 값보다 먼저 쓰게 했다. 그리고 춤을 로봇의 동작으로 다시 바꿔서 처음부터 다시 학습시켰다.

| 살사 춤 | 2배 빠를 때 | 바로잡은 뒤 |
|---|---|---|
| 춤의 길이 | 18.7초 | 37.4초 |
| 사람에게 필요한 마찰 계수(최댓값) | 1.49 | 0.39 |
| 로봇에게 필요한 마찰 계수(최댓값) | 1.35 | 0.56(약 0.1초 동안만. 전체 시간의 99%에서 0.39보다 작다) |
| 학습한 반복 | 4,000번 / 8,000번 | 8,000번 |
| 밀면서 끝까지 따라 한 에피소드 | 89 / 100, 85 / 100 | **93 / 100** |
| 관절 각도의 차이 | 6.7도 | 5.4도 |
| 몸체 위치의 차이 | 4.4cm | 3.1cm |
| 판정(95개 이상, 6cm 이하) | 기준에 못 미침 | 기준에 못 미침 |

영상: [2배 빠른 춤과 속도를 바로잡은 춤](../results/2027-01-01/salsa_right_speed/salsa_wrong_speed_and_right_speed.mp4)

속도를 바로잡자 끝까지 간 에피소드가 89개와 85개에서, 4,000번 학습한 뒤 94개, 8,000번까지 학습한 뒤 93개로 늘었다. 넘어진 에피소드는 없다. 아직 기준(95개)에는 못 미친다. 기준은 바꾸지 않는다.

원본을 확인하는 데에는 몇 초밖에 걸리지 않는다. GPU로 두 번, 모두 4시간 넘게 학습시키기 전에 원본부터 확인했어야 한다. 지금은 로봇의 동작으로 바꾸기 전에 이 확인을 먼저 한다.

### 안 된 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 걷는 동작의 프레임 79%에서, 내린 손이 허벅지와 5mm 넘게 겹쳤다(최대 5.3cm) | 로봇은 사람보다 허벅지와 손이 크다. 팔의 방향만 맞추면 겹친다 | 몸끼리의 간격이 1cm보다 좁아지면 벌리는 조건을 더했다. 겹치는 프레임이 0%가 됐다. 대신 팔다리 방향의 차이가 1.4도에서 2.2도로 늘었다 |
| 바닥을 딛고 있는 발이 바닥 아래로 1.3cm 내려갔다 | T자로 선 자세의 발은 실제로 바닥을 딛고 선 발과 방향이 몇 도 다르다. 그래서 발바닥이 기울어졌다 | 발바닥이 바닥에 다 닿았을 때의 방향을 찾아서, 그때 평평해지도록 돌린다. 그리고 바닥 아래로 내려간 만큼 발의 목표를 올려서 다시 계산한다. 0.3cm가 됐다 |
| 팔을 머리 위로 올릴 때 어깨 관절의 속도가 26.6rad/s까지 커졌다 | 팔이 똑바로 위를 가리키면 답이 되는 어깨 각도가 여러 개다(특이점). 그래서 프레임 사이에서 답이 갑자기 바뀐다 | 이전 프레임의 자세에서 크게 벗어나지 않게 하는 가중치를 0.05에서 0.15로 올렸다. 8.0rad/s가 됐다 |
| 2배 빠른 살사 춤을 두 번, 모두 4시간 넘게 학습시켰다 | 1초에 60프레임으로 찍은 파일에 120프레임이라고 적혀 있었다. 목록과 비교하지 않고 학습량, 바닥, 동작의 순서로 로봇 쪽만 의심했다 | 목록에서 확인한 값을 먼저 쓴다. 로봇의 동작으로 바꾸기 전에, 사람에게 필요한 마찰을 계산해서 속도를 확인한다. 로봇에게 필요한 마찰 계수가 1.35에서 0.56이 됐다 |

남은 것:

- 살사 춤은 속도를 바로잡은 뒤에도 기준(95개)에 못 미친다. 에피소드 100개 가운데 4,000번 학습한 뒤에는 94개, 8,000번까지 학습한 뒤에는 93개다.
- 정책 하나가 동작 하나만 따라 한다. 여러 동작을 정책 하나로 학습하지 않았다.
- 실제 G1에서는 확인하지 않았다.

### 실행 방법

```bash
pip install --no-deps --target outputs/packages_of_the_tracking -r reinforcement_learning/requirements_of_the_tracking.txt
export PYTHONPATH=reinforcement_learning:outputs/packages_of_the_tracking MUJOCO_GL=egl MUJOCO_PLAYGROUND_LOCAL_DIR=$PWD/outputs/models_of_the_playground
bash reinforcement_learning/fetch_human_motions.sh
export SO101_FILE_OF_THE_G1=$(python -c "from mujoco_playground import asset; from mujoco_playground.robots.g1.sim import device; print(asset.get(device.G1_XML_URI).path)")
pytest tests/test_motion_capture_file.py tests/test_footstep_retargeting.py tests/test_retarget_motion_to_g1.py tests/test_extract_tracking_training_log.py tests/test_g1_tracking_policy.py tests/test_g1_tracking_simulation.py tests/test_analyze_motion_friction.py tests/test_required_friction.py tests/test_check_recording_frame_rate.py tests/test_foot_slip.py
python reinforcement_learning/check_recording_frame_rate.py --motions reinforcement_learning/external/human_motions/36_02.bvh
python reinforcement_learning/retarget_motion_to_g1.py --motion reinforcement_learning/external/human_motions/36_02.bvh --robot $SO101_FILE_OF_THE_G1 --output-directory outputs/motions --start-second 0 --end-second 14
python -m mujoco_playground.tasks.whole_body.tracking.csv_to_npz --input_csv=outputs/motions/36_02.csv --output_npz=outputs/motions/36_02.npz --input_fps=50
python reinforcement_learning/analyze_motion_friction.py --motions outputs/motions/36_02.npz --output-directory outputs
python -m mujoco_playground.rl.rsl_rl.train --env=G1WholeBodyTracking --seed=1 --env_overrides='{"trajectory_path": "outputs/motions/36_02.npz"}' --logdir=outputs/training_36_02 --overrides='{"nworld": 4096, "max_iterations": 4000}' > outputs/training_36_02.txt
python reinforcement_learning/g1_tracking_policy.py outputs/training_36_02/model_3999.pt outputs/policies/36_02.npz
python reinforcement_learning/evaluate_tracking_policies.py --motions outputs/motions/36_02.npz --policies outputs/policies/36_02.npz --output-directory outputs --episodes 100 --workers 10
python reinforcement_learning/evaluate_g1_push_recovery.py --motions outputs/motions/36_02.npz --policies outputs/policies/36_02.npz --output-directory outputs
```

## 블록을 집어 상자에 넣기

실제 과제를 사람의 시범 없이 PPO로 학습했다. 정책은 블록의 위치와 방향, 집게의 두 턱이 블록에 닿았는지를 시뮬레이터에서 직접 받는다. 실제 로봇에서는 이런 값을 바로 얻을 수 없으므로 이 정책을 실제 팔에 그대로 쓸 수는 없다. 대신 카메라의 이미지만 보는 정책을 학습시키는 [teacher](#카메라만-보고-블록을-집어-상자에-넣기)로 쓴다.

![위는 블록 위치 1번, 아래는 5번. 왼쪽은 언제나 처음부터 시작해서 학습한 정책, 오른쪽은 에피소드의 절반을 과제의 중간에서 시작해서 학습한 정책이다](../results/2026-12-27/pick_teacher/block_into_the_box_moments.png)

영상: [두 정책을 나란히 보여 주는 영상](../results/2026-12-27/pick_teacher/block_into_the_box.mp4)

### 방법

- 환경 256개를 `mujoco.rollout`으로 CPU에서 동시에 계산한다. 학습 하나는 600만 스텝이고, 학습 3개를 동시에 실행해서 13\~17분이 걸렸다.
- 관측(observation)은 값 38개다: 관절의 각도와 속도, 관절의 목표와 실제 각도의 차이, 집게와 블록의 위치, 블록의 방향, 상자까지의 거리, 두 턱이 블록에 닿았는지.
- 명령(action)은 관절 6개의 목표 각도를 바꾸는 양이다. 1초에 30번 보내고, 한 번에 팔의 관절은 0.05rad, 집게는 0.15rad까지 바꿀 수 있다.
- 보상은 과제의 단계가 진행될수록 커진다: 다가가기 1, 집게 오므리기 1, 쥐기 1, 들기 2, 상자로 옮기기 4, 놓기 3, 성공 15.
- 에피소드의 절반은 과제의 중간 상태(집게가 블록 바로 위에 있는 상태, 블록을 쥔 상태, 든 상태)에서 시작한다. 중간 상태는 역기구학으로 미리 정한 동작(`teleop_eval/so101_hand_follower.py`)으로 만든다. 평가는 언제나 처음부터 시작한다.

### 결과

합격 기준은 측정하기 전에 정했다: 전체 성공률 85% 이상, 블록 위치마다 70% 이상. 85%는 실제 팔에서 모방학습 모델이 20번 가운데 17번 성공한 결과에서 가져왔다. 정책마다 에피소드 300개(위치 5곳에서 60개씩)로 평가하고, 블록은 정해진 위치에서 1cm, 15도 안에서 무작위로 바꿔 놓는다.

| 학습할 때 시작하는 상태 | 시드 | 성공(300개 가운데) | 성공률이 가장 낮은 위치 | 성공까지 걸린 시간(중앙값) | 판정 |
|---|---|---|---|---|---|
| 절반은 과제의 중간에서 시작 | 1 | 280 | 73% | 3.5초 | 통과 |
| 절반은 과제의 중간에서 시작 | 2 | 273 | 60% | 3.1초 | 기준에 못 미침 |
| 절반은 과제의 중간에서 시작 | 3 | 299 | 98% | 2.7초 | 통과 |
| 절반은 과제의 중간에서 시작 | 4 | 298 | 97% | 3.2초 | 통과 |
| 절반은 과제의 중간에서 시작 | 5 | 298 | 97% | 2.8초 | 통과 |
| 언제나 처음부터 시작 | 1 | 0 | 0% | - | 기준에 못 미침 |
| 언제나 처음부터 시작 | 2 | 0 | 0% | - | 기준에 못 미침 |

![학습하는 동안 처음부터 시작한 에피소드 50개의 성공률](../results/2026-12-27/pick_teacher/pick_learning_curves.png)

### 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| 집게를 벌린 채 블록 양쪽에 대고 멈췄다 | 블록 가까이에서 집게를 오므리면 보상을 준다 |
| 블록을 쥔 뒤에도 집게를 더 오므리다가 블록을 밀어냈다 | 두 턱이 블록에 닿으면 오므리기의 보상을 모두 준다 |
| 블록을 들지 않고 팔을 뒤로 접어서, 높이에 주는 보상만 받고 멈췄다 | 높이에 주는 보상은 책상에서 1.5cm까지만 준다 |
| 블록을 든 채 상자 위에서 놓지 않고 멈춰 있었다 | 상자 위에서도 앞 단계의 보상을 계속 주고, 집게를 벌리면 보상을 더 준다 |
| 언제나 처음부터 시작하면 뒤의 단계를 경험하지 못했다 | 에피소드의 절반을 과제의 중간에서 시작한다 |

고치지 못한 것도 있다.

- 시드 2는 위치 1번의 성공률이 60%여서 기준에 못 미쳤다. 실패한 에피소드 4개를 살펴보니, 3개에서는 블록을 놓친 뒤 명령이 0에 가까워져서 팔이 멈췄다.
- 평가할 때 명령에 표준편차 0.3의 잡음을 더하면 시드 1과 2는 좋아지고(280 → 291, 269 → 287), 시드 3, 4, 5는 나빠진다(299 → 292, 295 → 279, 298 → 296). 그래서 잡음을 더하지 않는다. 이 비교는 다른 PC에서 했다. 그래서 잡음이 없을 때의 값이 위의 표와 조금 다르다(시드 2와 4).

성공률이 물리 계산의 시간 간격에 따라 달라지는지도 확인했다(12월 30일). 정책은 그대로 두고 시간 간격만 2분의 1, 4분의 1로 줄여서 에피소드 300개씩 다시 평가했다. 정책 5개 모두 성공률이 거의 그대로이거나 조금 올랐다(가장 많이 내려간 것이 0.7%포인트). 표는 [`results/2026-12-30/on_another_pc/pick_policies_with_finer_physics/`](../results/2026-12-30/on_another_pc/pick_policies_with_finer_physics/)에 있다.

### 실행 방법

```bash
pytest tests/test_so101_pick_environments.py tests/test_ppo.py
export PYTHONPATH=reinforcement_learning:teleop_eval
python reinforcement_learning/train_pick_policy_with_ppo.py --output outputs/pick/middle_seed_3 --seed 3
python reinforcement_learning/train_pick_policy_with_ppo.py --output outputs/pick/start_seed_1 --seed 1 --mid-task-start-fraction 0
MUJOCO_GL=egl python reinforcement_learning/evaluate_pick_policies.py --directory outputs/pick --output-directory outputs/pick_tables
MUJOCO_GL=egl python reinforcement_learning/render_pick_policy_video.py --without-mid-task-starts outputs/pick/start_seed_1 --with-mid-task-starts outputs/pick/middle_seed_3 --table outputs/pick_tables/pick_policies.csv --output outputs/block_into_the_box.mp4
```

남은 것: 블록의 크기와 무게, 마찰은 값 하나로 고정돼 있다. 실제 팔에서는 실행하지 않았다.

## 손가락이 여럿인 손으로 정육면체 돌리기

손바닥 위의 정육면체를 떨어뜨리지 않고 한 방향으로 계속 돌린다. 손 안에서 물체를 움직이는 이런 과제를 영어로 in-hand manipulation이라고 한다. 집게는 물체를 쥐면 그대로 들고 있으면 된다. 손 안에서 돌리려면 손가락을 떼었다가 다시 대는 동작을 반복해야 한다.

손은 두 가지다. LEAP 손은 이 과제의 설정이 공개되어 있어서, 여기에서 만든 과제가 맞는지 비교할 수 있다. ALLEX의 오른손은 손가락이 5개이고 모터가 15개다. 시뮬레이션에서만 실행했다.

![위는 LEAP 손, 아래는 ALLEX의 오른손. 왼쪽은 무작위로 움직이는 손, 오른쪽은 학습한 손](../results/2026-12-31/cube_on_the_hands/moment.png)

영상: [LEAP 손](../results/2026-12-31/cube_on_the_hands/leap/cube_on_the_hand_of_leap.mp4), [ALLEX의 오른손](../results/2026-12-31/cube_on_the_hands/allex/cube_on_the_hand_of_allex.mp4)

### 방법

- 과제의 규칙은 MuJoCo Playground가 공개한 `LeapCubeRotateZAxis`와 같다. 정책은 1초에 20번 관절의 목표 각도를 정한다. 보상은 정육면체가 수직축을 중심으로 실제로 돌아간 각도다. 떨어뜨리면 벌점을 받고 에피소드가 끝난다.
- 물리는 CPU에서 계산한다. 환경 1,024개를 여러 스레드가 나눠서 계산한다(`mujoco.rollout`). PPO는 저장소의 것(`ppo.py`)이다.
- 정책의 입력은 관절 각도, 직전에 보낸 명령, 1초마다 반복되는 주기 신호다. 정육면체의 위치는 입력에 없다. 크리틱은 학습할 때만 쓰므로 정육면체의 위치와 속도도 입력으로 받는다. 이런 방식을 비대칭 액터-크리틱(asymmetric actor-critic)이라고 한다.
- 손끝의 마찰, 정육면체의 무게와 무게중심, 모터의 값을 환경마다 바꾸면서 학습한다. 전체 학습의 처음 20%는 원래 모델의 손으로 학습하고, 60%가 될 때까지 바꾸는 범위를 조금씩 넓힌다.
- 학습할 때는 여러 동작을 시도하려고 명령에 무작위 변화를 넣는다. 그 크기(표준편차)는 0.7에서 0.25까지 줄인다. 계속 크게 두면 무작위 변화가 있어야만 돌리는 정책이 되어서, 무작위 변화를 빼면 덜 돌린다.
- ALLEX의 손에 맞춰 바꾼 것은 세 가지다. 정육면체는 한 변이 5cm다(LEAP 손은 7cm). 모터의 버티는 힘(강성)은 모델에 적힌 값의 10분의 1로 낮춰서 LEAP 손과 비슷하게 했다(4와 2 N·m/rad, LEAP 손은 3). 물리는 5ms 간격으로 계산한다(LEAP 손은 10ms).
- ALLEX의 손은 두 가지 입력으로 학습했다. 하나는 위와 같이 정육면체를 보지 않는다. 다른 하나는 카메라로 알 수 있는 정육면체의 위치와 기울기(잡음을 더한 값)를 더 받는다. 정육면체를 보는 것이 얼마나 도움이 되는지 비교하려는 것이다.

### 결과

합격 기준은 학습하기 전에 정했고, 두 손에 똑같이 적용한다. 25초짜리 에피소드 1,024개에서 떨어뜨린 비율이 10% 이하이고, 돌린 바퀴 수의 중앙값이 2바퀴 이상이면 통과다. 물리 계산의 시간 간격을 절반으로 줄여도 두 기준을 통과해야 한다.

| 손 | 정책의 입력 | 시드 | 원래 모델의 손 | 물리 계산의 시간 간격을 절반으로 | 무게, 마찰, 모터의 값을 바꾼 손 | 판정 |
|---|---|---|---|---|---|---|
| LEAP | 학습하지 않음: 가만히 있는 손 | - | 0.0바퀴, 2.6% | 0.0바퀴, 2.1% | 0.0바퀴, 3.7% | - |
| LEAP | 학습하지 않음: 무작위로 움직이는 손 | - | 0.0바퀴, 12.0% | 0.0바퀴, 10.2% | 0.0바퀴, 12.9% | - |
| LEAP | 관절 각도 | 1 | 5.1바퀴, 0.5% | 5.2바퀴, 0.4% | 4.5바퀴, 0.8% | 통과 |
| LEAP | 관절 각도 | 2 | 3.2바퀴, 1.2% | 3.1바퀴, 0.6% | 2.8바퀴, 4.5% | 통과 |
| LEAP | 관절 각도 | 3 | 2.6바퀴, 1.8% | 2.6바퀴, 0.9% | 2.2바퀴, 3.0% | 통과 |
| ALLEX | 학습하지 않음: 가만히 있는 손 | - | 0.0바퀴, 0.1% | 0.0바퀴, 0.1% | 0.0바퀴, 0.1% | - |
| ALLEX | 학습하지 않음: 무작위로 움직이는 손 | - | 0.1바퀴, 23.9% | 0.1바퀴, 7.8% | 0.1바퀴, 24.1% | - |
| ALLEX | 관절 각도 | 1 | 15.8바퀴, 0.2% | 15.8바퀴, 0.3% | 15.0바퀴, 1.8% | 통과 |
| ALLEX | 관절 각도 | 2 | 14.0바퀴, 0.2% | 13.7바퀴, 0.2% | 13.5바퀴, 2.3% | 통과 |
| ALLEX | 관절 각도 | 3 | 12.4바퀴, 0.4% | 12.4바퀴, 0.3% | 12.4바퀴, 1.6% | 통과 |
| ALLEX | 관절 각도, 카메라로 본 정육면체 | 1 | 22.7바퀴, 0.0% | 23.0바퀴, 0.1% | 20.8바퀴, 4.5% | 통과 |
| ALLEX | 관절 각도, 카메라로 본 정육면체 | 2 | 20.8바퀴, 0.3% | 20.9바퀴, 0.2% | 19.5바퀴, 2.1% | 통과 |
| ALLEX | 관절 각도, 카메라로 본 정육면체 | 3 | 27.5바퀴, 0.6% | 27.5바퀴, 0.1% | 26.0바퀴, 3.3% | 통과 |

칸마다 25초에 돌린 바퀴 수의 중앙값과 떨어뜨린 비율이다. 칸 하나가 에피소드 1,024개의 결과다. 모든 정책의 입력에는 직전에 보낸 명령과 주기 신호도 들어 있다.

- 학습한 정책 9개가 모두 통과했다. 학습하지 않은 손은 정육면체를 돌리지 못한다.
- ALLEX의 손은 정육면체를 보면 더 많이 돌린다. 시드 3개의 중앙값이 14.0바퀴에서 22.7바퀴로 늘어난다.
- 물리 계산의 시간 간격을 절반으로 줄여도 바퀴 수의 차이가 3% 이내다. 학습한 동작이 시뮬레이션의 떨림을 이용한 것이 아니다.
- 에피소드마다 무게, 마찰, 모터의 값을 바꾸면 떨어뜨린 비율이 늘지만 최대 4.5%다.
- 이 숫자로 어느 손이 더 좋다고 말할 수는 없다. 정육면체의 크기가 다르고, 손가락이 움직이는 속도도 다르다. 관절 속도의 95번째 백분위수가 LEAP 손은 1.2rad/s, ALLEX의 손은 최대 8.1rad/s다.

![ALLEX의 오른손. 왼쪽은 학습하는 동안 25초에 돌린 바퀴 수, 가운데는 떨어뜨린 비율, 오른쪽은 학습한 뒤의 평가 결과. 파란색은 정육면체를 보지 않은 것, 주황색은 본 것](../results/2026-12-31/cube_on_the_hands/allex/learning_of_the_hand.png)

### 안 된 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| GPU(MuJoCo Warp)에서는 학습되지 않았다. 33.4M 스텝을 학습하는 데 21,026초가 걸렸고, 그때도 정육면체를 0.35초 만에 떨어뜨렸다 | 볼록한 모양끼리의 접촉을 저장할 메모리가 환경 수천 개를 모두 합쳐서 접촉 48개 분량뿐이었다. 저장하지 못한 접촉은 버려져서 정육면체가 손가락을 통과해 떨어졌다 | 물리를 CPU에서 계산한다 |
| 정육면체의 무게를 0.8배로 바꾸기만 해도 가만히 있는 손이 71%를 떨어뜨렸다 | 무게에서 나오는 상수를 다시 계산하지 않아서 물리 계산이 발산했다 | 값을 바꾼 뒤에 상수를 다시 계산한다(`mj_setConst`). 떨어뜨린 비율이 0%가 됐다 |
| ALLEX의 손이 25초에 2.2바퀴(떨어뜨린 비율 2.3%)로 기준을 통과했지만, 실제로는 0.1바퀴만 돌렸다 | 공개된 과제는 스텝이 끝날 때 센서로 읽은 회전 속도를 보상으로 준다. ALLEX의 손은 정육면체를 빠르게 흔들어서, 센서를 읽는 순간에만 한쪽으로 돌게 했다 | 스텝의 시작과 끝의 자세를 비교해서, 실제로 돌아간 각도로 보상과 바퀴 수를 계산한다. LEAP 손은 두 방법의 숫자가 거의 같았다 |
| 시뮬레이션의 떨림이 ALLEX의 손에 있는 정육면체를 돌렸다. 25초에 4.3바퀴를 돌리는 반복 동작을 찾았는데, 물리 계산의 시간 간격을 10ms에서 5ms로 줄이자 0.01바퀴가 됐다 | 모델에 적힌 버티는 힘(40N·m/rad)이 39g인 정육면체를 다루기에 너무 세서, 실제에는 없는 떨림이 손가락에 생겼다 | 버티는 힘을 10분의 1로 낮추고 간격을 5ms로 줄였다. 간격을 절반으로 줄여도 통과해야 한다는 기준을 더했다. LEAP 손은 간격을 바꿔도 결과가 같았다(10ms에서 2.86바퀴, 2.5ms에서 2.87바퀴) |

### 실행 방법

두 손의 모델은 저장소에 없으므로 먼저 받는다.

```bash
bash reinforcement_learning/fetch_leap_hand_model.sh
bash teleop_eval/fetch_allex_model.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=1
python reinforcement_learning/check_hand_simulation.py --hand allex
python reinforcement_learning/train_cube_rotation_with_ppo.py --hand allex --output <정책 폴더>/by_feel_seed_1 --seed 1
python reinforcement_learning/evaluate_cube_rotation_policies.py --hand allex --policies <정책 폴더>/by_feel_seed_1 --output-directory <결과 폴더>
python reinforcement_learning/measure_finger_joint_speeds.py --motions <결과 폴더>/movements_for_the_video.npz --results-table <결과 폴더>/speed_of_the_joints.csv
python reinforcement_learning/render_cube_rotation_video.py --hand allex --motions <결과 폴더>/movements_for_the_video.npz --results-table <결과 폴더>/hand_policies.csv --policy by_feel_seed_1 --output <영상 파일>
```

남은 것: 실제 손에서는 확인하지 않았다. ALLEX의 모델에는 마찰 계수와 손가락 모터의 최고 속도가 적혀 있지 않다. 마찰 계수는 LEAP 손의 공개된 과제에 있는 값을 썼다. 실제 손가락이 8.1rad/s로 움직일 수 있는지는 확인하지 않았다.

## 손의 과제에서 하나씩 빼기: 무엇이 얼마나 도움이 됐나

두 손이 정육면체를 돌리게 하려고 과제에 네 가지를 넣었다. 네 가지가 모두 필요했는지는 빼고 다시 학습해야 알 수 있다. 하나만 빼고, 스텝 수와 시드를 포함한 나머지는 그대로 두고 다시 학습했다. 이런 실험을 절제 연구(ablation study)라고 한다.

| 뺀 것 | 빼지 않고 학습할 때 | 뺐을 때 |
|---|---|---|
| 커리큘럼 | 마찰, 무게, 모터의 값을 바꾸는 범위를 학습하는 동안 조금씩 넓힌다 | 처음부터 전체 범위에서 바꾼다 |
| 주기 신호(정책의 입력) | 1초마다 반복되는 주기 신호를 정책에게 준다 | 주지 않는다 |
| 떨어뜨렸을 때의 벌점(보상) | 떨어뜨리면 벌점을 주고 에피소드를 끝낸다 | 에피소드만 끝낸다 |
| 실제로 돌아간 각도(보상) | 한 스텝에 실제로 돌아간 각도를 보상으로 준다 | 공개된 과제처럼, 스텝이 끝날 때 센서로 읽은 회전 속도를 보상으로 준다 |

보상을 다르게 계산하면 보상의 합으로는 비교할 수 없다. 그래서 어떤 보상으로 학습했든 실제로 돌아간 바퀴 수와 떨어뜨린 비율로 비교한다. 정책마다 25초짜리 에피소드 1,024개로 평가했다. 합격 기준은 앞과 같다(바퀴 수의 중앙값 2바퀴 이상, 떨어뜨린 비율 10% 이하).

| 손 | 뺀 것 | 통과한 시드 | 저장한 정책이 돌린 바퀴 수 | 저장한 정책이 떨어뜨린 비율의 최댓값 | 학습을 마쳤을 때의 정책이 돌린 바퀴 수 | 그 정책이 떨어뜨린 비율의 최댓값 | 처음으로 기준을 통과한 시점 |
|---|---|---|---|---|---|---|---|
| LEAP | 없음 | 3 / 3 | 3.17 | 4.5% | 2.78 | 7.8% | 2,050만 스텝 |
| LEAP | 커리큘럼 | 3 / 3 | 3.23 | 7.8% | 2.87 | 9.4% | 1,430만 스텝 |
| LEAP | 주기 신호 | 3 / 3 | 3.64 | 10.0% | 3.16 | 14.1% | 2,050만 스텝 |
| LEAP | **떨어뜨렸을 때의 벌점** | 0 / 3 | 0.18 | 11.1% | 2.35 | 31.2% | 통과하지 못함 |
| LEAP | 실제로 돌아간 각도 | 3 / 3 | 5.20 | 1.3% | 4.69 | 0.8% | 820만 스텝 |
| ALLEX | 없음 | 3 / 3 | 13.98 | 2.3% | 13.25 | 7.0% | 410만 스텝 |
| ALLEX | 커리큘럼 | 2 / 2 | 23.56 | 5.2% | 21.18 | 3.9% | 410만 스텝 |
| ALLEX | 주기 신호 | 2 / 2 | 19.42 | 10.5% | 16.32 | 7.0% | 410만 스텝 |
| ALLEX | **떨어뜨렸을 때의 벌점** | 0 / 2 | 0.02 | 0.3% | 14.43 | 21.1% | 통과하지 못함 |
| ALLEX | 실제로 돌아간 각도 | 2 / 2 | 10.62 | 10.8% | 10.70 | 12.5% | 2,250만 스텝 |

![하나씩 뺐을 때의 바퀴 수, 떨어뜨린 비율, 학습하는 동안의 곡선](../results/2027-01-01/parts_of_the_hand_task/comparison/parts_of_the_hand_task.png)

표를 읽을 때 알아야 할 것이 두 가지 있다.

- 통과했는지는 원래 모델의 손과, 물리 계산의 시간 간격을 절반으로 줄인 손에서 판정한다. '떨어뜨린 비율의 최댓값'에는 무게, 마찰, 모터의 값을 바꾼 손의 결과도 들어 있다. 그래서 10%가 넘는데도 통과한 행이 있다(ALLEX에서 주기 신호를 뺀 것 10.5%, 실제로 돌아간 각도를 뺀 것 10.8%).
- 학습 프로그램은 마지막 정책이 아니라, 떨어뜨린 비율이 기준 이하인 정책 가운데 가장 많이 돌린 것을 저장한다. 그래서 저장한 정책과 학습을 마쳤을 때의 정책을 따로 적었다. 학습을 마쳤을 때의 숫자는 명령에 무작위 변화를 넣지 않고 평가한 마지막 값이다.

알게 된 것은 다음과 같다.

- **꼭 필요했던 것은 떨어뜨렸을 때의 벌점 하나다.** 벌점을 빼도 손은 정육면체를 돌린다. 학습을 마쳤을 때의 정책은 LEAP 손이 2.35바퀴, ALLEX의 손이 14.43바퀴를 돌렸다. 그런데 LEAP 손은 31.2%까지, ALLEX의 손은 21.1%까지 떨어뜨렸다. 학습하는 동안 두 기준을 함께 통과한 적이 한 번도 없어서 시드 5개가 모두 기준에 못 미쳤다. 저장한 정책의 0.18바퀴와 0.02바퀴는 아직 돌리지 못하던 학습 초반(200만\~820만 스텝)의 것이다.
- **커리큘럼은 없어도 됐다.** 처음부터 전체 범위에서 바꿔도 시드 5개가 모두 통과했다. 처음으로 기준을 통과한 시점은 LEAP 손이 2,050만 스텝에서 1,430만 스텝으로 빨라졌고, ALLEX의 손이 돌린 바퀴 수는 13.98에서 23.56으로 늘었다.
- **주기 신호도 없어도 됐다.** 시드 5개가 모두 통과했고 더 많이 돌렸다(LEAP 3.17 → 3.64바퀴, ALLEX 13.98 → 19.42바퀴). 대신 떨어뜨린 비율의 최댓값이 커졌다(LEAP 4.5% → 10.0%, ALLEX 2.3% → 10.5%).
- **실제로 돌아간 각도를 보상으로 주는 효과는 손마다 달랐다.** 공개된 과제처럼 센서로 읽은 회전 속도를 보상으로 주면, LEAP 손은 더 많이 돌리고 더 일찍 통과했다(3.17 → 5.20바퀴, 2,050만 → 820만 스텝). ALLEX의 손은 덜 돌리고 더 늦게 통과했다(13.98 → 10.62바퀴, 410만 → 2,250만 스텝).
- 과제에 넣은 네 가지 가운데 하나만 꼭 필요했다. 네 가지를 한꺼번에 넣고 통과하는지만 확인했을 때는 알 수 없던 것이다.

### 안 된 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 표만 보면, 벌점을 뺀 손이 정육면체를 거의 돌리지 못한 것(0.18바퀴, 0.02바퀴)처럼 보였다. 같은 정책의 학습 곡선은 2바퀴와 14바퀴까지 올라가 있었다 | 표의 숫자는 저장한 정책의 것이다. 벌점이 없으면 학습이 진행될수록 떨어뜨린 비율이 기준을 넘어서, 학습 초반의 정책이 저장됐다 | `compare_cube_rotation_ablations.py`가 학습을 마쳤을 때의 정책의 바퀴 수와 떨어뜨린 비율을 학습 기록에서 읽어서 따로 적는다. 둘을 구분하는 테스트를 더했다 |
| ALLEX의 손은 시드 2개로만 학습했다(LEAP 손은 3개) | 학습하기 전에 그렇게 정했다. 학습은 모두 20번이다 | 고치지 않았다. 표에 시드의 수를 적었다 |

### 실행 방법

```bash
pytest tests/test_compare_cube_rotation_ablations.py tests/test_cube_rotation.py
for option in "--nominal-hand-fraction 0 --full-randomization-fraction 0" --without-phase --without-drop-penalty --use-angular-velocity-reward; do
  python reinforcement_learning/train_cube_rotation_with_ppo.py --hand leap --seed 1 --steps 30000000 --output "outputs/leap/policies/<뺀 것>_seed_1" $option
done
python reinforcement_learning/evaluate_cube_rotation_policies.py --hand leap --policies outputs/leap/policies/* --output-directory outputs/leap
python reinforcement_learning/compare_cube_rotation_ablations.py --baseline <빼지 않고 학습한 결과의 폴더> --ablations outputs --output outputs/comparison
```

`<뺀 것>`은 표와 그림을 만드는 코드가 읽는 이름이다: `no_curriculum`, `no_beat`(주기 신호), `no_penalty`(벌점), `read_speed`(센서로 읽은 회전 속도). 결과와 기록은 `results/2027-01-01/parts_of_the_hand_task/`에 있다.

## 카메라만 보고 블록을 집어 상자에 넣기

위의 정책은 시뮬레이터에서만 알 수 있는 값(블록의 위치와 방향, 접촉)을 입력으로 받는다. 이런 값을 특권 정보(privileged information)라고 한다. 실제 로봇에서는 얻을 수 없으므로, 그 정책을 teacher로 삼아 카메라의 이미지와 관절의 값만 받는 student 정책을 학습시켰다. 이렇게 teacher가 내는 명령을 student가 따라 내도록 학습시키는 방법을 정책 증류(policy distillation)라고 한다.

![위는 블록 위치 1번, 아래는 3번. 왼쪽은 카메라의 이미지를 받는 student, 오른쪽은 같은 student의 카메라를 가린 경우다](../results/2026-12-29/pick_student/student_with_and_without_its_cameras_moments.png)

영상: [카메라를 가리지 않았을 때와 가렸을 때](../results/2026-12-29/pick_student/student_with_and_without_its_cameras.mp4)

### 방법

- student의 입력은 위쪽 카메라의 이미지(96×96), 손목 카메라의 이미지(64×64), 그리고 관절의 각도, 속도, 목표와의 차이(18개)다. 명령과 제어 주기는 teacher와 같다.
- 이미지에서 팔은 충돌 계산용 도형을 노란색으로 그린다. 겉모양의 메시로 그리면 CPU에서 11배쯤 느리다(카메라 2대의 이미지를 한 번 그리는 데 45ms와 4ms). 그림자는 그리지 않는다.
- 학습 방법은 DAgger다. 1라운드에서는 teacher가 팔을 움직이고(에피소드 300개, 명령에 잡음을 더한다), 2라운드부터는 student가 움직인다(라운드마다 150개). 이때 teacher는 같은 상태에서 자기가 낼 명령을 정답으로 기록한다. student는 자기가 만든 상태에서 정답을 학습하므로, 실수한 뒤에 바로잡는 방법도 학습한다. 2\~4라운드에는 teacher가 가끔(50%, 25%, 10%) 대신 움직인다.
- 6라운드 동안 모은 데이터는 student마다 5만 5천\~6만 스텝이다. student 하나를 학습시키는 데 152\~252초가 걸렸다(RTX 5070 Laptop GPU, CPU 코어 12개).

### 결과

합격 기준은 측정하기 전에 정했다: 성공률이 teacher보다 10%포인트 넘게 낮지 않을 것. teacher(위의 시드 3)와 student를 모두 같은 에피소드 300개로 평가했다.

| 입력 | 시드 | 성공(300개 가운데) | 성공률이 가장 낮은 위치 | 판정 |
|---|---|---|---|---|
| 특권 정보(teacher) | 3 | 299 | 98% | - |
| 카메라 2대 | 1 | 298 | 98% | 통과 |
| 카메라 2대 | 2 | 296 | 93% | 통과 |
| 카메라 2대 | 3 | 296 | 97% | 통과 |
| 손목 카메라만 | 1 | 296 | 95% | 통과 |
| 손목 카메라만 | 2 | 298 | 98% | 통과 |
| 위쪽 카메라만 | 1 | 288 | 90% | 통과 |
| 위쪽 카메라만 | 2 | 280 | 80% | 통과 |

- 카메라를 가리면(이미지가 모두 검은색) student 7개 모두 에피소드 50개에서 한 번도 성공하지 못했다. 관절의 값만 보고 외운 동작을 하는 것이 아니라는 뜻이다.
- 손목 카메라만 써도 카메라 2대를 쓸 때와 성공률이 비슷하다. 위쪽 카메라만 쓰면 조금 낮다. 시드가 2개나 3개뿐이어서, 차이가 얼마나 되는지는 말할 수 없다.
- 카메라 2대나 손목 카메라를 쓰는 student는 1라운드(teacher가 움직인 데이터만 학습)를 마친 뒤에 이미 50개 가운데 48\~50개를 성공했다. 그 뒤의 5라운드가 도움이 된 것은 위쪽 카메라만 쓰는 student 2개다(34개에서 48개, 46개에서 48개로 늘었다).

![왼쪽은 에피소드 300개로 평가한 성공률, 오른쪽은 라운드마다 에피소드 50개로 평가한 성공률](../results/2026-12-29/pick_student/students.png)

### 안 된 것

- 위쪽 카메라만 쓰는 student의 실패는 대부분 블록을 쥐지 못했거나, 쥐었지만 들지 못한 것이다(시드 1은 실패 12번 가운데 11번, 시드 2는 20번 가운데 17번). 시드 2는 위치 2번의 성공률이 80%다. 고치지 않았다.
- 렌더링한 이미지가 단순해서 실제 카메라의 이미지와 다르다. 그래서 실제 팔에는 이 정책을 그대로 쓸 수 없다. 색, 조명, 카메라의 위치를 무작위로 바꾸면서 학습시키는 일이 남았다.

### 실행 방법

```bash
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
pytest tests/test_pick_student.py
python reinforcement_learning/train_pick_student.py --teacher results/2026-12-27/pick_teacher/policies/middle_seed_3 --output outputs/students/both_seed_1 --cameras both --seed 1 --workers 10
python reinforcement_learning/evaluate_pick_students.py --teacher results/2026-12-27/pick_teacher/policies/middle_seed_3 --directory outputs/students --output-directory outputs/student_tables --workers 10
python reinforcement_learning/render_student_video.py --teacher results/2026-12-27/pick_teacher/policies/middle_seed_3 --student outputs/students/both_seed_1 --table outputs/student_tables/students.csv --output outputs/student_with_and_without_its_cameras.mp4
```

`--workers`는 데이터를 모으는 프로세스의 수다. 신경망의 학습은 GPU가 있으면 GPU에서 한다.

## 실제 팔의 모터에 맞춰 다시 학습하기

시뮬레이션에서 학습한 정책을 실제 팔에 쓰려면(Sim2Real), 같은 명령을 받았을 때 시뮬레이션의 팔과 실제 팔이 비슷하게 움직여야 한다. 지금까지 쓴 시뮬레이션의 팔은 그렇지 않다. 로봇 모델에 적힌 모터의 버티는 힘이 실제 모터보다 훨씬 강하다. 그래서 실제 팔의 기록에서 모터의 값을 찾아 시뮬레이션에 적용하고(시스템 식별, System ID), 그 팔로 블록 집어 넣기를 다시 학습했다. 실제 로봇에서 얻은 값으로 시뮬레이션을 만드는 일이라서 Real2Sim이라고도 한다. 학습할 때 모터의 값을 조금씩 바꾸는 것(도메인 랜덤화, domain randomization)이 도움이 되는지도 비교했다.

기록은 실제 팔에서 얻은 것이지만, 학습과 평가는 모두 시뮬레이션에서 했다.

![초록은 실제 팔의 기록, 노랑은 같은 명령을 받은 시뮬레이션의 팔이다. 왼쪽은 로봇 모델의 모터 값이라서 두 팔의 손끝이 3.0cm 떨어져 있고, 오른쪽은 기록에서 찾은 모터 값이라서 0.3cm 안에서 겹친다](../results/2026-12-29/real_motors/real_arm_and_two_simulations_moment.png)

영상: [실제 팔의 기록과 두 시뮬레이션을 겹쳐 보여 주는 영상](../results/2026-12-29/real_motors/real_arm_and_two_simulations.mp4), [이전 정책과 다시 학습한 정책을 나란히 보여 주는 영상](../results/2026-12-29/real_motors/the_same_policy_on_two_arms.mp4)

### 모터의 값 찾기

- 기록은 2026-12-12에 사람이 팔을 조종한 시범 49개(15분)다. 팔이 받은 명령과 그 시점에 측정한 각도가 1초에 30번씩 들어 있다. 이 기록을 그대로 썼고, 팔을 새로 움직이지는 않았다.
- 시뮬레이션의 팔을 기록의 첫 각도에 놓고, 기록된 명령을 차례로 준다. 그 결과로 나온 각도가 실제 각도와 가장 가까워지는 모터의 값을 찾는다(레벤버그-마쿼트 방법).
- 시범을 번갈아 두 그룹으로 나눠서, 25개로 값을 찾고 나머지 24개로 확인한다.
- 합격 기준은 측정하기 전에 정했다: 확인용 시범에서 각도 오차가 로봇 모델을 그대로 쓸 때의 절반 이하이고, 손끝의 위치 오차가 1.0cm 이하일 것. 둘 다 통과했다.

오차는 확인용 시범에서 계산한 RMS(제곱 평균의 제곱근)다. 버티는 힘(강성, stiffness)은 관절이 목표에서 벗어난 만큼 되돌리는 힘의 세기다.

| 모터의 값 | 버티는 힘(Nm/rad) | 각도 오차 | 손끝의 위치 오차 |
|---|---|---|---|
| 지금까지 쓴 로봇 모델(MuJoCo Menagerie) | 998 | 2.46도 | 1.78cm |
| 제작사가 먼저 공개한 로봇 모델 | 17.8 | 1.82도 | 1.03cm |
| Isaac Lab의 로봇 모델 | 14.7\~54.9 | 1.40도 | 1.05cm |
| MuJoCo Playground의 로봇 모델 | 218\~265 | 1.03도 | 1.36cm |
| **기록에서 찾은 값** | **15.9** | **0.36도** | **0.34cm** |

MuJoCo Playground의 행은 나중에 다른 PC에서 측정해 추가했다. 나머지 행은 두 PC에서 소수 넷째 자리까지 같다.

![왼쪽은 모터의 값마다의 각도 오차, 오른쪽은 버티는 힘을 고정하고 나머지 값을 찾았을 때의 오차다. 버티는 힘이 16 근처일 때 오차가 가장 작다](../results/2026-12-29/real_motors/on_another_pc/errors_and_stiffness.png)

- 로봇 모델의 998은 측정한 값이 아니라 계산한 값이다. 로봇 모델이 출처로 적은 [계산식](https://github.com/Gregory119/RBE501-RL-arm-project/blob/main/gymnasium_env/calc_actuator_model.py)에 P 이득(gain) 16을 넣으면 그 값이 그대로 나온다. 그 계산에서는 코일의 저항을 1Ω으로 가정하고, P 이득 16을 '1도 벗어나면 16V'로 해석한다. 저항만 바로잡으면(12V ÷ 2.7A = 4.4Ω) 225가 되지만, 오차는 2.48도로 줄지 않는다.
- 찾은 값을 쓰지 않고 따로 계산해도 비슷한 값이 나온다. 팔이 멈춰 있던 34번의 구간에서 팔꿈치는 평균 0.43Nm의 힘을 받으면서 1.5도 처져 있었다. 나누면 16.4Nm/rad다. 어깨는 24.2, 손목은 6.6으로 관절마다 다르다. 멈춘 관절에는 마찰도 작용하므로 이 계산은 대략적인 값이다.
- 정책이 목표 각도를 옮길 수 있는 최고 속도는 1초에 86도다. 기록에는 그보다 빠른 움직임도 들어 있다(어깨와 팔꿈치는 1초에 195도가 넘는다).

### 네 가지 조건으로 학습하기

정책마다 600만 스텝을 학습했다. 표의 '무작위로 바꾸면서'는 에피소드마다, 관절마다, 값마다 모터의 값을 2분의 1배에서 2배 사이에서 무작위로 고르고, 지연을 0\~26.7ms에서 무작위로 고른다는 뜻이다. 평가는 팔 3가지에서 정책마다 에피소드 300개(블록 위치 5곳에서 60개씩)로 했다.

- 로봇 모델의 팔: 지금까지 학습과 평가에 쓴 팔이다.
- 기록에 맞춘 팔: 모터의 값을 실제 팔의 기록에서 찾은 팔이다. 학습할 때 쓴 값과 평가할 때 쓴 값은, 기록을 반으로 나눠서 서로 다른 쪽에서 찾았다.
- 에피소드마다 값이 다른 팔: 기록에서 찾은 값을 에피소드마다 1.5배 안에서 무작위로 바꾼 팔이다. 실제 팔의 값을 정확히 알 수 없으므로, 값이 조금 달라도 되는지 확인하려고 넣었다.

합격 기준은 학습을 시작하기 전에 정했다. 기록에 맞춘 팔에서 전체 성공률이 85% 이상이고 블록 위치마다 70% 이상이면, 그 정책은 통과다. 정책의 절반보다 많이 통과하면 그 조건으로 학습하는 방법이 성공한 것으로 본다.

| 학습한 팔 | 로봇 모델의 팔 | 기록에 맞춘 팔 | 에피소드마다 값이 다른 팔 | 통과한 정책 |
|---|---|---|---|---|
| 로봇 모델 | 96.5% | 6.3% | 10.8% | 0 / 5 |
| 로봇 모델, 무작위로 바꾸면서(도메인 랜덤화만) | 93.7% | 8.0% | 16.2% | 0 / 3 |
| 기록에 맞춘 팔(System ID만) | 39.0% | 96.4% | 75.7% | 3 / 3 |
| **기록에 맞춘 팔, 무작위로 바꾸면서(둘 다)** | 38.4% | **97.3%** | **94.8%** | 3 / 3 |

![막대는 평균, 점은 정책 하나하나의 값, 점선은 기준 85%다](../results/2026-12-29/real_motors/policies_on_three_arms.png)

![위는 같은 정책을 두 팔에서 실행한 것, 아래는 기록에 맞춘 팔에서 이전 정책과 다시 학습한 정책을 실행한 것](../results/2026-12-29/real_motors/the_same_policy_on_two_arms_moments.png)

- 로봇 모델의 팔로 학습한 정책은 기록에 맞춘 팔에서 에피소드 1,500개 가운데 973개는 블록을 쥐지 못했고, 348개는 쥐었지만 들지 못했다.
- 모터의 값을 실제 팔에 맞추지 않고 무작위로 바꾸기만 해서는 성공률이 오르지 않는다. 998을 2분의 1배에서 2배로 바꾸면 499\~1,996이고, 실제에 가까운 16은 그 범위에 들어 있지 않다.
- 값을 맞춘 뒤에 무작위로 바꾸면서 학습하면, 값이 조금 다른 팔에서도 성공률이 높다(75.7% → 94.8%). 시드마다 보면 바꾸지 않은 쪽은 67.0%, 84.7%, 75.3%이고, 바꾸면서 학습한 쪽은 89.7%, 98.3%, 96.3%로 범위가 겹치지 않는다.

### 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| 멈춰 있어야 할 관절이 조금씩 움직였다. MuJoCo는 마찰을, 조금은 미끄러지는 제약으로 계산하기 때문이다 | 마찰 제약의 설정값을 바꿔서 미끄러지는 양을 줄였다 |
| 에피소드마다 모터의 값이 다르면 환경마다 모델이 하나씩 있어야 한다. 모델 하나가 63MB이므로 환경이 256개면 16GB가 필요하다 | 모델에서 화면 표시에만 쓰는 메시를 빼서 2MB로 줄였다. 물리 계산의 결과는 같다 |

값을 정할 수 없었거나, 남은 일은 다음과 같다.

- 명령이 모터에 도착하기까지의 지연은 이 기록으로 정할 수 없었다. 지연을 0\~26.7ms로 바꿔도 오차의 차이가 0.0013도로, 각도 센서의 반올림 오차(0.025도)보다 작다. 그래서 그 범위의 중간값(13.3ms)을 썼다.
- 모든 값을 관절마다 따로 찾으면 오차는 0.35도로 비슷한데, 손목을 돌리는 관절(wrist\_roll)에서만 버티는 힘이 73으로 나온다(나머지는 15.2\~19.0). 관절 6개의 모터가 모두 같은 제품이므로 이 결과는 쓰지 않았다.
- 집게의 모터 값은 따로 찾지 않고 팔의 값을 썼다. 블록과 책상의 마찰도 실제에 맞추지 않았다.
- 다시 학습한 정책을 실제 팔에서는 실행하지 않았다.

### 실행 방법

```bash
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
pytest tests/test_so101_motors.py tests/test_identify_so101_motors.py tests/test_policies_on_three_arms.py
python reinforcement_learning/identify_so101_motors.py --output-directory outputs/motors
python reinforcement_learning/render_replay_video.py --motors outputs/motors/motors_of_the_real_arm.json --table outputs/motors/errors_of_the_replays.csv --output outputs/real_arm_and_two_simulations.mp4
python reinforcement_learning/train_pick_policy_with_ppo.py --output outputs/policies/records_shaken_seed_1 --seed 1 --motors outputs/motors/motors_of_the_real_arm.json --motor-spread 2.0
python reinforcement_learning/evaluate_pick_policies_on_three_arms.py --policies results/2026-12-27/pick_teacher/policies/middle_seed_* outputs/policies/* --motors outputs/motors/motors_of_the_real_arm_from_the_other_half.json --output-directory outputs --workers 10
python reinforcement_learning/render_pick_policies_on_two_arms_video.py --before results/2026-12-27/pick_teacher/policies/middle_seed_3 --after outputs/policies/* --motors outputs/motors/motors_of_the_real_arm_from_the_other_half.json --table outputs/policies_on_three_arms.csv --output outputs/the_same_policy_on_two_arms.mp4
```

`--motors`를 주지 않으면 로봇 모델의 모터 값을 쓰고, `--motor-spread`를 주지 않으면 값을 바꾸지 않는다. 기록은 [`results/2026-12-12/joint_records/`](../results/2026-12-12/joint_records)에 있다.

## 실제 팔에서 실행할 정책 준비하기

실제 팔에서 처음 실행할 정책은 팔 뻗기다. 블록도 카메라도 필요 없고 관절의 각도만 입력으로 받기 때문이다. 실행하기 전에 두 가지를 했다. 앞 절에서 찾은 모터 값을 적용한 팔(기록에 맞춘 팔)에서 팔 뻗기를 다시 학습했고, 정책을 PyTorch 없이 실행할 수 있는 파일(ONNX)로 변환했다.

실제 팔에서는 아직 실행하지 않았다. 아래의 결과는 모두 시뮬레이션이다.

![두 화면의 팔은 같다. 왼쪽은 로봇 모델의 팔로 학습한 이전 정책이라서 목표에서 2.9cm 떨어진 곳에 멈췄고, 오른쪽은 기록에 맞춘 팔에서 다시 학습한 정책이라서 목표에서 0.2cm 안에 도착했다](../results/2026-12-30/reach_on_the_real_motors/before_and_after_on_the_same_arm_moment.png)

영상: [같은 팔에서 이전 정책과 다시 학습한 정책을 비교하는 영상](../results/2026-12-30/reach_on_the_real_motors/before_and_after_on_the_same_arm.mp4)

### 팔 뻗기를 기록에 맞춘 팔에서 다시 학습하기

네 가지 조건을 비교했다. 정책은 조건마다 5개이고, 앞 절과 같은 팔 3가지에서 정책마다 목표 300개로 평가했다. 학습하는 스텝(100만), 보상, 신경망은 이전 정책(2026-12-25, 할인율 0.9)과 같다.

- 로봇 모델: 이전 정책이다. 새로 학습하지 않았다.
- 기록에 맞춘 팔: 기록에서 찾은 모터 값을 적용한 팔에서 학습한다.
- 기록에 맞춘 팔, 무작위로 바꾸면서: 에피소드마다 모터의 값을 2분의 1배에서 2배 사이에서, 지연을 0\~26.7ms에서 무작위로 고른다.
- 기록에 맞춘 팔, 무작위로 바꾸면서, 실제 팔과 같은 관측: 위의 조건에 센서의 한계를 추가한다. 각도는 센서가 구분할 수 있는 가장 작은 단위(한 바퀴의 4,096분의 1, 0.088도)로 반올림하고, 속도는 직전에 읽은 각도와의 차이로 계산하고, 손끝의 위치는 읽은 각도로 계산한다. 실제 팔에서는 이 값들만 얻을 수 있다.

합격 기준은 학습을 시작하기 전에 정했다. 기록에 맞춘 팔에서, 목표의 95% 이상이 마지막에 오차 1.5cm 이하이면 그 정책은 통과다.

| 학습한 팔 | 로봇 모델의 팔 | 기록에 맞춘 팔 | 에피소드마다 값이 다른 팔 | 기록에 맞춘 팔에서의 마지막 오차 | 통과한 정책 |
|---|---|---|---|---|---|
| 로봇 모델 | 99.2% | 64.2% | 61.6% | 1.69cm | 0 / 5 |
| 기록에 맞춘 팔 | 94.5% | 99.2% | 99.1% | 0.23cm | 5 / 5 |
| 기록에 맞춘 팔, 무작위로 바꾸면서 | 91.6% | 99.2% | 99.2% | 0.25cm | 5 / 5 |
| **기록에 맞춘 팔, 무작위로 바꾸면서, 실제 팔과 같은 관측** | 95.6% | **98.9%** | **98.9%** | 0.26cm | 5 / 5 |

![막대는 평균, 점은 정책 하나하나의 값, 점선은 기준 95%다](../results/2026-12-30/reach_on_the_real_motors/reach_policies_on_three_arms.png)

- 이전 정책은 기록에 맞춘 팔에서 목표에 도착하지 못하고 그 앞에서 멈춘다. 성공률이 시드마다 30.7%에서 93.7%까지 크게 다르다.
- 실제 팔에서 얻을 수 있는 관측만 써도 성공률이 거의 같다(99.2%와 98.9%). 실제 팔에서는 이 정책을 실행한다.
- 반대 방향으로도 정책을 그대로 쓸 수 없다. 기록에 맞춘 팔에서 학습한 정책을 로봇 모델의 팔에서 실행하면, 대부분 목표에 도착하지만 팔이 떤다. 정책 15개 모두, 목표 300개 가운데 249개 이상에서 마지막 1초에 관절이 1rad/s보다 빨리 움직였다. 기록에 맞춘 팔에서는 많아야 2개다.

### ONNX로 변환하기

실제 팔을 움직이는 보드(Jetson)에는 학습에 쓴 PyTorch를 설치하지 않는다. 정책을 ONNX로 변환하면 가벼운 실행 프로그램(ONNX Runtime)만으로 실행할 수 있다. 변환한 뒤에 원래 정책과 같은지 세 가지를 확인한다. 팔 뻗기 정책 5개(위의 표에서 굵은 글씨의 행), 블록 집어 넣기 정책 3개(`records_shaken_`), 카메라의 이미지를 받는 student 3개(`both_`)가 모두 통과했다.

| 확인하는 것 | 기준 | 팔 뻗기 | 블록 집어 넣기 | student |
|---|---|---|---|---|
| 같은 관측을 넣었을 때 명령의 최대 차이 | 0.0001 이하 | 0.0000005 | 0.0000021 | 0.0000010 |
| 같은 에피소드 300개에서 성공한 수의 차이 | 우연히 달라질 수 있는 범위 안 | 0 | 1\~14(기준 23\~24) | 1\~5(기준 5\~6) |
| 명령 하나를 계산하는 시간(99번째 백분위수) | 3.3ms 이하 | 0.017ms | 0.024ms | 1.0ms |

- 비교한 관측은 팔 뻗기와 블록 집어 넣기에서 2,000개, student에서 300개다. 3.3ms는 제어 주기(33.3ms)의 10분의 1이다.
- 블록 집어 넣기에서는 성공한 수가 조금 다르다. 물체와 접촉하는 과제에서는 소수 여섯째 자리의 차이로도 에피소드의 결과가 달라질 수 있기 때문이다. 이 정책 3개는 로봇 모델의 팔에서 실행했다.
- 시간은 데스크톱의 CPU에서 스레드 하나로 측정했다. Jetson에서는 같은 프로그램(`check_onnx_policies.py`)으로 다시 측정한다. 이 프로그램은 numpy와 ONNX Runtime만 쓴다.

### 안 된 것과 고친 것

| 안 된 것 | 고친 것 |
|---|---|
| ONNX 파일에, 변환한 PC의 폴더 이름이 남았다. PyTorch가 연산마다 소스 파일의 경로를 적기 때문이다 | 변환한 뒤에 그 기록을 지운다. 계산 결과는 바뀌지 않는다 |

남은 일은 다음과 같다.

- 팔이 책상에 닿는 목표가 남아 있다. 기록에 맞춘 팔에서 목표 1,500개 가운데 이전 정책은 177개, 다시 학습한 정책은 조건마다 27\~35개다. 책상에 가까운 낮은 목표에서 닿는다(닿은 목표의 높이는 중앙값이 3cm이고, 전체 목표는 11cm다). 책상에 닿으면 벌점을 주는 항이 보상에 없기 때문이다. 실제 팔에서 실행하기 전에 정책과 모터 사이에 안전 장치를 넣어야 한다.
- 블록 집어 넣기와 달리, 모터의 값을 무작위로 바꾸면서 학습한 효과를 확인하지 못했다(에피소드마다 값이 다른 팔에서 99.1%와 99.2%). 접촉이 없는 쉬운 과제여서, 값을 바꾸지 않고 학습해도 이미 기준을 넘는다. 실제 팔의 값을 정확히 알 수 없고 성공률이 낮아지지도 않으므로, 무작위로 바꾸면서 학습한 정책을 쓴다.
- 실제 팔에서는 실행하지 않았다.

### 실행 방법

```bash
pip install -e ".[rl,dev]" -r reinforcement_learning/requirements_of_the_onnx.txt
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
motors=results/2026-12-29/real_motors/motors
pytest tests/test_reach_with_real_motors.py tests/test_policies_in_onnx.py
python reinforcement_learning/train_reach_policy_with_ppo.py --output outputs/reach/seed_1 --steps 1000000 --seed 1 --setting discount=0.9 --motors $motors/motors_of_the_real_arm.json --motor-spread 2.0 --task is_joint_measurement_realistic=true
python reinforcement_learning/evaluate_reach_policies_on_three_arms.py --policies outputs/reach/seed_1 --motors $motors/motors_of_the_real_arm_from_the_other_half.json --output-directory outputs --workers 10
python reinforcement_learning/export_policies_to_onnx.py --reach outputs/reach/seed_1/policy.pt --output-directory outputs/onnx
python reinforcement_learning/check_onnx_policies.py --directory outputs/onnx --table outputs/onnx/onnx_policies.csv
```

## 정책을 팔에서 실행하는 코드와 안전 장치

학습한 정책은 학습 환경 안에서만 실행할 수 있다. 실제 팔에서 실행하려고 두 가지를 만들었다.

- **정책을 실행하는 코드**(`run_reach_policy_on_arm.py`): 1초에 30번, 팔에서 각도를 읽고, 관측을 만들고, 정책(ONNX)에 넣고, 정책이 낸 목표를 팔에 보낸다. 실제 팔과 시뮬레이션의 팔을 모두 같은 함수 2개(`get_observation`, `send_action`)로 움직인다. 그래서 시뮬레이션에서 확인한 코드를 실제 팔에서 그대로 실행할 수 있다.
- **안전 장치**(`arm_guard.py`): 정책과 팔 사이에서, 보내도 되는 목표인지 스텝마다 확인한다. 그 결과에 따라 목표를 그대로 보내거나, 고쳐서 보내거나, 팔을 그 위치에 멈춘다.

실제 팔에서는 아직 실행하지 않았다. 고장은 시뮬레이션에서 만들었다. 관절이 막히거나 모터의 힘이 빠지는 고장은 위험해서 실제 팔에서 일부러 만들 수 없기 때문이다.

![손목 굽힘 관절이 막힌 장면. 안전 장치가 없는 왼쪽 팔은 막힌 관절을 2.9N·m로 계속 밀고, 안전 장치가 있는 오른쪽 팔은 멈춰서 0.1N·m다](../results/2026-12-30/guard_of_the_arm/the_arm_with_and_without_the_guard_moment.png)

영상: [안전 장치가 없는 팔과 있는 팔](../results/2026-12-30/guard_of_the_arm/the_arm_with_and_without_the_guard.mp4)

### 안전 장치가 확인하는 것

| 확인하는 것 | 하는 일 |
|---|---|
| 읽은 각도가 정상인가: 숫자인가, 관절이 움직일 수 있는 범위 안인가, 한 스텝에 움직일 수 있는 만큼만 바뀌었는가 | 직전의 목표를 유지한다. 비정상이 다섯 스텝 이어지면 멈춘다 |
| 한 스텝에 걸린 시간 | 66ms(두 스텝)를 넘는 스텝이 다섯 번 이어지면 멈춘다 |
| 팔이 목표를 따라가는가: 도달할 자세와 0.1rad 넘게 차이가 나는데 그쪽으로 움직이지 않는가 | 다섯 스텝 이어지면 멈춘다 |
| 팔과 책상 사이, 팔의 두 부분 사이의 틈 | 5mm가 남도록 목표를 고친다 |

- '도달할 자세'는 목표에서, 팔의 무게 때문에 처질 만큼을 뺀 각도다. 팔은 목표보다 조금 아래에 멈춘다. 그래서 목표만 확인하면 팔이 책상에 닿는 것을 놓친다.
- 틈은 자세 4개에서 계산한다. 3개는 현재 자세에서 도달할 자세까지 가는 길의 30%, 60%, 100% 지점이다. 관절마다 속도가 달라서, 가는 길의 중간이 처음과 끝보다 낮을 때가 있기 때문이다. 나머지 하나는 현재의 속도로 두 스텝(0.07초) 더 움직인 자세다. 새 목표를 보내도 팔은 한 스텝 안에 목표가 바뀐 만큼의 1\~19%만 움직이고, 두 스텝 뒤에야 20\~45%를 움직이기 때문이다.
- 틈이 남는 목표 가운데 정책이 낸 목표에 가장 가까운 것을 계산한다(이차 계획법, QP). 정책이 낸 목표로 움직여도 틈이 남으면 그대로 보낸다.
- 멈출 때 모터의 힘을 빼지 않는다. 팔이 떨어지기 때문이다. 멈추는 시점의 각도에 처질 만큼을 더한 값을 목표로 보낸다.

### 안전 장치를 켠 채로 다시 학습하기

앞 절의 정책에 안전 장치를 연결하기만 하면, 정책은 안전 장치가 목표를 고친다는 것을 모르고 책상 쪽으로 계속 움직이려고 한다. 그래서 안전 장치를 켠 채로 다시 학습하고, 안전 장치가 목표를 고친 만큼 벌점을 줬다. 나머지 조건은 앞 절의 정책(기록에 맞춘 모터 값, 무작위로 바꾸면서, 실제 팔과 같은 관측)과 같다. 정책은 5개이고, 하나에 100만 스텝을 학습했다.

### 결과

합격 기준은 평가하기 전에 정했다. 모터의 값은 에피소드마다 다르다(1.5분의 1배에서 1.5배 사이에서 무작위로 고른다). 정책은 데스크톱에서 학습하고 평가했다. 그 평가에서 나온 문제 하나와 나중에 찾은 문제 하나를 고치고(아래의 '안 된 것과 고친 것'), 같은 정책을 다른 PC에서 처음부터 다시 평가했다. 아래의 숫자는 고친 뒤의 결과다. 고치기 전의 표는 `results/2026-12-30/guard_of_the_arm/before_the_fixes/`에 있다.

**고장이 없을 때.** 정책마다 목표 300개를 안전 장치 없이 한 번, 안전 장치를 켜고 한 번 실행했다. 안전 장치가 팔을 멈추지 않고, 성공률이 1%포인트 넘게 낮아지지 않으면 그 정책은 통과다.

| 정책 | 목표에 도착(없이 → 켜고) | 책상이나 자기 몸에 닿은 목표(없이 → 켜고) | 안전 장치가 멈춘 횟수 | 통과한 정책 |
|---|---|---|---|---|
| **안전 장치를 켠 채로 학습한 정책 5개** | 1,492 → 1,489 / 1,500 | **44 → 0** | 0 | 5 / 5 |
| 앞 절의 정책 5개(안전 장치 없이 학습) | 1,486 → 1,478 / 1,500 | 80 → 0 | 0 | 5 / 5 |
| 거의 학습하지 않은 정책(4,096스텝) | 2 → 2 / 300 | 58 → 0 | 0 | 1 / 1 |

**계속되는 고장.** 새 목표를 준 지 0.5초 뒤에, 그 뒤로 가장 많이 움직일 관절에 고장을 넣었다. 안전 장치를 켠 채로 학습한 정책(시드 1)으로 고장마다 에피소드 20개를 실행했다. 20개 모두 고장이 난 뒤 1초 안에 멈추면 통과다.

| 고장 | 고장 뒤 1초 안에 멈춤 | 움직여야 하는 시점부터 1초 안에 멈춤 | 책상이나 자기 몸에 닿은 에피소드(없이 → 켜고) | 마지막에 그 모터가 내던 힘(없이 → 켜고) | 판정 |
|---|---|---|---|---|---|
| 관절이 막힘 | 19 / 20 | 20 / 20 | 6 → 0 | 2.94 → 0.11N·m | 기준에 못 미침 |
| 모터의 힘이 빠짐 | 19 / 20 | 20 / 20 | 7 → 1 | 0.00 → 0.00N·m | 기준에 못 미침 |
| 읽은 각도가 바뀌지 않음 | 19 / 20 | 20 / 20 | 13 → 0 | 0.51 → 0.20N·m | 기준에 못 미침 |
| 통신이 끊김 | 20 / 20 | 20 / 20 | 0 → 0 | 0.08 → 0.21N·m | 통과 |
| 제어 주기가 늦어짐 | 20 / 20 | 20 / 20 | 0 → 0 | 0.10 → 0.13N·m | 통과 |

기준에 못 미친 3가지는 모두 같은 에피소드 하나에서 나왔다. 이 에피소드에서는 고장 난 손목이 3.6초 동안 0.1rad 넘게 움직일 필요가 없었다. 그래서 고장이 난 지 3.7초(관절이 막힘, 힘이 빠짐)와 1.03초(각도가 바뀌지 않음) 뒤에 멈췄다. 이 3가지 고장은 그 관절이 움직여야 할 때에만 알아챌 수 있다. 움직여야 하는 시점부터 계산하면 20개 모두 1초 안에 멈췄다.

**짧은 고장.** 통신이 끊기거나, 제어 주기가 늦어지거나, 읽은 각도가 튀는 일이 1\~3스텝만 이어진다. 팔을 멈추지 않고, 에피소드 20개 가운데 19개 이상에서 다음 목표에 도착하면 통과다. 3가지 모두 한 번도 멈추지 않았고 20개 모두 목표에 도착해서 통과했다.

**책상 면보다 3cm 아래에 준 목표.** 팔이 책상에 한 번도 닿지 않으면 통과다. 안전 장치가 없으면 20개 모두 책상에 닿았고, 켜면 한 번도 닿지 않았다. 가장 좁았던 틈은 1.1mm다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 관절이 막히거나 힘이 빠진 고장을 20번 가운데 7번만 알아챘다 | 차이의 한계값이 0.35rad로 너무 컸다. 모터는 0.18rad만 벗어나도 이미 최대의 힘을 낸다. 그리고 고장을 넣은 관절의 절반이, 손끝의 위치를 거의 바꾸지 않는 손목 돌림 관절이었다 | 도달할 자세와 0.1rad 넘게 차이가 나는데 움직이지 않는지를 확인한다. 고장은 손끝의 위치를 바꾸는 관절 4개에 넣는다 |
| 목표가 책상 아래에 있으면 20번 가운데 17번 책상에 닿았다 | 새 목표를 보내지 않아도 팔은 직전의 목표로 계속 내려가고, 무게 때문에 더 처진다 | 목표가 아니라 도달할 자세에서 틈을 계산한다 |
| 책상 가까이에서 팔이 더 움직이지 못했다 | 틈이 좁아지는 목표를 모두 버렸기 때문에, 보낼 수 있는 목표가 없었다 | 버리지 않고, 틈이 남는 가장 가까운 목표로 바꿔서 보낸다 |
| 안전 장치를 켜면 목표에 도착하는 비율이 낮아졌다 | 정책이 안전 장치가 있는 것을 모르고 책상 쪽으로 움직이려고 했다 | 안전 장치를 켠 채로 학습하고, 목표를 고친 만큼 벌점을 준다 |
| 데스크톱의 평가에서, 목표 1,500개 가운데 하나에서 팔이 책상에 닿고 그 위치에서 멈췄다(시드 3) | 높이 2.4cm의 목표로 빠르게 내려갈 때 어깨가 팔꿈치보다 먼저 움직여서, 틈을 계산하는 자세 3개보다 낮은 곳을 지났다. 알아챘을 때는 새 목표를 보내서 막기에 늦었다 | 현재의 속도로 두 스텝 더 움직인 자세에서도 틈을 계산한다 |
| 어떤 자세에서는 책상과의 틈이 계산되지 않았다. 8mm이던 틈이, 관절이 0.002rad 움직인 뒤에 30mm보다 넓은 것으로 나왔다 | 닿기 전부터 거리를 계산하도록 충돌 도형의 여유(`geom_margin`)만 넓혔다. 그런데 MuJoCo는 몸체의 여유(`body_margin`)로 멀리 있는 물체를 먼저 제외하고, 이 값은 자동으로 같이 바뀌지 않는다 | 두 값을 함께 바꾼다. 팔을 책상 쪽으로 조금씩 내리면서 틈이 갑자기 바뀌지 않는지 확인하는 테스트를 넣었다 |

남은 일은 다음과 같다.

- 정책 5개는 위의 마지막 두 가지를 고치기 전의 안전 장치로 학습했다. 고친 뒤에 다시 학습하지는 않았다.
- 모터의 힘이 빠지는 고장은 목표를 고쳐서 막을 수 없다. 힘이 없는 관절은 무게 때문에 내려간다. 실제 모터에서는 부하와 전류도 읽을 수 있으므로, 실제 팔에서 실행할 때 그 값도 확인한다.
- 사람이나 물건이 갑자기 팔 가까이 들어오는 것은 알아채지 못한다. 실제 팔을 움직일 때는 사람이 옆에서 지켜보고, 바로 전원을 끊을 수 있게 준비한다.

### 실행 방법

```bash
pip install -e ".[rl,dev]" -r reinforcement_learning/requirements_of_the_onnx.txt
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
motors=results/2026-12-29/real_motors/motors
pytest tests/test_arm_guard.py tests/test_run_reach_policy_on_arm.py tests/test_guard_episodes.py
python reinforcement_learning/train_reach_policy_with_ppo.py --output outputs/with_the_guard/seed_1 --steps 1000000 --seed 1 --setting discount=0.9 --motors $motors/motors_of_the_real_arm.json --motor-spread 2.0 --task is_joint_measurement_realistic=true --task is_gap_keeping_enabled=true --task correction_weight=0.1
python reinforcement_learning/export_policies_to_onnx.py --reach outputs/with_the_guard/seed_1/policy.pt --output-directory outputs/onnx
python reinforcement_learning/evaluate_guard.py --policies outputs/onnx/*/policy.onnx --motors $motors/motors_of_the_real_arm_from_the_other_half.json --output-directory outputs --workers 10
python reinforcement_learning/run_reach_policy_on_arm.py --policy outputs/onnx/reach_seed_1/policy.onnx --motors $motors/motors_of_the_real_arm.json --arm simulation
```

마지막 줄의 `--arm simulation`을 `--arm real`로 바꾸고 `--port`, `--id`, `--scene`을 주면 LeRobot으로 실제 SO-101 팔로워를 움직인다. `--scene`에는 관절의 영점이 적힌 파일을 주고, 이 파일은 다음 절에서 만든다. 아직 실제 팔에서는 실행하지 않았다. 실행하는 동안 Enter를 누르면 팔이 그 위치에서 멈춘다.

## 카메라 이미지로 관절의 영점 추정하기

시뮬레이션의 정책을 실제 팔에서 실행하려면, 두 팔에서 각도 0이 같은 자세를 뜻해야 한다. LeRobot의 영점은 사람이 팔을 가운데 자세로 놓고 정한 것이라서 로봇 모델의 영점과 다르다. 얼마나 다른지는 자로 재기 어렵다. 그래서 실제 책상을 찍은 카메라 이미지에 시뮬레이션의 팔을 겹쳐 보고, 두 팔이 같아지는 값을 추정한다. 카메라의 위치, 블록과 상자의 위치도 함께 추정한다(Real2Sim).

이미지는 12월 12일에 사람이 팔을 조종해서 기록한 데이터셋에 이미 들어 있다. 실제 팔을 새로 움직이지 않았다.

![보라색은 실제 이미지에서 팔이 차지한 영역이다. 영점을 더하기 전(왼쪽)에는 시뮬레이션의 팔이 벗어나 있고 손목이 90도 가까이 돌아가 있다. 더한 뒤(오른쪽)에는 겹친다](../results/2026-12-31/camera_and_zeros/arm_on_the_pictures.png)

### 추정한 값

| 관절 | 읽은 각도에 더할 각도 |
|---|---|
| shoulder_lift | +5.7도 |
| elbow_flex | -3.5도 |
| wrist_flex | +3.6도 |
| **wrist_roll** | **-87.8도** |
| gripper | +1.5도 |

- **손목 회전의 영점은 몇 도가 아니라 90도 가까이 다르다.** 실제 팔은 집게를 옆으로 벌리는데, 같은 각도를 준 시뮬레이션의 팔은 앞으로 벌린다. 관절의 기록만으로 만든 이전의 시뮬레이션에서는 이것을 알지 못했다. 블록도 손의 방향에 맞춰 놓았기 때문이다.
- 카메라는 팔의 밑동에서 뒤로 7.1cm, 높이 46.1cm에 있고, 세로 시야각은 42.5도다. 이미지는 관절의 기록보다 1.7스텝(58ms) 늦다.
- 블록의 위치는 시범 49개 가운데 48개에서 추정했다. 나머지 1개는 블록이 이미지 밖에 있었다.
- 팔의 밑동을 돌리는 관절(shoulder_pan)의 영점은 이미지로 정할 수 없다. 밑동과 카메라를 함께 돌리면 이미지가 같기 때문이다. 이 관절은 읽은 각도를 그대로 쓴다.

### 영점을 모르고 팔을 움직이면

영점이 이만큼 다른 시뮬레이션의 팔에서 팔 뻗기 정책 5개를 실행했다. 목표는 모두 300개다.

| 정책을 실행하는 코드 | 코드가 계산한 마지막 거리(중앙값) | 실제 마지막 거리(중앙값) | 성공률 |
|---|---|---|---|
| 영점을 모름 | 0.26cm | **2.48cm** | 1.7% |
| 영점을 앎 | 0.21cm | 0.21cm | 97.3% |

영점을 모르면 코드는 목표에 닿았다고 계산하지만, 손끝은 2.5cm 떨어져 있다. 그래서 실제 팔을 움직이는 프로그램은 영점 파일(`--scene`)이 없으면 시작하지 않게 했다.

### 방법

1. 실제 팔은 플라스틱이 보라색이다. 이미지에서 보라색이 끝나는 곳이 팔의 윤곽이다.
2. 시뮬레이션의 팔을 지금의 카메라와 영점으로 그리고, 책상과 맞닿은 윤곽에서 점을 약 250개 고른다.
3. 점마다, 이미지 속 팔의 윤곽까지의 거리를 바깥쪽 방향으로 측정한다. 상자(어두운 곳)와 블록(빨간색)도 같은 방법으로 측정한다. 상자와 블록은 크기를 알고 있다.
4. 거리들이 가장 작아지도록 모든 값을 한꺼번에 고친다(가우스-뉴턴 방법). 전선에 가려져서 크게 벗어난 점은 쓰지 않는다. 값이 거의 바뀌지 않을 때까지 반복한다.

카메라의 처음 위치는 후보 96개 가운데 팔이 가장 많이 겹치는 것으로 정한다. 손목 회전은 90도씩 다른 4가지를 비교해서 고른다.

### 확인

합격 기준은 측정하기 전에 정했다.

| 확인한 것 | 기준 | 결과 |
|---|---|---|
| 추정에 쓰지 않은 이미지에서, 시뮬레이션 팔의 윤곽과 실제 팔의 윤곽 사이의 거리(중앙값) | 3픽셀 이하 | 1.6픽셀(영점을 더하지 않으면 5.7픽셀) |
| 정답을 아는 이미지에서 추정한 영점의 최대 오차 | 1도 이하 | 0.20도 |
| 정답을 아는 이미지에서 추정한 블록 위치의 오차(중앙값) | 3mm 이하 | 0.3mm |
| 영점을 알 때 팔 뻗기의 성공률 | 95% 이상 | 97.3% |

- 이 카메라에서 1픽셀은 책상에서 약 0.8mm다.
- '정답을 아는 이미지'는 추정한 값으로 시뮬레이션이 그린 이미지다. 추정하는 프로그램에는 정답을 주지 않고 처음부터 추정하게 한다. 실제 이미지에는 전선, 그늘, 흐려짐이 있어서 오차가 이보다 크다.
- 모터의 값(버티는 힘(강성) 등)은 영점을 바꿔도 그대로 쓸 수 있다. 영점과 함께 관절의 움직임 한계도 옮기면, 기록을 재생했을 때의 오차가 0.35도로 같다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 손목 회전의 영점이 반복할 때마다 조금씩 계속 커졌다(-5도, -9도, -12도) | 실제 값이 약 -88도라서, 0도 근처에서는 어느 쪽으로 가도 맞지 않았다 | 90도씩 다른 4가지를 먼저 비교한다. 손목 카메라를 고정하는 부품이 어느 쪽에 있는지로 구분된다 |
| 추정에 쓰지 않은 이미지에서 거리가 3.2픽셀로 기준에 못 미쳤다 | 플라스틱과 모터의 경계, 나사 구멍까지 윤곽으로 썼다. 이미지에서는 그늘과 전선 때문에 이런 곳이 흐릿하다 | 책상과 맞닿은 윤곽만 쓴다 |
| 손목 굽힘의 영점이 수렴하는 데 오래 걸렸다 | 손목이 어느 쪽으로 돌아가 있는지 모르는 상태에서 그리퍼의 윤곽까지 맞췄다 | 그리퍼의 윤곽은 손목 회전을 고른 뒤에 쓴다 |

### 실행 방법

```bash
pip install -e ".[rl,dev]" -r reinforcement_learning/requirements_of_the_onnx.txt
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
python reinforcement_learning/estimate_camera_and_joint_zeros.py --images <이미지 폴더> --output outputs/desk
python reinforcement_learning/validate_scene_estimation.py --scene outputs/desk/scene_of_the_pictures.json --moments outputs/desk/misfits_of_the_pictures.csv --output outputs/desk
python reinforcement_learning/draw_arm_overlay.py --images <이미지 폴더> --scene outputs/desk/scene_of_the_pictures.json --image outputs/desk/arm_on_the_pictures.png
python reinforcement_learning/evaluate_joint_zero_effect.py --policies results/2026-12-30/guard_of_the_arm/onnx/with_the_guard/*/policy.onnx --motors results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json --scene outputs/desk/scene_of_the_pictures.json --output outputs/desk/reach_with_and_without_the_zeros.csv
```

실제 책상의 이미지는 이 저장소에 넣지 않았다. 결과는 `results/2026-12-31/camera_and_zeros/`에 있다. 이 데이터셋에서는 두 카메라의 이름이 서로 바뀌어 있다. 위에서 내려다본 이미지가 `wrist`이고, 손목에서 본 이미지가 `top`이다.

## 실제 팔의 시범에서 시작하는 강화학습

블록을 집어 상자에 넣는 과제를 처음부터 강화학습으로 학습시키려면 보상을 다섯 단계로 설계해야 했다. 여기서는 사람이 실제 팔을 조종해서 기록한 시범 49개에서 시작한다. 방법은 두 가지다.

- **모방 정책에 보정을 더하기(post-training):** 시범을 모방하도록 학습한 정책(ACT)은 바꾸지 않고, 그 정책의 출력에 더하는 작은 보정(residual)만 강화학습으로 학습한다. 보상은 블록을 상자에 넣었을 때만 준다.
- **시범을 따라가면 받는 보상(모방 보상, motion tracking):** 시범과 같이 움직일수록 보상을 많이 준다. 과제의 단계별 보상은 설계하지 않는다.

시범은 실제 팔로 기록한 것이지만, 학습과 평가는 모두 시뮬레이션에서 했다.

영상: [시범만 모방한 정책과, 그 정책에 강화학습으로 학습한 보정을 더한 정책](../results/2026-12-31/learning_from_the_demonstrations/imitation_and_correction.mp4), [시범의 명령을 그대로 재생한 것과, 시범을 따라가도록 학습한 정책](../results/2026-12-31/learning_from_the_demonstrations/replay_and_following.mp4)

### 시범을 시뮬레이션으로 옮기기(Real2Sim)

시범의 기록에는 관절에 보낸 명령과 관절의 각도, 그리고 카메라 사진이 있다. 책상의 어디에 무엇이 있었는지는 사진에서 측정한다.

- 관절의 영점(각도를 0으로 읽는 위치), 카메라의 위치, 상자와 블록의 위치는 [위에서](#카메라-이미지로-관절의-영점-추정하기) 추정한 값이다. 시범마다 블록의 위치와 방향을 첫 이미지로 추정한다.
- 시뮬레이션의 책상이 실제 책상과 맞는지는 재생으로 확인했다. 시범에 기록된 명령을 시뮬레이션에서 그대로 재생했을 때 블록이 상자에 들어가는지 본다. 시범 49개 가운데 43개가 성공했다. 검증용 시범 24개만 보면 83%가 성공했다(합격 기준 80%).
- 처음에는 사진을 쓰지 않고 관절의 기록만으로 책상의 배치를 추정했다. 그렇게 추정한 책상에서도 시범 41개의 재생이 성공했지만, 실제 책상과 다른 배치였다. 아래의 '안 된 것과 고친 것'에 적었다.

### 방법

- **모방 정책**은 실제 팔에서 20번 가운데 17번 성공한 정책과 같은 종류인 ACT(LeRobot 0.7.0)다. 카메라 영상 대신 블록의 위치와 방향을 숫자로 입력받는다. 시범은 팔의 시작 자세와 블록의 위치를 조금씩 바꿔 20번씩 더 재생해서 수를 늘렸다(데이터 증강).
- **보정은 누적된다.** 한 스텝에 0.02rad까지(집게는 0.06rad) 늘리거나 줄일 수 있고, 누적된 보정은 0.3rad(집게는 0.6rad)를 넘지 못한다. 블록이 상자 안에 1초 동안 있으면 보상 1을 한 번 주고 에피소드를 끝낸다. 에피소드의 절반은 시범을 재생한 동작의 중간 상태에서 시작한다. PPO로 3,000만 스텝 동안 학습했다.
- **모방 보상**은 관절의 각도, 블록을 기준으로 한 손의 위치, 집게를 벌린 정도, 블록의 위치를 따라 할 기준 동작(reference, 시범을 재생해서 얻은 동작)과 비교해서 준다. 에피소드는 기준 동작에서 무작위로 고른 순간에서 시작하고, 손이나 블록이 기준 동작에서 8cm 넘게 벗어나면 끝난다. 1,000만 스텝 동안 학습했다.
- **비교 대상이 둘 있다.** 하나는 같은 보상으로 모방 정책 없이 학습한 정책이다. 다른 하나는 시범을 전혀 쓰지 않은 정책이다. 사람이 다섯 단계로 설계한 보상으로 학습하고, 에피소드의 절반을 과제의 중간 상태(역기구학으로 미리 만든 동작에서 가져온 상태)에서 시작한다.

### 결과

정책마다 두 구역에서 에피소드 300개씩 평가했다. '주변'은 시범에서 블록이 놓여 있던 위치에서 1cm, 15도 이내이고, '사이'는 시범의 위치들 사이다. 합격 기준은 학습하기 전에 정했다: 전체 성공률 85% 이상, 블록 위치마다 성공률 70% 이상.

| 정책 | 주변(중앙값, 최솟값\~최댓값) | 사이 | 기준을 통과한 시드: 주변 / 사이 |
|---|---|---|---|
| 시범의 명령을 그대로 재생 | 81.3% | 54.7% | 0 / 1, 0 / 1 |
| 모방 정책(ACT) | 82.3%(76.3\~84.7) | 53.3%(48.7\~65.0) | 0 / 5, 0 / 5 |
| **모방 정책 + 강화학습으로 학습한 보정** | 91.7%(88.3\~95.7) | 90.0%(83.0\~93.3) | 5 / 5, 4 / 5 |
| **시범을 따라가면 받는 보상(모방 보상)** | 96.0%(94.3\~98.7) | 90.7%(84.3\~92.0) | 5 / 5, 4 / 5 |
| 모방 정책 없이, 성공했을 때만 보상 | 0.0%(0.0\~0.0) | 0.0%(0.0\~0.0) | 0 / 2, 0 / 2 |
| 시범 없이, 사람이 다섯 단계로 설계한 보상 | 99.7%(98.0\~100.0) | 97.7%(96.0\~98.3) | 3 / 3, 3 / 3 |

![왼쪽은 학습하는 동안의 성공률, 오른쪽은 학습을 마친 뒤의 평가. 점 하나가 정책 하나다](../results/2026-12-31/learning_from_the_demonstrations/learning_from_the_demonstrations.png)

- **시범만 모방한 정책은 다섯 개 모두 합격 기준에 못 미쳤다.** 시범에 없던 위치('사이')에서 성공률이 53.3%다.
- **보정을 더하면 같은 위치에서 성공률이 90.0%가 된다.** 시드 다섯 개 가운데 네 개가 두 구역 모두에서 기준을 통과했고, 시드 1은 '사이'에서 83.0%였다. 블록을 상자에 넣을 때까지 걸리는 시간도 8.9초에서 5.0초로 줄었다('주변', 중앙값).
- **시범을 따라가도록 학습한 정책은 '주변'에서 96.0%, '사이'에서 90.7%다.** 시드 다섯 개 가운데 네 개가 두 구역 모두에서 기준을 통과했고, 시드 4는 '사이'에서 84.3%였다. 시범의 속도를 그대로 따라가기 때문에 9.0초가 걸린다.
- **모방 정책 없이 성공했을 때만 보상을 주면 학습이 되지 않았다(0.0%).** 사람이 다섯 단계로 설계한 보상으로 학습한 정책은 99.7%, 97.7%이고 3.1초가 걸린다. 시범에서 시작한 두 방법은 단계별 보상을 설계하지 않고도 기준을 통과했지만, 잘 설계한 보상으로 학습한 정책에는 못 미친다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 처음 학습한 보정(1,000만 스텝)은 '주변'에서 시드 다섯 개 가운데 세 개만 기준을 통과했고(86.0, 89.7, 86.7, 96.0, 90.7%), '사이'에서는 하나도 통과하지 못했다(76.0\~84.0%) | 학습하는 동안 평가한 성공률이 끝까지 오르고 있었다. 학습이 끝나기 전에 멈춘 것이다 | 학습 스텝을 3,000만으로 늘렸다 |
| 처음에 쓴 시뮬레이션의 책상은 실제 책상과 달랐다. 손목 관절이 90도 가까이 돌아가 있었다 | 관절의 기록만으로 배치를 추정했다. 블록을 손이 있던 위치에 손의 방향대로 놓았기 때문에, 손이 돌아가 있으면 블록도 함께 돌아가서 재생이 성공했다 | 사진에서 관절의 영점과 블록의 위치를 측정하고, 모든 정책을 다시 학습했다 |
| 시범 44개만으로 학습한 정책은 시작 자세만 보고 어느 시범인지 외웠다. 시범과 똑같은 자세에서 시작하면 75%, 조금 다르면 11%가 성공했다(다른 PC, 작은 신경망) | 팔의 시작 자세가 시범마다 조금씩 다르다 | 시작 자세와 블록의 위치를 바꿔 재생해서 시범의 수를 늘렸다. 45%가 됐다 |
| 스텝마다 새로 정하는 보정은 300만 스텝에서 성공률이 55% 근처에 머물렀다(다른 PC) | 한 스텝 동안만 준 무작위 변화는 모터에서 평균되어 없어져서, 손이 다른 위치로 움직여 보지 못한다 | 보정이 누적되게 했다 |
| 학습을 시작하자 모방 정책만 쓸 때보다 성공률이 낮아졌다(32% → 7%, 다른 PC) | 크리틱(critic)이 상태의 가치를 아직 모르는 채로 액터(actor)를 갱신했다 | 처음에는 크리틱만 학습하고, 명령에 넣는 무작위 변화의 크기를 줄였다 |
| 3,000만 스텝을 학습한 뒤에도 보정을 더한 정책의 시드 1('사이' 83.0%)과 시범을 따라가는 정책의 시드 4('사이' 84.3%)는 기준에 못 미쳤다 | 원인을 확인하지 못했다. 시드만 다른 다섯 개 가운데 하나씩이다 | 고치지 않았다. 다섯 개 가운데 네 개가 기준을 통과했다고 그대로 적는다 |
| 영상의 마지막 카드가 전체 결과와 다르게 읽혔다. '보정을 더한 정책도 83.0%로 기준에 못 미친다'고 적혔는데, 시드 다섯 개의 중앙값은 90.0%다 | 영상을 만드는 프로그램이 항상 시드 1을 보여 주고 카드에도 그 숫자만 적었다. 시드 1은 다섯 개 가운데 성공률이 가장 낮았다 | 성공률이 중앙값인 정책을 보여 주고, 카드에는 모든 시드의 중앙값과 범위, 기준을 통과한 시드의 수를 적는다 |

재생이 성공한다는 것과 시뮬레이션이 실제와 같다는 것은 다르다. 관절의 기록만으로 추정한 책상은 재생의 합격 기준(80%)에 시범 한 개가 모자란 79%였고, 이 숫자만으로는 손목 관절이 90도 돌아가 있다는 것을 알 수 없었다. 실제 카메라 사진과 비교하고 나서야 알 수 있었다.

### 실행 방법

```bash
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
motors=results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json
scene=results/2026-12-31/camera_and_zeros/scene_of_the_pictures.json
pytest tests/test_demonstration_replay.py tests/test_real_table_environment.py tests/test_residual_action.py tests/test_demonstration_tracking_environment.py
python reinforcement_learning/estimate_scene_from_joint_records.py --motors $motors --output outputs/scene
python reinforcement_learning/compare_demonstration_replay_on_two_scenes.py --motors $motors --scene-from-records outputs/scene/scene_of_the_records.json --scene-from-images $scene --output outputs/desk
python reinforcement_learning/train_act_on_demonstrations.py --scene $scene --motors $motors --seed 1 --steps 20000 --device cuda --output outputs/policies/imitation/seed_1
python reinforcement_learning/train_residual_policy_with_ppo.py --scene $scene --motors $motors --seed 1 --steps 30000000 --threads 2 --imitation outputs/policies/imitation/seed_1/act.pt --device cuda --output outputs/policies/corrected/seed_1
python reinforcement_learning/train_tracking_policy_with_ppo.py --scene $scene --motors $motors --seed 1 --steps 10000000 --threads 1 --output outputs/policies/follower/seed_1
python reinforcement_learning/evaluate_policies_on_real_table.py --scene $scene --motors $motors --policies outputs/policies --output outputs
python reinforcement_learning/evaluate_demonstration_tracking.py --scene $scene --motors $motors --tracking-policies outputs/policies/follower --output outputs
```

결과는 `results/2026-12-31/learning_from_the_demonstrations/`에 있다. 결과 표의 열 이름은 지금의 코드가 쓰는 이름이고, 시드마다의 화면 기록(`training_screen.txt`)은 실행했을 때의 화면 그대로다.

남은 것: 이 정책들을 실제 팔에서 실행하는 것은 아직 하지 못했다.

## 보상을 스스로 쓰고 고치는 에이전트

블록을 집어 상자에 넣는 과제의 보상은 사람이 다섯 단계로 설계했다. 보상을 쓰고, 학습시켜 보고, 왜 안 되는지 확인하고, 고치는 일을 여러 번 반복했다. 여기서는 그 반복을 언어 모델에게 맡긴다. 언어 모델은 공개 모델(Qwen3.5 9B)이고 이 PC의 GPU에서 실행한다. 사람이 하는 일은 과제를 프롬프트로 적어 주고, 언어 모델이 호출할 도구를 만드는 것이다. 이렇게 도구를 호출하면서 여러 단계의 일을 해 나가는 언어 모델을 에이전트라고 한다.

1. **보상 쓰기:** 에이전트가 보상 코드와 환경 설정을 쓰고, 학습을 실행하고, 결과를 글로 받아서 고친다. 8회차까지 하고, 회차마다 후보를 4개까지 쓸 수 있다. 후보는 에이전트가 쓴 보상 코드와 환경 설정 한 벌이다.
2. **다른 팔에 맞추기:** 시뮬레이션에서 학습한 정책을 모터 값이 다른 팔로 옮긴다. 그 팔에서 몇 번 실행해 보고, 두 팔이 다르게 움직이는 만큼 시뮬레이션의 모터 값을 고친 다음, 그 시뮬레이션에서 정책을 추가로 학습시킨다.

여기서는 실제 팔을 쓰지 않았다. 둘째 실험의 '다른 팔'은 실제 팔의 기록에서 찾은 모터 값을 넣은 시뮬레이션이고, 그 값은 에이전트에게 알려 주지 않는다.

영상: [에이전트가 쓴 보상, 그리고 다른 팔에 맞추기 전과 후](../results/2026-12-31/agent_that_writes_rewards/work_of_the_agent.mp4)

### 방법

- 에이전트가 호출할 수 있는 도구는 4개다: 후보 쓰기, 이전 후보 읽기, 학습시키기, 끝내기. 학습 스텝 수와 평가 방법은 도구 안에 정해져 있어서 에이전트가 바꿀 수 없다. 바꿀 수 있으면 보상을 고치는 대신 평가를 쉽게 만들 수 있기 때문이다.
- 에이전트가 쓴 코드는 그대로 실행하지 않는다. 코드를 추상 구문 트리(AST)로 바꿔서, 계산에 필요한 문법만 있는지 검사한다. 호출할 수 있는 것은 numpy 함수 18개이고, 읽을 수 있는 값은 미리 정해 둔 11개다. 학습은 별도의 프로세스에서 실행한다.
- 학습 한 번에 10분이 걸린다. 그래서 학습 전에 몇 초 걸리는 검사를 한다. 실제 팔의 시범을 시뮬레이션에서 재생한 기록에 보상을 적용해서, 과제를 8단계로 나눈 각 단계에서 '그 단계에 머물러 있으면 보상을 얼마나 받는지'를 계산한다. 다음 단계로 넘어가도 보상이 커지지 않는 단계가 있으면, 어느 단계인지 글로 알려 주고 그 후보를 거부한다.
- 학습 결과는 성공률만 돌려주지 않는다. 실패한 에피소드가 8단계 가운데 어느 단계에서 끝났는지, 그때 집게가 얼마나 벌어져 있었는지, 보상의 항마다 값이 얼마였는지도 글로 돌려준다.
- 사람이 설계한 보상은 에이전트에게 알려 주지 않는다. 다만 위의 검사와, '과제의 중간 상태에서 시작하는 에피소드의 비율'을 반드시 적게 한 것은 사람이 첫 번째 실행의 실패를 보고 넣은 것이다. 에이전트가 스스로 찾아낸 것이 아니다.
- 에이전트에게 준 프롬프트, 도구의 이름과 설명, 도구가 돌려주는 글은 실험을 실행했을 때의 것 그대로 소스에 두었다. 이 글들은 대화 기록(`conversation.jsonl`)에 남아 있어서, 바꾸면 소스와 기록이 서로 달라지기 때문이다. 그래서 이 글들에는 이 저장소의 다른 글과 다른 표현이 있다. 예를 들어 후보를 '안'이라고 하고 단계를 '때'라고 한다.

### 결과

합격 기준은 에이전트를 실행하기 전에 정했다. 평가는 시범에서 블록이 놓였던 위치들 사이에서 에피소드 300개로 한다.

**보상 쓰기.** 에이전트가 고른 후보로 1,000만 스텝씩 3번(시드 3개) 학습한 정책의 성공률 중앙값이 85% 이상이면 통과다.

| 보상을 쓴 쪽 | 시범 위치 주변(시드 3개) | 시범 위치들 사이(시드 3개) | 중앙값(시범 위치들 사이) | 합격 기준 85% |
|---|---|---|---|---|
| 에이전트가 고른 후보 | 0.0%, 0.0%, 0.0% | 0.0%, 0.0%, 0.0% | 0.0% | 기준에 못 미침 |
| 사람이 다섯 단계로 설계한 보상 | 99.3%, 99.7%, 94.3% | 99.0%, 100.0%, 97.3% | 99.0% | 통과 |

- 합격 기준에 못 미쳤다. 에이전트가 고른 후보로 학습한 정책 3개가 모두 0%다.
- 에이전트는 8회차 가운데 6회차에서 스스로 끝냈다. 이름이 다른 후보를 22개 썼고, 검사를 통과한 후보는 1개다(4회차, 5번째로 쓴 코드). 그 후보는 600만 스텝을 학습한 뒤 성공률이 7%였다.
- 거부된 도구 호출이 144번이다. 80번은 한 회차에 쓸 수 있는 후보 4개를 다 쓰고도 더 쓰려고 한 것이고, 31번은 검사를 통과하지 못한 것, 22번은 통과한 후보가 없는데 학습을 호출한 것, 11번은 허용하지 않는 문법이나 없는 이름을 쓴 것이다.
- 검사가 알려 준 단계는 에이전트가 고쳤다. 하지만 그 단계를 고치면서, 다른 단계에서 보상이 다시 커지지 않게 됐다.

**다른 팔에 맞추기.** 정책 3개를 각각 다른 팔에 맞춘 뒤, 다른 팔에서 평가한 성공률의 중앙값이 85% 이상이면 통과다.

| 정책 | 맞추기 전 | 1회차 뒤 | 2회차 뒤 | 3회차 뒤 | 4회차 뒤 | 5회차 뒤(마지막) | 마지막에 찾은 버티는 힘(강성, N·m/rad) |
|---|---|---|---|---|---|---|---|
| 시드 1 | 69.0% | 0.0% | 86.3% | 60.3% | 93.0% | 0.0% | 13.30 |
| 시드 2 | 36.3% | 90.3% | 84.0% | 83.7% | 90.3% | 72.0% | 12.55 |
| 시드 3 | 19.7% | 0.0% | 68.7% | 41.3% | 40.7% | 85.0% | 12.45 |

![왼쪽은 회차마다 에이전트가 쓴 후보의 성공률, 가운데는 에이전트가 고른 보상과 사람이 설계한 보상, 오른쪽은 다른 팔에서의 성공률](../results/2026-12-31/agent_that_writes_rewards/work_of_the_agent.png)

- 에이전트가 고른 후보가 합격 기준에 못 미쳤으므로, 미리 정한 대로 사람이 설계한 보상으로 학습한 정책 3개를 다른 팔에 맞췄다. 표의 숫자는 다른 팔에서 에피소드 300개 가운데 성공한 비율이다.
- 합격 기준에 못 미쳤다. 마지막 회차 뒤의 중앙값이 72.0%다.
- 숨겨 둔 모터 값에 가까운 값을 찾았다. 로봇 파일에 적힌 버티는 힘(강성) 998.2에서 시작해서, 3번 모두 마지막 회차에 12\~14 사이의 값을 찾았다(13.30, 12.55, 12.45). 숨겨 둔 값은 15.9다. 회차마다 찾은 값은 시드 1의 1회차(321.7)를 빼면 모두 12.4\~19.0이다.
- 가장 좋았던 회차의 성공률은 93.0%, 90.3%, 85.0%였다. 시드 1은 4회차 뒤 93.0%였는데 5회차 뒤 0.0%가 됐다. 5회차에서 추가로 학습한 정책은 시뮬레이션에서도 에피소드 100개 가운데 하나도 성공하지 못했고, 그것이 마지막 회차여서 그대로 끝났다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 첫 번째 실행에서 에이전트가 쓴 후보 13개는 모두 0%였다. 블록을 한 번도 쥐지 못했다 | 다음 단계로 넘어가도 보상이 커지지 않았다. 검사 결과를 표로 돌려줬지만 에이전트가 그 의미를 알아차리지 못했다. 13개 모두 보상이 커지지 않는 단계가 1\~4곳 있었다 | 검사가 표를 해석해서, 보상이 커지지 않는 단계를 글로 알려 준다. 고칠 때까지 그 후보를 거부한다 |
| 13개 가운데 10개는 '과제의 중간 상태에서 시작하는 에피소드의 비율'을 적지 않았다. 적지 않으면 0이다 | 사람이 설계한 보상으로도, 항상 처음 자세에서 시작하면 학습이 되지 않는다. 그것을 에이전트에게 알려 주지 않았다 | 이 비율을 반드시 적게 하고, 0이면 어떻게 되는지 알려 준다 |
| 다른 팔에 맞추는 실험은 성공률 0%에서 시작해서 0%로 끝났다 | 처음부터 과제를 못 하는 정책으로는, 다른 팔에 맞추는 일이 잘됐는지 평가할 수 없다 | 에이전트가 고른 후보가 합격 기준에 못 미치면, 사람이 설계한 보상으로 학습한 정책에서 시작한다. 재생을 자동으로 반복해서 모터 값을 찾는 도구를 추가했다 |
| 에이전트가 '집게가 움직이지 않는다'고 판단하고, 집게를 벌리면 보상을 주는 항을 넣었다(첫 번째 실행의 2\~5회차) | 실패한 에피소드의 마지막 상태에서 집게가 완전히 오므려져 있는 것만 보고, 손이 블록에서 12\~24cm 떨어져 있는 것은 놓쳤다 | 실패한 에피소드가 8단계 가운데 어느 단계에서 끝났는지 세어서 돌려준다 |
| 두 번째 실행에서도 에이전트가 고른 후보로 학습한 정책 3개가 모두 0%였다 | 검사를 통과한 후보가 22개 가운데 1개였고, 그 후보도 600만 스텝을 학습한 뒤 7%였다 | 고치지 않았다. 다시 실행하는 횟수는 2번까지로 미리 정했다 |
| 다른 팔에 맞춘 정책의 마지막 회차 뒤 성공률이 0.0%, 72.0%, 85.0%였다. 가장 좋았던 회차에는 93.0%, 90.3%, 85.0%였다 | 회차마다 추가로 학습한 정책이 항상 더 좋아지는 것은 아닌데, 마지막 회차의 정책을 최종 결과로 썼다 | 고치지 않았다. 가장 좋았던 회차의 정책을 남기고, 정책을 고르는 평가와 합격을 판정하는 평가를 나누는 것이 다음에 할 일이다 |
| 영상의 마지막 카드에 시드 1의 숫자만 나왔다(69.0% → 0.0%). 정책 3개의 중앙값은 72.0%다 | 영상을 만드는 프로그램이 항상 첫 번째 시드를 보여 줬다 | 마지막 회차 뒤의 성공률이 중앙값인 시드를 보여 주고, 카드에 정책 3개의 숫자와 가장 좋았던 회차의 숫자를 모두 적는다 |

### 실행 방법

언어 모델을 실행하는 서버 프로그램(Ollama 0.40.26)을 먼저 켠다. 내려받는 모델 파일은 1.8GB와 6.6GB다.

```bash
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
motors=results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json
scene=results/2026-12-31/agent_that_writes_rewards/scene/scene_of_the_records.json
pytest tests/test_agent_reward_experiment.py tests/test_agent_arm_adaptation.py
python reinforcement_learning/check_language_model_tool_calls.py --model qwen3.5:9b
python reinforcement_learning/run_agent_reward_experiment.py --scene $scene --motors $motors --output outputs/experiment --rounds 8 --steps 6000000 --threads 2 --parallel-trainings 4
candidate=outputs/experiment/$(cat outputs/experiment/best_candidate.txt)
python reinforcement_learning/train_candidate.py --candidate $candidate --scene $scene --motors $motors --steps 10000000 --seed 1 --output outputs/policies/agent/seed_1
python reinforcement_learning/run_agent_arm_adaptation.py --scene $scene --hidden-motors $motors --candidate $candidate --policy outputs/policies/agent_on_the_robot_file/seed_1/policy.pt --seed 1 --output outputs/adaptation/seed_1
```

결과와 기록은 `results/2026-12-31/agent_that_writes_rewards/`에 있다. 에이전트와 주고받은 메시지도 모두 있다(`conversation.jsonl`).

## 강화학습 정책을 상위 모델의 하위 계층으로 통합하기

강화학습으로 학습한 정책은 '이 블록을 상자에 넣기' 하나만 수행한다. 어느 블록을 어떤 순서로 넣을지, 언제 멈출지는 정하지 못한다. 그래서 그것을 정하는 상위 모델(비전 언어 모델)을 위에 두고, 강화학습 정책을 그 하위 계층으로 통합했다. 사람이 말로 지시하면 상위 모델이 계획을 세우고, 정책이 그 계획에 따라 팔을 움직인다.

```
"파란 블록을 먼저, 그다음 보라색 블록을 넣어 줘."
  → [상위 모델] 비전 언어 모델이 상자에 넣을 블록을 순서대로 모두 답한다. 지시마다 한 번
  → [검출] 다음에 넣을 블록의 위치와 방향을 카메라 이미지에서 구한다. 1초에 10번
  → [정책] 강화학습 정책(또는 ACT + 강화학습으로 학습한 보정)이 관절 목표를 보낸다. 1초에 30번
  → [검출] 새 이미지에서 블록이 상자에 들어갔는지 확인한다. 들어가지 않았으면 다시 집는다(블록마다 2번까지)
```

시뮬레이션에서만 평가했다. 모터 값은 실제 팔의 기록에서 찾은 값이고, 책상의 배치는 카메라 이미지에서 추정한 것이다(아래의 '평가에 쓴 정책과 장면'). 블록은 3개로 늘렸다.

영상: [말로 지시하면 세 계층이 나눠서 수행하는 모습](../results/2027-01-02/three_layers/three_layers.mp4)

### 계층 사이의 인터페이스

| 어디에서 어디로 | 주고받는 것 | 단위 | 주기 |
|---|---|---|---|
| 카메라 → 상위 모델 | 책상을 위에서 찍은 이미지와 지시 | 1280×960픽셀 | 지시마다 한 번 |
| 상위 모델 → 검출 | 넣을 블록의 순서, 블록마다의 경계 상자(bounding box), 그렇게 고른 이유 | 이미지의 가로와 세로를 각각 0\~1000으로 나타낸 좌표 | 지시마다 한 번 |
| 검출 → 정책 | 블록의 위치와 방향 | m, rad(팔의 받침이 원점) | 1초에 10번 |
| 정책 → 모터 | 관절 목표 6개 | rad | 1초에 30번 |
| 검출 → 계획을 순서대로 수행하는 부분 | 블록이 상자 안에 있는지 | 예 또는 아니요 | 블록 하나를 옮길 때마다 |

- 상위 모델의 답은 JSON 스키마에 맞춰서 받는다(구조화된 출력). 답이 스키마에 맞지 않거나, 이미지에 보인다고 답하지 않은 블록을 넣겠다고 하면, 이유를 알려 주고 다시 요청한다(요청은 지시마다 3번까지).
- 상위 모델이 답한 경계 상자의 위치로 바로 집지 않는다. 검출 계층이 이미지에서 블록을 모두 검출한 다음, 경계 상자와 블록을 하나씩 짝짓는다. 그래서 경계 상자가 블록에서 벗어나 있어도 정책은 검출한 위치를 받는다.
- 정책은 블록이 하나일 때 학습한 그대로 쓴다. 학습할 때는 시뮬레이터가 블록의 위치를 알려 줬고, 여기서는 그 값 대신 추정한 값을 정책의 입력에 넣는다. 블록이 책상 위에 있을 때는 이미지에서 검출한 위치를 쓰고, 집게의 두 턱이 모두 블록에 닿아 있을 때는 손의 위치에서 계산한 위치를 쓴다.
- 블록이 상자에 들어갔는지는 검출 계층이 새로 찍은 이미지에서 확인한다. 정책이 블록을 놓았다고 알려 주는 것은 이 확인에 쓰지 않는다.
- 상위 모델에게 준 프롬프트, 답의 항목 이름(JSON 스키마), 답을 거부할 때 돌려주는 글, 평가에 쓴 지시 문장은 평가를 실행했을 때의 것 그대로 두었다. 실행 기록(`three_layers.jsonl`)과 소스가 같아야 하기 때문이다.

### 결과

지시는 12가지이고, 지시마다 블록의 배치 5개에서 평가했다. 모두 60개다. 블록의 색을 직접 말한 것, 블록 여러 개를 말한 것, 순서를 정한 것, 하나만 빼라고 한 것, 위치로 말한 것("상자에서 가장 먼 블록"), 다른 물건에 비유해서 말한 것("소방차와 같은 색"), 수행할 수 없는 것("초록 블록"은 책상에 없다)이 있다. 합격 기준은 평가하기 전에 정했다: 이해 90%, 검출(오차 5mm 이내) 95%, 전체 80%.

| 상위 모델 | 하위 계층의 정책 | 이해 | 검출(오차 5mm 이내) | 실행(집으러 간 횟수 가운데 넣은 비율) | 전체(끝까지 수행한 지시) | 합격 기준 |
|---|---|---|---|---|---|---|
| 정답으로 만든 계획 | ACT | 95.0%(60개 가운데 57개) | 97.5% | 43.7%(119번 가운데 52번) | 60.0%(60개 가운데 36개) | 적용하지 않음 |
| 정답으로 만든 계획 | ACT + 강화학습 | 100.0% | 100.0% | 79.6%(93번 가운데 74번) | 88.3%(60개 가운데 53개) | 적용하지 않음 |
| 정답으로 만든 계획 | 강화학습 | 100.0% | 100.0% | 98.8%(81번 가운데 80번) | 100.0%(60개 가운데 60개) | 적용하지 않음 |
| 언어 모델 | ACT + 강화학습 | 98.3%(60개 가운데 59개) | 100.0% | 80.4%(92번 가운데 74번) | 86.7%(60개 가운데 52개) | 통과 |
| **언어 모델** | **강화학습** | 98.3%(60개 가운데 59개) | 100.0% | 98.8%(81번 가운데 80번) | **98.3%(60개 가운데 59개)** | 통과 |

정답으로 만든 계획은 하위 계층만 따로 평가하려고 쓴 것이어서, 합격 기준을 적용하지 않는다. 정답으로 만든 계획인데도 ACT의 이해가 100%가 아닌 이유는, 지시 3개에서 ACT가 블록을 밀어낸 뒤에 그 블록을 검출하지 못했기 때문이다.

- 이해: 팔이 집으러 간 블록이 지시한 블록과 정확히 같은 지시의 비율. 순서를 정한 지시는 순서도 같아야 한다.
- 검출: 집으러 가기 전에 검출한 위치가 실제 위치에서 5mm 이내인 비율.
- 실행: 집으러 간 횟수 가운데 그 블록을 상자에 넣은 비율.
- 전체: 끝났을 때 상자 안에 있는 블록이 지시한 블록과 정확히 같은 지시의 비율.

![왼쪽은 끝까지 수행한 지시의 비율, 가운데는 카메라 위치에 오차를 주었을 때의 집기 성공률, 오른쪽은 블록마다의 위치 오차](../results/2027-01-02/three_layers/three_layers.png)

- 상위 모델(언어 모델)과 강화학습 정책을 연결하면 지시 60개 가운데 59개를 끝까지 수행했다(98.3%, 기준 80%). 이해 98.3%, 검출 100.0%로 세 합격 기준을 모두 통과했다.
- 끝까지 수행하지 못한 1개는 상위 모델이 블록을 잘못 골랐다. "소방차와 같은 색의 블록"에서 빨간 블록 대신 파란 블록을 골랐다.
- 상위 모델 대신 정답으로 만든 계획을 쓰면 60개를 모두 끝까지 수행했다(100.0%). 언어 모델을 써서 줄어든 것은 지시 1개다.
- 하위 계층을 ACT + 강화학습으로 바꾸면 86.7%다(정답으로 만든 계획으로는 88.3%). 집으러 간 횟수 가운데 블록을 넣은 비율이 80.4%로, 강화학습 정책(98.8%)보다 낮다.
- 상위 모델은 답 하나를 내는 데 17초쯤 걸렸다(상위 모델만 평가했을 때의 중앙값). 팔은 1초에 30번 관절 목표를 받는다. 그래서 상위 모델에게는 지시마다 한 번만 요청하고, 그 뒤로는 검출과 정책만 실행한다.
- 계층마다 따로 평가한 결과(오른쪽 그림): 상위 모델은 이미지 30장에 있는 블록 90개의 이름을 모두 맞게 답했고, 블록이 상자 안에 있는지도 90개 모두 맞게 답했다. 경계 상자의 중심은 실제 블록에서 1.0cm 떨어져 있었고(중앙값), 가장 크게는 27.3cm 떨어져 있었다. 5cm 넘게 떨어진 것은 7개이고, 그 가운데 6개는 이미 상자 안에 있는 블록이었다. 검출 계층이 다시 구한 위치는 0.02cm 떨어져 있었다(중앙값).
- 검출한 위치에 오차가 있을 때 정책의 성공률이 얼마나 낮아지는지도 평가했다(가운데 그림, 오차마다 60번). 카메라의 위치를 15mm 틀리게 알려 줘도 강화학습 정책의 집기 성공률은 85.0%였고, 20mm에서는 66.7%로 낮아졌다. ACT + 강화학습은 오차가 없을 때 86.7%, 10mm일 때 75.0%였다.

### 평가에 쓴 정책과 장면

이 평가는 2027년 1월 2일 10:45\~12:10에 실행했다. 정책과 책상의 배치는 위의 '실제 팔의 시범에서 시작하는 강화학습'의 결과를 그대로 썼다.

| 무엇 | 평가에 쓴 것 | 저장소의 파일 |
|---|---|---|
| 책상의 배치 | 카메라 이미지에서 추정한 배치 | `results/2026-12-31/learning_from_the_demonstrations/desk/scene_of_the_pictures.json` |
| 강화학습 정책(RL) | 시범 없이, 사람이 다섯 단계로 설계한 보상으로 1,000만 스텝 학습한 정책, 시드 3 | `results/2026-12-31/learning_from_the_demonstrations/policies/scratch_stages/seed_3/` |
| ACT + 강화학습(ACT + RL) | 시범을 모방하도록 학습한 정책(ACT)의 출력에, 강화학습으로 3,000만 스텝 학습한 보정을 더한 것, 시드 2 | 보정은 `results/2026-12-31/learning_from_the_demonstrations/policies/corrected/seed_2/`에 있다. ACT의 신경망 파일은 넣지 않았다 |
| 모터 값 | 실제 팔의 기록에서 찾은 값 | `results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json` |

- 시드는 그 실행의 평가(시범 위치들 사이, 에피소드 300개)에서 성공률이 가장 높은 것을 골랐다: 강화학습은 시드 3(98.3%), ACT + 강화학습은 시드 2(93.3%).
- ACT의 신경망 파일이 저장소에 없으므로, ACT가 들어가는 평가(`answer_act`, `answer_act_and_rl`, `model_act_and_rl`)는 저장소의 파일만으로는 다시 실행할 수 없다. 강화학습 정책을 쓰는 평가는 아래의 '실행 방법'대로 다시 실행할 수 있다.

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 처음에는 블록 하나를 옮길 때마다 상위 모델에게 다음에 넣을 블록을 다시 요청했다. 끝까지 수행한 지시가 68.3%(강화학습)와 61.7%(ACT + 강화학습)로 합격 기준 80%에 못 미쳤다 | 지시한 것과 다른 블록을 집으러 간 지시 21개 가운데 18개는, 지시한 블록을 모두 넣은 뒤에도 멈추지 않고 다른 블록까지 넣은 것이었다(강화학습). "상자에서 가장 먼 블록"은 블록 하나를 옮기고 나면 가리키는 블록이 달라진다 | 상위 모델에게는 지시마다 한 번만 요청하고, 처음 이미지에서 넣을 블록을 순서대로 모두 답하게 했다 |
| 처음에는 검출한 위치의 오차가 5mm를 넘는 경우가 많았다. 5mm 이내인 비율이 81.7%와 87.4%로 합격 기준 95%에 못 미쳤다 | 오차가 큰 것은 대부분 세 번째 요청부터였다. 처음 두 번의 요청에서는 88번 가운데 86번이 5mm 이내였고, 세 번째 요청부터는 54번 가운데 30번이었다(강화학습). 블록 여러 개가 상자 안에 붙어 있으면 상위 모델이 답한 경계 상자가 블록에서 벗어났는데, 검출은 경계 상자의 주변에서만 블록을 찾았다 | 이미지에서 블록을 모두 검출한 다음, 경계 상자와 블록을 하나씩 짝짓는다. 블록이 상자에 들어갔는지도 상위 모델에게 묻지 않고, 새 이미지에서 검출해서 확인한다 |
| 12월 31일의 평가에 쓴 책상의 배치는 실제 책상과 달랐다. 시범의 관절 기록만으로 추정한 배치였다. 정책도 그 배치에서 학습한 것이었다(끝까지 수행한 지시 95.0%) | 나중에 카메라 이미지와 비교해서 차이를 확인했다('실제 팔의 시범에서 시작하는 강화학습'의 '안 된 것과 고친 것') | 카메라 이미지에서 추정한 배치와, 그 배치에서 다시 학습한 정책으로 지시 60개를 처음부터 다시 평가했다. 이 절의 숫자는 다시 평가한 결과다 |
| 상위 모델은 지시 60개 가운데 1개에서 블록을 잘못 골랐다. "소방차와 같은 색의 블록"이다 | 다른 물건에 비유한 지시는 이미지와 지시를 함께 따져야 답할 수 있다. 같은 지시의 다른 배치 4개에서는 맞게 골랐다 | 고치지 않았다. 합격 기준(이해 90%)은 통과했다(98.3%) |
| 하위 계층을 ACT + 강화학습으로 바꾸면 끝까지 수행한 지시가 88.3%로, 강화학습 정책(100.0%)보다 낮다(정답으로 만든 계획). 집으러 간 횟수 가운데 블록을 넣은 비율이 79.6%와 98.8%다 | 블록이 하나만 있는 평가(시범 위치들 사이, 에피소드 300개)에서도 ACT + 강화학습 정책이 93.3%로, 강화학습 정책(98.3%)보다 낮았다 | 고치지 않았다. 합격 기준(전체 80%)은 통과했다. 하위 계층에는 강화학습 정책을 쓴다 |
| 영상에서 블록 3개가 모여 있으면 블록의 이름이 서로 겹쳐서 읽기 어려웠다 | 이름을 경계 상자의 위와 아래에 번갈아 썼다. 블록이 삼각형으로 모여 있으면 그렇게 해도 겹친다 | 이름을 하나 쓸 때마다, 다른 경계 상자나 이름과 겹치지 않는 자리(위, 아래, 오른쪽, 왼쪽)를 찾아서 쓴다 |

### 실행 방법

상위 모델을 쓰는 두 명령(`evaluate_planner_perception.py`와 `--planner model`)은 언어 모델을 실행하는 서버 프로그램(Ollama)을 먼저 켜야 한다. 모델은 '보상을 스스로 쓰고 고치는 에이전트'와 같은 것을 쓴다. 영상은 평가할 때 기록한 계획을 다시 실행해서 만들므로(`--planner recorded`), 언어 모델이 없어도 된다.

```bash
export PYTHONPATH=reinforcement_learning:teleop_eval MUJOCO_GL=egl
motors=results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json
scene=results/2026-12-31/learning_from_the_demonstrations/desk/scene_of_the_pictures.json
policy=results/2026-12-31/learning_from_the_demonstrations/policies/scratch_stages/seed_3/correction.pt
pytest tests/test_three_layer_system.py
python reinforcement_learning/evaluate_planner_perception.py --scene $scene --motors $motors --address http://127.0.0.1:11434 --output outputs/what_the_upper_layer_sees.csv
python reinforcement_learning/evaluate_localization_error_tolerance.py --scene $scene --motors $motors --policy $policy --policy-name RL --output outputs/error_the_policy_takes_rl.csv
python reinforcement_learning/evaluate_three_layer_system.py --scene $scene --motors $motors --policy $policy --planner answer --output outputs/answer_rl
python reinforcement_learning/evaluate_three_layer_system.py --scene $scene --motors $motors --policy $policy --planner model --address http://127.0.0.1:11434 --output outputs/model_rl
python reinforcement_learning/plot_three_layer_results.py --results outputs --figure outputs/three_layers.png
python reinforcement_learning/render_three_layer_video.py --scene $scene --motors $motors --policy $policy --planner recorded --results-table outputs/model_rl/three_layers.csv --output outputs/three_layers.mp4
```

결과와 기록은 `results/2027-01-02/three_layers/`에 있다. 상위 모델이 답한 계획도 지시마다 모두 있다(`three_layers.jsonl`).

## 토크로 팔을 움직이기

모터에 목표 각도가 아니라 토크를 보내서 팔을 움직인다. ALLEX 모델의 오른팔과, 학습한 팔 뻗기 정책의 하위 제어기 두 가지로 확인했다. 모두 MuJoCo 시뮬레이션이다.

![중력 보상을 끈 팔과 켠 팔, 벽을 세게 누르는 팔과 약하게 누르는 팔](../results/2026-12-27/torque_control/torque_control_moments.png)

### ALLEX 모델의 오른팔

오른팔의 관절 7개에 토크만 보낸다. 합격 기준은 평가하기 전에 정했고, 이론식으로 계산한 값과 비교한다. 합격 기준을 정한 22개 항목을 모두 통과했다.

| 평가한 것 | 결과 | 이론값이나 기준 |
|---|---|---|
| 중력 보상(팔의 무게를 토크로 버티기) | 끄면 손이 2초에 52.6cm 움직이고, 켜면 0.000cm 움직인다 | 끄면 10cm 이상, 켜면 0.1cm 이하 |
| 임피던스 제어(손을 가상의 스프링으로 연결한 것처럼 움직이는 제어): 20N으로 밀 때 | 200N/m에서 10.0cm, 2,000N/m에서 1.0cm 밀려난다(마찰 없음) | 힘 ÷ 강성: 10.0cm, 1.0cm |
| 감쇠비 0.2와 1.0에서, 손을 놓았을 때 목표를 지나친 양 | 51.8%, 0.0% | 52.7%, 0.0% |
| 모델에 없는 2kg의 짐(강성 500N/m) | 3.924cm 처진다 | 3.924cm |
| 벽 안쪽 3cm를 목표로 줄 때 벽을 누르는 힘 | 200N/m에서 6.0N, 5,000N/m에서 134.9N | 6.0N, 133.3N |
| 힘 제어: 10N으로 벽 밀기 | 10.000N | 10N |

- 모델에 있는 관절 마찰(1Nm)을 켜면, 강성이 200N/m인 팔은 10.0cm가 아니라 7.5cm 밀려난다. 손을 놓은 뒤에는 처음 위치에서 2.6cm 떨어진 곳에 멈춘다.
- 토크를 1초에 62번 이상 계산하면 팔이 멈춘다. 31번만 계산하면 멈추지 못하고 흔들린다.

영상: [`torque_control_of_the_allex_arm.mp4`](../results/2026-12-27/torque_control/torque_control_of_the_allex_arm.mp4)(영상은 마찰을 켜고 실행한 것이라서 표의 값과 조금 다르다)

### 학습한 정책과 모터 사이의 토크 제어기

팔 뻗기 정책(PPO, 시드 1)은 1초에 30번 관절의 목표 위치를 낸다. 모델의 위치 구동기 대신 토크 제어기가 그 목표를 따라가게 하고, 같은 목표 300개로 평가했다. 정책은 다시 학습하지 않았다.

| 제어기 | 평균 오차 | 성공률(오차 1.5cm 이내) |
|---|---|---|
| 모델의 위치 구동기 | 0.44cm | 99.7% |
| 같은 값의 토크 제어기(1초에 300번) | 0.43cm | 99.7% |
| 강성 100분의 1 | 1.95cm | 43.7% |
| 강성 100분의 1과 중력 보상 | 0.50cm | 98.3% |
| 1초에 100번 | 0.68cm | 98.3% |
| 1초에 60번 | 1.44cm | 62.0% |
| 1초에 30번 | 3.09cm | 15.0% |

- 같은 값의 토크 제어기와 모델의 위치 구동기는 평균 오차의 차이가 0.011cm(기준 0.1cm 이하), 성공률의 차이가 0.0%포인트(기준 1%포인트 이하)다.
- 강성을 100분의 1로 낮춰도, 중력을 보상하면 정책의 성공률은 99.7%에서 98.3%로 조금만 줄어든다.
- 강성은 위치를 유지하려고 버티는 힘의 크기다. 실제 팔의 강성은 이 모델의 63분의 1이었다([위의 절](#실제-팔의-모터에-맞춰-다시-학습하기)). 표의 '강성 100분의 1'에 가깝고, 실제 팔에는 중력 보상이 없다.
- 하위 제어기가 토크를 드물게 계산하면 같은 정책의 성공률이 낮아진다. 1초에 60번이면 62.0%, 30번이면 15.0%다.

영상: [`reach_policy_through_a_torque_controller.mp4`](../results/2026-12-27/torque_control/reach_policy_through_a_torque_controller.mp4)

### 안 된 것과 고친 것

| 안 된 것 | 원인 | 고친 것 |
|---|---|---|
| 처음 밀었을 때 10cm가 아니라 1.2cm만 밀려났다 | 허리를 고정하자 몸통과 어깨의 접촉이 새로 계산되어서, 둘이 서로 밀고 있었다 | 몸통과 어깨의 접촉을 계산에서 뺐다 |
| 화면에만 보이는 모양을 지우니 중력 보상 토크가 21.39Nm에서 21.33Nm로 달라졌다 | 무게가 파일에 적혀 있지 않은 몸체는 모양으로 무게를 계산한다 | 그런 몸체의 모양은 남겼다 |
| 팔을 거의 편 자세에서는 손이 벽에 닿지 못했다. 감쇠비 0.2는 기준에 못 미쳤다(47.6%, 이론값 52.7%) | 처음 정한 자세가 이 평가에 맞지 않았다. 자세를 바꾸니 두 가지가 모두 없어졌고, 더 자세한 원인은 확인하지 않았다 | 팔꿈치를 더 굽힌 자세로 바꾸고 모두 다시 평가했다 |

남은 것: 실제 팔에서는 확인하지 않았다. 이 시뮬레이션에는 모터의 지연과 힘 센서의 노이즈가 없다.

### 실행 방법

```bash
bash teleop_eval/fetch_allex_model.sh
export MUJOCO_GL=egl
python reinforcement_learning/measure_allex_torque_control.py --allex-scene teleop_eval/external/allex_model/mjcf/scene.xml --output-directory outputs/torque_control
python reinforcement_learning/evaluate_reach_policy_with_torque_controller.py --policy-directory results/2026-12-24/reach_ppo --output-directory outputs/torque_control
python reinforcement_learning/render_torque_control_videos.py --allex-scene teleop_eval/external/allex_model/mjcf/scene.xml --policy-directory results/2026-12-24/reach_ppo --output-directory outputs/torque_control
```

## 장면과 과제 환경의 결과

2026-12-23에 데스크톱에서 확인한 값이다. 화면 기록과 이미지, 영상은 [`results/2026-12-23/`](../results/README.md)에 있다.

| 확인한 것 | 결과 |
|---|---|
| 테스트 | 13개 통과 |
| 물리 계산의 속도 | 1초에 184,734스텝(실제 시간의 923.7배). 팔이 가만히 있는 장면에서 측정한 값이다 |
| 화면 없이 렌더링하기 | egl, osmesa, glfw 모두 됨 |
| MuJoCo의 창 | 15초 동안 열렸고, 팔이 움직이는 모습이 보였다 |
| 과제 환경의 테스트 | 33개 통과(판정 9개, 환경 24개) |
| Gymnasium의 환경 검사(check_env) | 통과 |
| 제어 스텝의 계산 속도 | 1초에 15,030번(실제 시간의 501.0배). 무작위 목표로 팔을 움직이며 측정한 값이다 |
| 자동 판정 | 블록을 상자 위에서 떨어뜨리면 0.13초에 "상자 안"이 되고 1.10초에 성공으로 끝난다. 상자 옆에 떨어뜨리거나 팔을 무작위로 움직이면 "상자 안"이 되지 않는다 |

관절을 하나씩 움직인 영상: [`joints_one_by_one.mp4`](../results/2026-12-23/joints_one_by_one.mp4)

자동 판정의 3가지 경우를 이어서 보여 주는 영상: [`judgment_of_the_block.mp4`](../results/2026-12-23/judgment_of_the_block.mp4)
