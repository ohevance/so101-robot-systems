#!/usr/bin/env bash
# 빌린 GPU 서버에서 ACT 모델을 학습합니다. 서버에는 Hugging Face 로그인을 넣지 않고, 데이터셋과 모델은 이 PC와 직접 주고받습니다.
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널.
# 쓰는 법:
#   bash so101_train_run.sh go [스텝 수]        Jetson의 데이터셋을 이 PC로 복사 → 서버 설치 → 데이터셋 올리기 → 학습 시작(처음 한 번)
#   bash so101_train_run.sh status              진행(스텝, loss, 속도, 남은 시간, 저장된 체크포인트)을 읽습니다
#   bash so101_train_run.sh fetch [스텝]         체크포인트와 기록을 이 PC의 ~/so101_models 로 내려받습니다(스텝을 안 적으면 가장 최근 것)
#   bash so101_train_run.sh stop                학습을 멈춥니다(저장된 체크포인트는 남습니다)
#   bash so101_train_run.sh again [스텝 수]      학습을 새 회차로 다시 시작합니다(앞 회차가 멈췄거나 끝났을 때. 앞 회차의 기록과 체크포인트는 그대로 남고,
#                                               새 회차의 이름 끝에 _r2, _r3 이 붙습니다). status, fetch, stop 은 가장 나중 회차를 읽습니다
#   bash so101_train_run.sh forget              적어 둔 접속 정보와 복사한 키 파일을 지웁니다(서버를 바꿀 때)
#   따로 하나씩: setup | upload | start [스텝 수]
# 학습에서 빼는 시범: 본 기록 전에 찍힌 0~5번(끝내는 방식이 다르거나 팔이 움직이지 않음)과, 마지막 검사에서 문제가 나온 시범.
# 지우는 것: forget 만 이 PC의 train_server.txt, train_key.pem, out/train_known_hosts 를 지웁니다. 서버에서는 아무것도 지우지 않습니다.
DATASET_NAME="so101_block_in_box_v1"
DEFAULT_STEPS=60000
SAVE_EVERY_STEPS=10000
LOG_EVERY_STEPS=200
EPISODES_NEVER_USED="0 1 2 3 4 5"
POLL_SECONDS="${SO101_POLL_SECONDS-10}"                    # 설치 진행을 다시 읽는 간격
FIRST_STATUS_SECONDS="${SO101_FIRST_STATUS_SECONDS-120}"   # 학습을 시작한 뒤 첫 진행을 읽기까지 기다리는 시간
# 16비트 혼합 연산(--accelerator.mixed_precision=fp16): auto 는 GPU가 T4일 때만 켭니다(T4의 32비트 연산은 11월 17일에
# 초당 1.81스텝이었고, 오늘 안에 평가까지 하기에는 느립니다). no 또는 fp16 으로 주면 그대로 따릅니다.
MIXED_PRECISION="${SO101_TRAIN_MIXED_PRECISION-auto}"
command_name="${1-}"
case "$command_name" in
  go | setup | upload | start | again | status | fetch | stop | forget) ;;
  *) echo "멈춤: 쓰는 법: bash so101_train_run.sh go [스텝 수] | status | fetch [스텝] | stop | again [스텝 수] | forget (따로: setup | upload | start [스텝 수]). 실행한 것은 없습니다."; exit 1 ;;
esac
KIT_OF_THIS_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$command_name" = "forget" ]; then
  rm -f "$KIT_OF_THIS_SCRIPT/train_server.txt" "$KIT_OF_THIS_SCRIPT/train_key.pem" "$KIT_OF_THIS_SCRIPT/out/train_known_hosts"
  echo "적어 둔 학습 서버 접속 정보와 복사한 키 파일을 지웠습니다. 서버에서 지운 것은 없습니다."
  exit 0
fi
steps="$DEFAULT_STEPS"
case "$command_name" in go | start | again) steps="${2-$DEFAULT_STEPS}" ;; esac
case "$steps" in '' | *[!0-9]*) echo "멈춤: 스텝 수는 숫자로 적습니다. 실행한 것은 없습니다."; exit 1 ;; esac
wanted_step="last"
if [ "$command_name" = "fetch" ]; then wanted_step="${2-last}"; fi
case "$wanted_step" in last) ;; '' | *[!0-9]*) echo "멈춤: 스텝은 숫자로 적습니다(예: 20000). 실행한 것은 없습니다."; exit 1 ;; esac
source "$KIT_OF_THIS_SCRIPT/train_connect.sh"
for needed in train_server_setup.sh train_server_status.sh train_read_one_frame.py train_status_text.py; do
  [ -s "$KIT/$needed" ] || stop "준비물의 파일($needed)이 없습니다. zip을 다시 받아 실행합니다. 서버에서 실행한 것은 없습니다."
done
stamp="$(date '+%Y%m%d_%H%M%S')"
BASE_JOB_NAME="act_$DATASET_NAME"
job_name="$BASE_JOB_NAME"   # 첫 회차의 이름. 다시 시작한 회차는 끝에 _r2, _r3 ... 이 붙습니다
report="$WORK/train_report.txt"
: > "$report"
note() { printf '%s\n' "$*" >> "$report"; }   # 결과 구역에 들어갈 줄
finish() {   # finish <제목>: 결과 구역을 찍고 클립보드에 넣은 뒤 끝냅니다
  {
    echo "== 확인"
    echo "$1 ($(date '+%m-%d %H:%M'), 서버 주소는 가려 찍음)"
    mask_server < "$report" | cut -c1-500
    echo "== 끝"
  } | tee "$WORK/last_result.txt"
  cp "$WORK/last_result.txt" "$RESULTS/train_${command_name}_$stamp.txt"
  if copy_to_windows_clipboard "$WORK/last_result.txt"; then
    echo "위의 '== 확인'부터 '== 끝'까지를 윈도우 클립보드에 넣었습니다. 채팅 창에서 Ctrl+V로 붙여넣으면 됩니다."
  fi
  exit "${2-0}"
}

run_number_of() {   # run_number_of <학습 이름>: 회차 번호(첫 회차는 1)
  printf '%s\n' "$1" | awk -v base="$BASE_JOB_NAME" '{ print ($0 == base) ? 1 : substr($0, length(base) + 3) + 0 }'
}

training_names_on_server() {   # 서버에 시작 기록(.started)이 있는 학습 이름을 회차 순서로 찍습니다
  on_server "ls so101_train 2> /dev/null" 2> /dev/null \
    | sed -n "s/^\(${BASE_JOB_NAME}\(_r[0-9][0-9]*\)\{0,1\}\)\.started\$/\1/p" \
    | while IFS= read -r name; do printf '%s %s\n' "$(run_number_of "$name")" "$name"; done \
    | sort -n | cut -d' ' -f2-
}

training_is_running() {   # training_is_running <학습 이름>
  on_server "grep -a -q lerobot-train /proc/\$(cat so101_train/$1.pid 2> /dev/null)/cmdline 2> /dev/null" 2> /dev/null
}

use_the_newest_training() {   # status, fetch, stop 이 읽을 학습을 정합니다: 서버에서 가장 나중에 시작한 회차
  local newest
  newest="$(training_names_on_server | tail -n 1)"
  if [ -z "$newest" ]; then
    note "$command_name: no training was started on the server yet"
    return 1
  fi
  job_name="$newest"
}

episodes_left_out() {   # 학습에서 뺄 시범 번호를 쉼표로 이어 찍습니다
  local newest_check
  newest_check="$(ls -t "$RESULTS"/check_"${DATASET_NAME}"_*.txt 2> /dev/null | head -n 1)"
  {
    printf '%s\n' $EPISODES_NEVER_USED
    if [ -n "$newest_check" ]; then
      sed -n 's/^RESULT episode \([0-9][0-9]*\) .* problems \(.*\)$/\1 \2/p' "$newest_check" | awk '$2 != "none" { print $1 }'
    fi
  } | sort -n -u | paste -s -d, -
}

do_copy() {   # Jetson의 데이터셋을 이 PC로 복사합니다(so101_fetch_run.sh). 그 스크립트의 결과 줄을 이 결과 구역에 옮겨 적습니다
  echo "[1/4] Jetson에 기록한 데이터셋을 이 PC로 복사합니다."
  [ -s "$KIT/so101_fetch_run.sh" ] || { note "copy: the file so101_fetch_run.sh is missing"; return 1; }
  SO101_CALLED_BY_ANOTHER_SCRIPT=yes bash "$KIT/so101_fetch_run.sh" "$DATASET_NAME" 2>&1 | tee "$WORK/train_copy_output.txt" | sed -u -e 's/^== 확인$/-- 복사 결과/' -e 's/^== 끝$/--/'
  sed -n '/^== 확인/,/^== 끝/p' "$WORK/train_copy_output.txt" | grep -v '^== ' | sed 's/^/copy: /' | cut -c1-300 >> "$report"
  if ! grep -q '해시 비교: 모든 파일이 같습니다.' "$WORK/train_copy_output.txt"; then
    note "copy: NOT COMPLETE: $(tail -n 2 "$WORK/train_copy_output.txt" | tr '\n' ' ' | cut -c1-300)"
    return 1
  fi
}

do_setup() {
  echo "[2/4] 서버에 LeRobot 0.7.0을 설치하고 GPU를 시험합니다(11월 17일에는 4분쯤 걸렸습니다)."
  on_server "mkdir -p so101_train && cat > so101_train/setup.sh && (nohup bash so101_train/setup.sh > so101_train/setup.log 2>&1 < /dev/null &) && echo setup_started" < "$KIT/train_server_setup.sh" > "$WORK/train_setup_start.txt" 2>&1
  if ! grep -a -q setup_started "$WORK/train_setup_start.txt"; then
    note "setup: could not start: $(tail -n 1 "$WORK/train_setup_start.txt" | cut -c1-200)"
    return 1
  fi
  local shown=0 total
  for _ in $(seq 1 240); do
    sleep "$POLL_SECONDS"
    on_server "grep -a '^RESULT ' so101_train/setup.log" > "$WORK/train_setup_lines.txt" 2> /dev/null
    total="$(wc -l < "$WORK/train_setup_lines.txt")"
    if [ "$total" -gt "$shown" ]; then
      sed -n "$((shown + 1)),${total}p" "$WORK/train_setup_lines.txt" | sed 's/^RESULT /  진행: /' | mask_server | cut -c1-300
      shown="$total"
    fi
    grep -a -q -E '^RESULT (setup_done|setup_failed)' "$WORK/train_setup_lines.txt" && break
  done
  sed 's/^RESULT /setup: /' "$WORK/train_setup_lines.txt" >> "$report"
  if ! grep -a -q '^RESULT setup_done' "$WORK/train_setup_lines.txt"; then
    note "setup: NOT FINISHED. last lines of the server's records:"
    on_server "tail -n 6 so101_train/setup.log; tail -n 4 so101_train/pip_install.log 2> /dev/null" 2>&1 | cut -c1-300 >> "$report"
    return 1
  fi
}

do_upload() {
  local local_folder="$HOME/so101_data/ohevance/$DATASET_NAME" upload_exit_codes
  if [ ! -f "$local_folder/meta/info.json" ]; then
    note "upload: the copy of the dataset is not on this PC (~/so101_data/ohevance/$DATASET_NAME). Run first: bash ~/so101_state/so101_fetch_run.sh"
    return 1
  fi
  ( cd "$local_folder" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/train_local_hashes.txt"
  echo "[3/4] 데이터셋 $DATASET_NAME 을 서버로 보냅니다(파일 $(wc -l < "$WORK/train_local_hashes.txt")개, $(du -sm "$local_folder" | cut -f1)MB)."
  tar -C "$HOME/so101_data/ohevance" -cf - "$DATASET_NAME" | on_server "mkdir -p so101_data/ohevance && tar -C so101_data/ohevance -xf -" 2> "$WORK/train_upload_error.txt"
  upload_exit_codes="${PIPESTATUS[0]}/${PIPESTATUS[1]}"
  on_server "cd so101_data/ohevance/$DATASET_NAME && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum" > "$WORK/train_remote_hashes.txt" 2>> "$WORK/train_upload_error.txt"
  note "upload: dataset $DATASET_NAME exit_codes $upload_exit_codes files_here $(wc -l < "$WORK/train_local_hashes.txt") files_on_server $(wc -l < "$WORK/train_remote_hashes.txt") megabytes $(du -sm "$local_folder" | cut -f1)"
  if ! cmp -s "$WORK/train_local_hashes.txt" "$WORK/train_remote_hashes.txt"; then
    note "upload: HASHES DIFFER. first lines of the difference:"
    diff "$WORK/train_local_hashes.txt" "$WORK/train_remote_hashes.txt" | head -n 6 | cut -c1-200 >> "$report"
    tail -n 3 "$WORK/train_upload_error.txt" | cut -c1-300 >> "$report"
    return 1
  fi
  note "upload: every file has the same sha256 on both sides"
  echo "  올린 데이터셋을 서버에서 한 번 읽어 봅니다(첫 프레임과 마지막 프레임의 영상 디코딩)."
  on_server "cat > so101_train/read_one_frame.py && source \$HOME/miniforge3/etc/profile.d/conda.sh && conda activate lerobot && source \$HOME/so101_train/environment.sh && python so101_train/read_one_frame.py ohevance/$DATASET_NAME \$HOME/so101_data/ohevance/$DATASET_NAME" < "$KIT/train_read_one_frame.py" > "$WORK/train_read_test.txt" 2>&1
  if grep -a -q '^RESULT read_one_frame ok' "$WORK/train_read_test.txt"; then
    grep -a '^RESULT read_one_frame ok' "$WORK/train_read_test.txt" | sed 's/^RESULT /upload: /' >> "$report"
  else
    note "upload: READING THE DATASET ON THE SERVER FAILED. last lines:"
    tail -n 8 "$WORK/train_read_test.txt" | cut -c1-300 >> "$report"
    return 1
  fi
}

do_start() {   # do_start <first|again>: first 는 서버에 학습이 없을 때만 시작하고, again 은 앞 회차가 돌고 있지 않을 때 새 회차를 시작합니다
  local how="$1" newest left_out mixed_precision_argument="" mixed_precision="$MIXED_PRECISION" gpu_name
  newest="$(training_names_on_server | tail -n 1)"
  if [ -n "$newest" ] && training_is_running "$newest"; then
    note "start: a training is running on the server now ($newest). Nothing was started. Read it with: bash ~/so101_state/so101_train_run.sh status   Stop it with: bash ~/so101_state/so101_train_run.sh stop"
    return 1
  fi
  if [ -z "$newest" ]; then
    job_name="$BASE_JOB_NAME"
  elif [ "$how" = "again" ]; then
    job_name="${BASE_JOB_NAME}_r$(($(run_number_of "$newest") + 1))"
  else
    note "start: a training was already started on the server ($newest) and is not running now. Nothing was started. Read it with: bash ~/so101_state/so101_train_run.sh status   Start a new run next to it with: bash ~/so101_state/so101_train_run.sh again"
    return 1
  fi
  left_out="$(episodes_left_out)"
  gpu_name="$(on_server "nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1" 2> /dev/null)"
  if [ "$mixed_precision" = "auto" ]; then
    case "$gpu_name" in *T4*) mixed_precision="fp16" ;; *) mixed_precision="no" ;; esac
  fi
  if [ "$mixed_precision" = "fp16" ]; then mixed_precision_argument="--accelerator.mixed_precision=fp16"; fi
  if ! on_server "test -f so101_train/environment.sh" 2> /dev/null; then note "start: the setup is not finished on the server"; return 1; fi
  if ! on_server "test -f so101_data/ohevance/$DATASET_NAME/meta/info.json" 2> /dev/null; then note "start: the dataset is not on the server"; return 1; fi
  if ! on_server "test ! -e so101_train/$job_name" 2> /dev/null; then
    note "start: a folder of the same name is already on the server (so101_train/$job_name). Nothing was started."
    return 1
  fi
  if [ "$command_name" = "go" ]; then printf '%s' "[4/4] "; fi
  echo "학습을 시작합니다($job_name, ${steps}스텝, ${SAVE_EVERY_STEPS}스텝마다 저장, 빼는 시범: $left_out, 16비트 혼합 연산: $mixed_precision)."
  on_server "cat > so101_train/start_$job_name.sh && bash so101_train/start_$job_name.sh" > "$WORK/train_start.txt" 2>&1 <<REMOTE
source "\$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate lerobot
source "\$HOME/so101_train/environment.sh"
cd "\$HOME/so101_train"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$job_name.started"
echo "$steps" > "$job_name.steps"
echo "$left_out" > "$job_name.left_out"
nohup lerobot-train --dataset.repo_id=ohevance/$DATASET_NAME --dataset.root="\$HOME/so101_data/ohevance/$DATASET_NAME" --dataset.exclude_episodes="[$left_out]" --policy.type=act --policy.device=cuda --policy.push_to_hub=false --output_dir="\$HOME/so101_train/$job_name" --job_name=$job_name --steps=$steps --save_freq=$SAVE_EVERY_STEPS --log_freq=$LOG_EVERY_STEPS --batch_size=8 $mixed_precision_argument > "$job_name.log" 2>&1 < /dev/null &
echo \$! > "$job_name.pid"
(while grep -a -q lerobot-train "/proc/\$(cat "$job_name.pid")/cmdline" 2> /dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 >> "$job_name.gpu_memory.log"; sleep 30; done) > /dev/null 2>&1 < /dev/null &
echo "training_started pid \$(cat "$job_name.pid")"
REMOTE
  if ! grep -a -q training_started "$WORK/train_start.txt"; then
    note "start: could not start: $(tail -n 2 "$WORK/train_start.txt" | tr '\n' ' ' | cut -c1-300)"
    return 1
  fi
  note "start: $job_name steps $steps save_every $SAVE_EVERY_STEPS batch_size 8 mixed_precision $mixed_precision (asked: $MIXED_PRECISION, gpu: $gpu_name) episodes_left_out $left_out"
  echo "  시작했습니다. ${FIRST_STATUS_SECONDS}초 뒤 첫 진행을 읽습니다. 이 창을 닫아도 서버의 학습은 계속됩니다."
  sleep "$FIRST_STATUS_SECONDS"
}

do_status() {
  on_server "bash -s -- $job_name" < "$KIT/train_server_status.sh" > "$WORK/train_status.txt" 2>&1
  if ! grep -a -q '^STEPS ' "$WORK/train_status.txt"; then
    note "status: could not read the training on the server: $(tail -n 1 "$WORK/train_status.txt" | cut -c1-200)"
    return 1
  fi
  python3 -I "$KIT/train_status_text.py" "$WORK/train_status.txt" "$LOG_EVERY_STEPS" | sed 's/^/status: /' >> "$report"
}

do_fetch() {
  local checkpoint_name destination fetch_exit_codes
  if [ "$wanted_step" = "last" ]; then
    checkpoint_name="$(on_server "ls so101_train/$job_name/checkpoints 2> /dev/null | grep -E '^[0-9]+\$' | sort -n | tail -n 1" 2> /dev/null)"
  else
    checkpoint_name="$(on_server "ls so101_train/$job_name/checkpoints 2> /dev/null | grep -E '^[0-9]+\$'" 2> /dev/null | awk -v wanted="$wanted_step" '$1 + 0 == wanted + 0 { print; exit }')"
  fi
  case "$checkpoint_name" in
    '' | *[!0-9]*) note "fetch: that checkpoint is not on the server (asked for: $wanted_step). Nothing was fetched."; return 1 ;;
  esac
  destination="$HOME/so101_models/$job_name/$checkpoint_name"
  mkdir -p "$destination" "$HOME/so101_models/$job_name/records" || { note "fetch: could not make the folder on this PC"; return 1; }
  on_server "cd so101_train/$job_name/checkpoints/$checkpoint_name && find pretrained_model -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum" > "$WORK/train_fetch_remote_hashes.txt" 2> "$WORK/train_fetch_error.txt"
  on_server "tar -C so101_train/$job_name/checkpoints/$checkpoint_name -cf - pretrained_model" 2>> "$WORK/train_fetch_error.txt" | tar -C "$destination" -xf -
  fetch_exit_codes="${PIPESTATUS[0]}/${PIPESTATUS[1]}"
  ( cd "$destination" && find pretrained_model -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/train_fetch_local_hashes.txt"
  on_server "cd so101_train && tar -cf - setup.log pip_freeze.txt environment.sh $job_name.log $job_name.started $job_name.steps $job_name.left_out $job_name.gpu_memory.log start_$job_name.sh convolution_*.log 2> /dev/null" 2>> "$WORK/train_fetch_error.txt" | tar -C "$HOME/so101_models/$job_name/records" -xf - 2> /dev/null
  note "fetch: training $job_name checkpoint $checkpoint_name exit_codes $fetch_exit_codes files $(wc -l < "$WORK/train_fetch_local_hashes.txt") megabytes $(du -sm "$destination" | cut -f1) records $(ls "$HOME/so101_models/$job_name/records" | wc -l)"
  if [ -s "$WORK/train_fetch_remote_hashes.txt" ] && cmp -s "$WORK/train_fetch_remote_hashes.txt" "$WORK/train_fetch_local_hashes.txt"; then
    note "fetch: every file has the same sha256 on both sides"
  else
    note "fetch: HASHES DIFFER"
    tail -n 3 "$WORK/train_fetch_error.txt" | cut -c1-300 >> "$report"
    return 1
  fi
  note "fetch: on this PC at ~/so101_models/$job_name/$checkpoint_name/pretrained_model"
  ( cd "$destination" && ls -l pretrained_model | awk 'NR > 1 { print "fetch:   " $5 " " $9 }' ) >> "$report"
}

do_stop() {
  on_server "cd so101_train && kill \$(cat $job_name.pid) 2> /dev/null; sleep 3; (grep -a -q lerobot-train /proc/\$(cat $job_name.pid)/cmdline 2> /dev/null && echo STILL_RUNNING || echo STOPPED); echo checkpoints \$(ls $job_name/checkpoints 2> /dev/null | grep -E '^[0-9]+\$' | tr '\n' ' ')" > "$WORK/train_stop.txt" 2>&1
  sed 's/^/stop: /' "$WORK/train_stop.txt" | cut -c1-300 >> "$report"
}

case "$command_name" in
  go) do_copy && do_setup && do_upload && do_start first && do_status; finish "학습: 복사, 서버 설치, 올리기, 학습 시작" $? ;;
  setup) do_setup; finish "학습 서버: 설치" $? ;;
  upload) do_upload; finish "학습 서버: 데이터셋 올리기" $? ;;
  start) do_start first && do_status; finish "학습 서버: 학습 시작" $? ;;
  again) do_start again && do_status; finish "학습 서버: 새 회차로 다시 시작" $? ;;
  status) use_the_newest_training && do_status; finish "학습 서버: 진행" $? ;;
  fetch) use_the_newest_training && do_fetch; finish "학습 서버: 체크포인트 내려받기" $? ;;
  stop) use_the_newest_training && do_stop; finish "학습 서버: 학습 멈춤" $? ;;
esac
