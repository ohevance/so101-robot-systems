#!/usr/bin/env bash
# 학습한 모델을 실제 팔에서 돌려 보고, 시도마다 성공과 실패를 적어 성공률을 냅니다. 팔이 스스로 움직입니다.
#   - 시도 한 번 = 블록을 정해진 자리에 놓음 → 모델이 팔을 움직임(LeRobot의 lerobot-rollout, 최대 40초) → 팔이 시작 자세로 돌아옴
#     → 블록이 상자 안에 들어갔는지 사람이 보고 y 또는 n을 입력.
#   - 모델은 이 PC의 ~/so101_models 에서 Jetson의 ~/so101_models 로 복사한 뒤 Jetson의 GPU로 돌립니다.
#   - 결과: results/eval_<모델>_<시각>.tsv(시도마다 한 줄)와 성공률, 윌슨 95% 구간, 자리별 성공 수.
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널.
# 쓰는 법: bash so101_eval_run.sh [스텝|last] [시도 수]      (기본: 가장 최근에 내려받은 체크포인트, 20번)
# 지우는 것: 없습니다. Jetson에 남기는 것: ~/so101_models/<모델 이름>(모델 복사본), ~/so101_models/torch_cache(영상 백본 가중치).
BASE_JOB_NAME="act_so101_block_in_box_v1"
# 학습을 여러 회차 했으면(이름 끝의 _r2, _r3) 체크포인트를 내려받은 것 가운데 가장 나중 회차를 씁니다.
# 다른 회차를 쓰려면: SO101_EVAL_TRAINING=<학습 이름> bash so101_eval_run.sh ...
JOB_NAME="${SO101_EVAL_TRAINING-}"
if [ -z "$JOB_NAME" ]; then
  JOB_NAME="$(
    ls "$HOME/so101_models" 2> /dev/null | sed -n "s/^\(${BASE_JOB_NAME}\(_r[0-9][0-9]*\)\{0,1\}\)\$/\1/p" | while IFS= read -r name; do
      if ls "$HOME/so101_models/$name" 2> /dev/null | grep -q -E '^[0-9]+$'; then
        printf '%s %s\n' "$(printf '%s\n' "$name" | awk -v base="$BASE_JOB_NAME" '{ print ($0 == base) ? 1 : substr($0, length(base) + 3) + 0 }')" "$name"
      fi
    done | sort -n | tail -n 1 | cut -d' ' -f2-
  )"
  [ -n "$JOB_NAME" ] || JOB_NAME="$BASE_JOB_NAME"
fi
case "$JOB_NAME" in '' | *[!A-Za-z0-9_]*) echo "멈춤: 학습 이름에는 영문자, 숫자, 밑줄만 씁니다. 실행한 것은 없습니다."; exit 1 ;; esac
BLOCK_PLACES=5
ROLLOUT_SECONDS=40
TARGET_CONTROL_RATE_HZ=30   # jetson_launch.py가 lerobot-rollout에 주는 --fps 값과 같습니다
wanted_step="${1-last}"
trials="${2-20}"
case "$wanted_step" in last) ;; '' | *[!0-9]*) echo "멈춤: 스텝은 숫자로 적습니다(예: 20000). 실행한 것은 없습니다."; exit 1 ;; esac
case "$trials" in '' | *[!0-9]* | 0) echo "멈춤: 시도 수는 1 이상의 숫자로 적습니다. 실행한 것은 없습니다."; exit 1 ;; esac
models_folder="$HOME/so101_models/$JOB_NAME"
if [ "$wanted_step" = "last" ]; then
  checkpoint_name="$(ls "$models_folder" 2> /dev/null | grep -E '^[0-9]+$' | sort -n | tail -n 1)"
else
  checkpoint_name="$(ls "$models_folder" 2> /dev/null | grep -E '^[0-9]+$' | awk -v wanted="$wanted_step" '$1 + 0 == wanted + 0 { print; exit }')"
fi
if [ -z "$checkpoint_name" ] || [ ! -f "$models_folder/$checkpoint_name/pretrained_model/config.json" ]; then
  echo "멈춤: 이 PC에 그 체크포인트가 없습니다(~/so101_models/$JOB_NAME). 먼저 bash ~/so101_state/so101_train_run.sh fetch 로 내려받습니다. 실행한 것은 없습니다."
  exit 1
fi
model_name="${JOB_NAME}_$checkpoint_name"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jetson_connect.sh"
for needed in eval_summary.py rollout_guide.sh roles_from_state.py; do
  [ -s "$KIT/$needed" ] || stop "준비물의 파일($needed)이 없습니다. zip을 다시 받아 실행합니다. Jetson에서 실행한 것은 없습니다."
done
source "$KIT/rollout_guide.sh"
roles="$(python3 -I "$KIT/roles_from_state.py" "$RESULTS" 2>&1)" || stop "어느 보드가 팔로워의 것인지 정하지 못했습니다($(printf '%s' "$roles" | tail -n 1 | cut -c1-200)). Jetson에서 실행한 것은 없습니다."
follower_by_id="$(printf '%s\n' "$roles" | sed -n 's/^follower //p')"
case "$follower_by_id" in '' | *[!A-Za-z0-9_.-]*) stop "팔로워 보드의 이름을 읽지 못했습니다. Jetson에서 실행한 것은 없습니다." ;; esac
stamp="$(date '+%Y%m%d_%H%M%S')"
trials_file="$RESULTS/eval_${model_name}_$stamp.tsv"

# 1. 모델을 Jetson으로 복사합니다(이미 같은 파일이 있으면 건너뜁니다).
( cd "$models_folder/$checkpoint_name" && find pretrained_model -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/eval_local_hashes.txt"
ssh "${ssh_options[@]}" "$jetson_user@$address" "cd so101_models/$model_name 2> /dev/null && find pretrained_model -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum" > "$WORK/eval_remote_hashes.txt" 2> /dev/null
if cmp -s "$WORK/eval_local_hashes.txt" "$WORK/eval_remote_hashes.txt"; then
  echo "모델 $model_name 은 이미 Jetson에 있습니다(해시 같음)."
else
  echo "모델 $model_name 을 Jetson으로 복사합니다($(du -sm "$models_folder/$checkpoint_name/pretrained_model" | cut -f1)MB)."
  tar -C "$models_folder/$checkpoint_name" -cf - pretrained_model | ssh "${ssh_options[@]}" "$jetson_user@$address" "mkdir -p so101_models/$model_name && tar -C so101_models/$model_name -xf -" 2> "$WORK/eval_copy_error.txt"
  ssh "${ssh_options[@]}" "$jetson_user@$address" "cd so101_models/$model_name && find pretrained_model -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum" > "$WORK/eval_remote_hashes.txt" 2>> "$WORK/eval_copy_error.txt"
  cmp -s "$WORK/eval_local_hashes.txt" "$WORK/eval_remote_hashes.txt" || stop "모델 복사 뒤 해시가 다릅니다: $(tail -n 1 "$WORK/eval_copy_error.txt" | mask | cut -c1-200). 팔은 움직이지 않았습니다."
  echo "복사했습니다. 두 쪽의 해시가 같습니다."
fi

echo "모델 $model_name 을 실제 팔에서 ${trials}번 돌려 봅니다. 팔이 스스로 움직입니다."
echo "  시도 한 번: 블록을 화면이 말하는 자리에 놓고 Enter → 준비(20~40초) → 팔이 움직임(최대 ${ROLLOUT_SECONDS}초) → 시작 자세로 돌아옴 → y 또는 n 입력"
echo "  성공의 기준: 팔이 멈췄을 때 블록이 상자 안에 있음."
echo "  시작 전: 팔로워를 기록할 때와 같은 접힌 자세로 둡니다. 리더 팔은 쓰지 않습니다. 손과 다른 물건은 팔이 닿는 곳에서 치웁니다."
echo "  시도마다: 상자를 비우고, 블록은 하나만 자리 사진의 번호에 맞춰 놓습니다. 팔은 손대지 않습니다(끝나면 시작 자세로 돌아옵니다)."
echo "  이상하게 움직이면 Ctrl+C: 팔이 시작 자세로 돌아간 뒤 멈춥니다. 급하면 팔로워의 전원 어댑터를 뽑습니다(팔이 내려앉으니 손으로 받칩니다)."
: > "$trials_file"
trial=1
stopped_early=no
while [ "$trial" -le "$trials" ]; do
  place=$(((trial - 1) % BLOCK_PLACES + 1))
  echo
  read -r -p "[시도 $trial/$trials · 블록 자리 ${place}번] 상자를 비우고 블록을 ${place}번 자리에 놓았으면 Enter(그만하려면 q 입력 후 Enter): " answer || { stopped_early=yes; break; }
  case "$answer" in q | Q | ㅂ) stopped_early=yes; break ;; esac
  session_file="$RESULTS/eval_${model_name}_${stamp}_trial_$trial.txt"
  started_at="$(date +%s)"
  ssh -t "${ssh_options[@]}" "$jetson_user@$address" "SO101_ACTION=rollout SO101_MODEL_NAME=$model_name SO101_ROLLOUT_SECONDS=$ROLLOUT_SECONDS SO101_FOLLOWER_BY_ID=$follower_by_id python3 -I -c \"$launcher_starter\"" 2>&1 | tee "$WORK/eval_session.txt" | sed -u -E $'s/\x1B\\[[0-9;?]*[A-Za-z]//g' | guide_the_rollout "$ROLLOUT_SECONDS"
  session_exit_code="${PIPESTATUS[0]}"
  seconds_taken=$(( $(date +%s) - started_at ))
  readable < "$WORK/eval_session.txt" | mask > "$session_file"
  control_rate="$(grep -a 'effective cadence' "$session_file" | sed -n 's/.*effective cadence: *\([0-9.]*\) Hz.*/\1/p' | tail -n 1)"
  if ! grep -a -q 'Base strategy control loop started' "$session_file"; then
    echo "이번 시도는 팔이 움직이기 전에 끝났습니다(종료 값 $session_exit_code). 마지막 줄들:"
    tail -n 6 "$session_file" | cut -c1-300
    read -r -p "같은 시도를 다시 하려면 Enter, 그만하려면 q 입력 후 Enter: " answer || { stopped_early=yes; break; }
    case "$answer" in q | Q | ㅂ) stopped_early=yes; break ;; esac
    continue
  fi
  if [ -n "$control_rate" ]; then echo "  제어 주기: 평균 ${control_rate} Hz(목표 ${TARGET_CONTROL_RATE_HZ} Hz)"; fi
  outcome=""
  while [ -z "$outcome" ]; do
    read -r -p "블록이 상자 안에 있습니까? y(성공) / n(실패) / r(이 시도를 세지 않고 다시): " answer || { answer="q"; }
    case "$answer" in
      y | Y | ㅛ) outcome="success" ;;
      n | N | ㅜ) outcome="failure" ;;
      r | R | ㄱ) outcome="again" ;;
      q | Q | ㅂ) outcome="stop" ;;
      *) echo "  y, n, r 가운데 하나를 입력합니다." ;;
    esac
  done
  if [ "$outcome" = "stop" ]; then stopped_early=yes; break; fi
  if [ "$outcome" = "again" ]; then echo "  이 시도는 세지 않습니다. 같은 자리에서 다시 합니다."; continue; fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$trial" "$place" "$outcome" "$seconds_taken" "${control_rate:--}" >> "$trials_file"
  trial=$((trial + 1))
done

{
  echo "== 확인"
  echo "실제 팔 평가 ($(date '+%m-%d %H:%M'), 모델 $model_name, 계획한 시도 $trials, 한 시도 최대 ${ROLLOUT_SECONDS}초, 중간에 그만둠 $stopped_early, Jetson 사용자 이름과 주소는 가려 찍음)"
  if [ -s "$trials_file" ]; then
    python3 -I "$KIT/eval_summary.py" "$trials_file"
    echo "trial place outcome seconds control_rate_hz"
    tr '\t' ' ' < "$trials_file"
  else
    echo "끝까지 간 시도가 없습니다."
  fi
  echo "== 끝"
} | tee "$WORK/last_result.txt"
if copy_to_windows_clipboard "$WORK/last_result.txt"; then
  echo "위의 '== 확인'부터 '== 끝'까지를 윈도우 클립보드에 넣었습니다. 채팅 창에서 Ctrl+V로 붙여넣으면 됩니다."
fi
