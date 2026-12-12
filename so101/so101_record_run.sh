#!/usr/bin/env bash
# 리더로 팔로워를 조작하면서 시범을 기록합니다(LeRobot의 lerobot-record를 Jetson의 컨테이너에서 실행). 팔이 움직입니다.
#   - 기록이 끝나면 같은 데이터셋을 읽기 전용으로 검사하고(dataset_check.py), 기록 중의 제어 주기와 함께 찍습니다.
#   - Jetson에 남기는 것: ~/so101/ohevance/<데이터셋 이름> 폴더(기록한 시범). 컨테이너는 끝나면 지워집니다.
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널.
# 쓰는 법: bash so101_record_run.sh trial          시험 기록 2개(새 이름의 데이터셋에)
#          bash so101_record_run.sh main [개수]    본 기록(기본 10개씩, 같은 데이터셋 so101_block_in_box_v1에 이어 붙임)
#          bash so101_record_run.sh fresh [개수]   본 기록을 1번 자리부터 새로 시작(이미 찍은 것이 있으면 물어본 뒤,
#                                                 지우지 않고 다른 이름으로 옮김). 그다음 회차부터는 main을 씁니다
#          bash so101_record_run.sh check <이름>   기록 없이 검사만
# 지우는 것: 없습니다.
TRIAL_EPISODES=2
MAIN_DATASET_NAME="so101_block_in_box_v1"
MAIN_EPISODES_WANTED=50   # 본 기록의 목표 개수(계획표 D3)
EPISODE_SECONDS=45   # 시범 하나의 최대 길이. [→]로 먼저 끝내는 것이 보통이고, 누르지 않으면 이 시간에 끝납니다
RESET_SECONDS=20     # 키 보호 장치를 넣지 못했을 때만 쓰는 정리 시간(넣었을 때는 [→]를 누를 때까지 기다립니다)
mode="${1-}"
case "$mode" in
  trial) dataset_name="so101_trial_$(date '+%Y%m%d_%H%M%S')"; episodes="$TRIAL_EPISODES" ;;
  main | fresh) dataset_name="$MAIN_DATASET_NAME"; episodes="${2-10}" ;;
  check) dataset_name="${2-}"; episodes=0 ;;
  *) echo "멈춤: 쓰는 법: bash so101_record_run.sh trial | main [개수] | fresh [개수] | check <이름>. 실행한 것은 없습니다."; exit 1 ;;
esac
case "$episodes" in
  '' | *[!0-9]*) echo "멈춤: 개수는 숫자로 적습니다. 실행한 것은 없습니다."; exit 1 ;;
esac
case "$dataset_name" in
  '' | *[!A-Za-z0-9_]*) echo "멈춤: 데이터셋 이름이 비었거나 쓸 수 없는 글자가 들어 있습니다. 실행한 것은 없습니다."; exit 1 ;;
esac
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jetson_connect.sh"
[ -s "$KIT/record_guide.sh" ] || stop "준비물의 파일(record_guide.sh)이 없습니다. zip을 다시 받아 실행합니다. Jetson에서 실행한 것은 없습니다."
source "$KIT/record_guide.sh"
[ -s "$KIT/dataset_check.py" ] || stop "준비물의 파일(dataset_check.py)이 없습니다. zip을 다시 받아 실행합니다. Jetson에서 실행한 것은 없습니다."
check_b64="$(base64 -w0 "$KIT/dataset_check.py")"
stamp="$(date '+%Y%m%d_%H%M%S')"
session_exit_code="-"

if [ "$mode" != "check" ]; then
  roles="$(python3 -I "$KIT/roles_from_state.py" "$RESULTS" 2>&1)" || stop "어느 보드가 어느 팔의 것인지 정하지 못했습니다($(printf '%s' "$roles" | tail -n 1 | cut -c1-200)). bash ~/so101_state/so101_state_run.sh state 로 상태를 다시 읽은 뒤 실행합니다. Jetson에서 실행한 것은 없습니다."
  follower_by_id="$(printf '%s\n' "$roles" | sed -n 's/^follower //p')"
  leader_by_id="$(printf '%s\n' "$roles" | sed -n 's/^leader //p')"
  case "$follower_by_id$leader_by_id" in
    '' | *[!A-Za-z0-9_.-]*) stop "보드 이름을 읽지 못했습니다. Jetson에서 실행한 것은 없습니다." ;;
  esac
  [ -n "$follower_by_id" ] && [ -n "$leader_by_id" ] || stop "보드 이름을 읽지 못했습니다. Jetson에서 실행한 것은 없습니다."

  saved_before="$(ssh "${ssh_options[@]}" "$jetson_user@$address" "sed -n 's/.*\"total_episodes\": *\\([0-9][0-9]*\\).*/\\1/p' so101/ohevance/$dataset_name/meta/info.json 2> /dev/null | head -n 1" 2> /dev/null)"
  case "$saved_before" in '' | *[!0-9]*) saved_before=0 ;; esac
  start_over=no
  if [ "$mode" = "fresh" ] && [ "$saved_before" -gt 0 ]; then
    echo "지금 데이터셋 ${dataset_name}에는 저장된 시범이 ${saved_before}개 있습니다."
    echo "  y를 입력하고 Enter: 그 ${saved_before}개를 지우지 않고 다른 이름으로 옮긴 뒤, 1번 자리부터 새로 찍습니다."
    echo "  그냥 Enter: 옮기지 않고 그 뒤에 이어서 찍습니다."
    read -r -p "y 또는 Enter: " answer || stop "입력을 받지 못했습니다. Jetson에서 실행한 것은 없습니다."
    case "$answer" in
      y | Y) start_over=yes; saved_before=0 ;;
      '') ;;
      *) stop "y도 아니고 빈 입력도 아닙니다($answer). Jetson에서 실행한 것은 없습니다. 한/영이 한글 상태이면 영문으로 바꾼 뒤 다시 실행합니다." ;;
    esac
  fi
  first_place=$((saved_before % BLOCK_PLACES + 1))
  echo "시범 ${episodes}개를 연달아 찍습니다(데이터셋 $dataset_name, 지금까지 저장된 시범 ${saved_before}개). 다 찍으면 스스로 끝납니다."
  echo "  시범 1개의 순서입니다. 단계가 바뀔 때마다 화면이 한글로 알려 줍니다."
  echo "    1) ▶ 기록 중: 블록을 집어 상자에 넣고 팔을 접은 뒤 [→]"
  echo "    2) … 저장 중: 그동안 블록을 꺼내 다음 자리에 놓습니다(이때 누른 키는 받지 않습니다)"
  echo "    3) ■ 준비되면 [→]: 리더를 접힌 자세로 잡고 [→]를 누르면 바로 다음 기록이 시작됩니다"
  echo "  키: [→] 다음으로 · [←] 기록 중인 것을 버리고 다시 찍기 · [Esc] 그만하기(찍은 것은 저장). 글자 키가 아니라 화살표 키를 씁니다."
  echo "  기록이 시작된 뒤에는 Ctrl+C를 누르지 않습니다."
  echo "시작 전: 블록을 ${first_place}번 자리에 놓고, 리더 팔을 팔로워와 같은 접힌 자세로 잡습니다."
  read -r -p "준비되었으면 Enter를 누릅니다(지금은 Ctrl+C로 그만둘 수 있습니다): " _ || stop "입력을 받지 못했습니다. Jetson에서 실행한 것은 없습니다."
  ssh -t "${ssh_options[@]}" "$jetson_user@$address" "SO101_ACTION=record SO101_START_OVER=$start_over SO101_DATASET_NAME=$dataset_name SO101_EPISODES=$episodes SO101_EPISODE_SECONDS=$EPISODE_SECONDS SO101_RESET_SECONDS=$RESET_SECONDS SO101_FOLLOWER_BY_ID=$follower_by_id SO101_LEADER_BY_ID=$leader_by_id python3 -I -c \"$launcher_starter\"" 2>&1 | tee "$WORK/record_session.txt" | sed -u -E $'s/\x1B\\[[0-9;?]*[A-Za-z]//g' | guide_the_recording "$episodes" "$EPISODE_SECONDS" "$RESET_SECONDS"
  session_exit_code="${PIPESTATUS[0]}"
  readable < "$WORK/record_session.txt" | mask > "$RESULTS/record_${dataset_name}_$stamp.txt"
  echo
  echo "기록이 끝났습니다. 데이터셋을 검사합니다(읽기만 함)."
fi

ssh "${ssh_options[@]}" "$jetson_user@$address" "SO101_ACTION=check SO101_DATASET_NAME=$dataset_name SO101_CHECK_B64=$check_b64 python3 -I -c \"$launcher_starter\"" > "$WORK/check_output.txt" 2>&1
check_exit_code=$?
readable < "$WORK/check_output.txt" | mask > "$RESULTS/check_${dataset_name}_$stamp.txt"

check_file="$RESULTS/check_${dataset_name}_$stamp.txt"
saved_now="$(grep -a '^RESULT dataset ' "$check_file" | sed -n 's/.* episodes \([0-9][0-9]*\).*/\1/p' | head -n 1)"
case "$saved_now" in '' | *[!0-9]*) saved_now="" ;; esac
if [ -n "$saved_now" ]; then
  echo "지금까지 저장된 시범: ${saved_now}개."
  if [ "$mode" = "main" ] || [ "$mode" = "fresh" ]; then
    if [ "$saved_now" -lt "$MAIN_EPISODES_WANTED" ]; then
      echo "목표 ${MAIN_EPISODES_WANTED}개까지 $((MAIN_EPISODES_WANTED - saved_now))개 남았습니다. 다음 회차는 이 명령으로 실행합니다: bash ~/so101_state/so101_record_run.sh main"
    else
      echo "목표 ${MAIN_EPISODES_WANTED}개를 채웠습니다. 아래 구역을 채팅에 보내 주세요."
    fi
  fi
fi
{
echo "== 확인"
echo "기록과 검사 ($(date '+%m-%d %H:%M'), 방식 $mode, 데이터셋 $dataset_name, 기록 종료 값 $session_exit_code, 검사 종료 값 $check_exit_code, Jetson 사용자 이름과 주소는 가려 찍음)"
if [ "$mode" != "check" ]; then
  session_file="$RESULTS/record_${dataset_name}_$stamp.txt"
  grep -a '^RESULT ' "$session_file" | grep -a -v -E '^RESULT guard (saving_started|saved |waiting_|key_ignored)' | sed 's/^RESULT //' | cut -c1-900
  echo "guard: saved $(grep -a -c '^RESULT guard saved ' "$session_file"), waited_for_the_start_key $(grep -a -c '^RESULT guard waiting_' "$session_file"), keys_ignored $(grep -a -c '^RESULT guard key_ignored' "$session_file")"
  grep -a -E '(Right|Left) arrow key pressed|Escape key pressed' "$session_file" | sort | uniq -c | sed 's/^ *//' | cut -c1-120
  grep -a 'Cadence (' "$session_file" | sed -E 's/^.*(Cadence \()/\1/' | cut -c1-300
  if grep -a -q 'Cadence summary' "$session_file"; then
    grep -a -A 12 'Cadence summary' "$session_file" | grep -a -v -E 'Cadence \(|Recording episode' | sed -E 's/^.*(Cadence summary)/\1/' | cut -c1-300
  else
    echo "기록 전체의 제어 주기 통계가 찍히지 않았습니다. 마지막 줄들:"
    tail -n 25 "$session_file" | cut -c1-300
  fi
  echo "저장에 걸린 시간을 볼 줄(시각이 찍힌 줄):"
  grep -a -E 'Recording episode|Reset the environment|Re-record|Stop recording|Exiting' "$session_file" | cut -c1-120 | head -n 40
  grep -a -E 'WARNING|ERROR|Traceback|Error|dropped' "$session_file" | grep -a -v 'Cadence' | sort | uniq -c | sort -rn | head -n 8 | cut -c1-300
fi
if grep -a -q '^RESULT ' "$RESULTS/check_${dataset_name}_$stamp.txt"; then
  grep -a '^RESULT ' "$RESULTS/check_${dataset_name}_$stamp.txt" | sed 's/^RESULT //' | cut -c1-400
else
  echo "검사 결과 줄이 없습니다. 마지막 줄들:"
  tail -n 15 "$RESULTS/check_${dataset_name}_$stamp.txt" | cut -c1-300
fi
echo "== 끝"
} | tee "$WORK/last_result.txt"
if copy_to_windows_clipboard "$WORK/last_result.txt"; then
  echo "위의 '== 확인'부터 '== 끝'까지를 윈도우 클립보드에 넣었습니다. 채팅 창에서 Ctrl+V로 붙여넣으면 됩니다."
fi
