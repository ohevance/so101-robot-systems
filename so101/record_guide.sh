# 다른 스크립트가 불러 쓰는 부분입니다(source). 기록 프로그램(lerobot-record)이 찍는 영어 줄을 읽어,
# 단계가 바뀔 때마다 "지금 할 일"을 한글 한 줄로 바꿔 찍습니다. 설정 덤프와 영상 인코더의 줄은 화면에서 뺍니다
# (원문은 results 폴더의 기록 파일에 그대로 남습니다). 오류(Traceback)부터는 원문을 그대로 보여 줍니다.
#   - 기록 중에는 터미널이 "날것(raw)" 상태라서 줄 끝에 줄바꿈(LF)만 보내면 글이 계단처럼 밀립니다.
#     그래서 모든 줄을 CR+LF로 끝냅니다.
#   - "RESULT guard …" 줄은 Jetson 쪽의 키 보호 장치(jetson_launch.py의 KeyGuard)가 찍는 표시입니다:
#     저장 시작, 저장 끝, 시작 키 기다림, 받지 않은 키.
#   - 키 보호 장치가 없을 때(예전 방식)는 저장이 시작되는 때를 시간(정리 시간이 다 지남)이나 [→] 키로 알아냅니다.
BLOCK_PLACES=5   # 블록 자리의 수: 시범 번호를 이 수로 나눈 나머지 + 1 이 그 시범의 자리 번호입니다

guide_the_recording() {   # guide_the_recording <이번 실행의 시범 수> <시범 최대 초> <정리 최대 초>
  local episodes_in_this_run="$1" episode_seconds="$2" reset_seconds="$3"
  local piece line pending="" read_status input_ended=no guard=unknown
  local episode_number="" first_episode_number="" episode_in_the_line episode_told_as_saved=""
  local place=1 next_place position=0 phase=none phase_started=0
  local inside_settings=no inside_summary=no saving_was_announced=no showing_everything=no records_again=no
  local bold=$'\033[1m' plain=$'\033[0m'
  say() { printf '%s\r\n' "$1"; }
  say_with_sound() { printf '%s\a\r\n' "$1"; }
  announce_saving() {   # 예전 방식에서만 씁니다(키 보호 장치가 있으면 "RESULT guard saving_started"가 알려 줍니다)
    [ "$saving_was_announced" = no ] || return 0
    saving_was_announced=yes
    phase=saving
    if [ "$records_again" = yes ]; then say "… 곧 같은 시범을 다시 찍습니다. 리더를 접힌 자세로 잡고 기다립니다."; return 0; fi
    say "… 저장 중. 아무 키도 누르지 않고 기다립니다(지금 Ctrl+C를 누르면 이 시범이 사라집니다)."
  }
  while [ "$input_ended" = no ]; do
    IFS= read -r -t 1 piece
    read_status=$?
    if [ "$read_status" -gt 128 ]; then   # 1초 동안 새 줄이 없음: 예전 방식에서 시간으로 알 수 있는 단계 바뀜을 봅니다
      pending+="$piece"
      if [ "$guard" != yes ]; then
        if [ "$phase" = reset ] && [ $((SECONDS - phase_started)) -ge "$reset_seconds" ]; then announce_saving; fi
        if [ "$phase" = recording ] && [ "$position" -ge "$episodes_in_this_run" ] && [ $((SECONDS - phase_started)) -gt "$episode_seconds" ]; then announce_saving; fi
      fi
      continue
    fi
    line="$pending$piece"
    pending=""
    if [ "$read_status" -ne 0 ]; then
      input_ended=yes
      [ -n "$line" ] || break
    fi
    line="${line%$'\r'}"
    line="${line##*$'\r'}"
    if [ "$showing_everything" = yes ]; then say "$line"; continue; fi
    if [ "$inside_settings" = yes ]; then
      case "$line" in *"}}") inside_settings=no; continue ;; INFO\ * | WARNING\ * | ERROR\ *) inside_settings=no ;; *) continue ;; esac
    fi
    if [ "$inside_summary" = yes ]; then
      case "$line" in "  "*) continue ;; *) inside_summary=no ;; esac
    fi
    case "$line" in
      "") ;;
      "RESULT not_started "*) say "시작하지 못했습니다: ${line#RESULT not_started }" ;;
      "RESULT set_aside "*) say "이전 데이터셋 폴더의 이름을 ${line##* renamed_to }(으)로 바꿔 두었습니다(지운 것은 없습니다)." ;;
      "RESULT recording dataset "*" continues True "*)
        line="${line#* episodes_already_saved }"
        say "이어서 찍습니다. 지금까지 저장된 시범: ${line%% *}개." ;;
      "RESULT recording dataset "*) say "새 데이터셋으로 시작합니다." ;;
      "RESULT guard installed") guard=yes ;;
      "RESULT guard not_installed "*)
        guard=no
        say "키 보호 장치를 넣지 못했습니다(${line#RESULT guard not_installed }). 예전 방식으로 찍습니다: 정리 시간(최대 ${reset_seconds}초)과 저장 중에는 키를 누르지 않습니다." ;;
      "RESULT guard saving_started")
        saving_was_announced=yes
        phase=saving
        if [ "$position" -lt "$episodes_in_this_run" ]; then
          next_place=$(((episode_number + 1) % BLOCK_PLACES + 1))
          say "… 저장 중. 그동안 블록을 꺼내 ${next_place}번 자리에 놓습니다(지금 누르는 키는 받지 않습니다)."
        else
          say "… 저장 중. 이번 실행의 마지막 시범입니다. 끝날 때까지 기다립니다."
        fi ;;
      "RESULT guard saved "*)
        episode_told_as_saved="$episode_number"
        line="${line#RESULT guard saved }"
        say "${bold}✔ 저장됨: 시범 ${episode_number}번${plain} (이번 실행 ${line%% *}/${line##* }개)" ;;
      "RESULT guard waiting_for_start")
        phase=waiting
        next_place=$(((episode_number + 1) % BLOCK_PLACES + 1))
        say_with_sound "${bold}■ 준비되면 [→] [다음 블록 자리 ${next_place}번]${plain} 리더를 접힌 자세로 잡고 [→]를 누르면 바로 기록이 시작됩니다." ;;
      "RESULT guard waiting_after_discard")
        phase=waiting
        say_with_sound "${bold}■ 방금 것을 버렸습니다 [블록 자리 ${place}번 그대로]${plain} 블록을 다시 놓고 리더를 잡은 뒤 [→]를 누르면 다시 찍습니다." ;;
      "RESULT guard key_ignored_while_saving "*) say "  (저장 중이라 이 키는 받지 않았습니다. '준비되면 [→]'이 나온 뒤에 누릅니다.)" ;;
      "RESULT guard key_ignored_too_early "*) say "  (기록을 시작한 뒤 2초 동안은 [→]를 받지 않습니다. 다 넣은 뒤에 누릅니다.)" ;;
      "RESULT guard key_ignored_while_waiting "*) say "  (지금은 [→]만 받습니다. 그만두려면 [Esc]입니다.)" ;;
      "RESULT "*) ;;
      *"{'dataset':"*) inside_settings=yes; say "설정을 읽었습니다. 팔과 카메라에 연결합니다." ;;
      *"SOLeader connected"*) say "  연결됨: 리더 팔" ;;
      *"SOFollower connected"*) say "  연결됨: 팔로워 팔(지금부터 리더를 따라 움직입니다)" ;;
      *"OpenCVCamera("*") connected"*) say "  연결됨: 카메라" ;;
      *"Using terminal keyboard input"* | *"Streaming encoding is disabled"* | *" disconnected."* | "INFO "*" Exiting" | *"Re-record episode"*) ;;
      *"Recording episode "*)
        episode_in_the_line="${line##*Recording episode }"
        episode_in_the_line="${episode_in_the_line%%[!0-9]*}"
        if [ -n "$episode_number" ] && [ "$episode_in_the_line" != "$episode_number" ] && [ "$episode_told_as_saved" != "$episode_number" ]; then
          episode_told_as_saved="$episode_number"
          say "${bold}✔ 저장됨: 시범 ${episode_number}번${plain}"
        fi
        episode_number="$episode_in_the_line"
        [ -n "$first_episode_number" ] || first_episode_number="$episode_number"
        position=$((episode_number - first_episode_number + 1))
        place=$((episode_number % BLOCK_PLACES + 1))
        saving_was_announced=no
        phase=recording
        phase_started=$SECONDS
        say ""
        say_with_sound "${bold}▶ 기록 중 [${position}번째/${episodes_in_this_run}개 · 블록 자리 ${place}번]${plain} 블록을 상자에 넣고 팔을 접은 뒤 [→] (안 누르면 ${episode_seconds}초 뒤 끝)"
        if [ "$records_again" = yes ]; then say "  (같은 시범을 다시 찍는 중입니다.)"; fi
        records_again=no ;;
      *"Reset the environment"*)
        if [ "$guard" != yes ]; then
          if [ "$records_again" = yes ]; then next_place=$((episode_number % BLOCK_PLACES + 1)); else next_place=$(((episode_number + 1) % BLOCK_PLACES + 1)); fi
          phase=reset
          phase_started=$SECONDS
          say_with_sound "${bold}■ 정리 시간 [다음 블록 자리 ${next_place}번]${plain} 블록을 꺼내 ${next_place}번 자리에 놓고 리더를 잡습니다. 키는 누르지 않습니다(${reset_seconds}초 뒤 자동 진행)."
        fi ;;
      "Right arrow key pressed"*)
        say "  [→] 받았습니다."
        if [ "$guard" != yes ]; then
          if [ "$phase" = reset ]; then announce_saving; fi
          if [ "$phase" = recording ] && [ "$position" -ge "$episodes_in_this_run" ]; then announce_saving; fi
        fi ;;
      "Left arrow key pressed"*) records_again=yes; say "  [←] 받았습니다. 방금 것은 버립니다." ;;
      "Escape key pressed"*) say "  [Esc] 받았습니다. 여기까지 저장하고 끝냅니다." ;;
      "Map:"* | "[libx264 "* | "[mp4 "* | "[mov,"* | "[h264 "* | "[libsvtav1 "*) if [ "$guard" != yes ]; then announce_saving; fi ;;
      *"Cadence (episode "*)
        line="${line##*Cadence (episode }"
        if [ "${line%%)*}" != "$episode_told_as_saved" ]; then
          episode_told_as_saved="${line%%)*}"
          say "${bold}✔ 저장됨: 시범 ${line%%)*}번${plain}"
        fi ;;
      *"Cadence summary"*) inside_summary=yes ;;
      *"Stop recording"*) phase=none; say ""; say "■ 기록을 마칩니다. 팔과 카메라의 연결을 끊습니다." ;;
      "Traceback "*) showing_everything=yes; say "오류가 났습니다. 아래는 프로그램이 찍은 원문입니다."; say "$line" ;;
      *) say "$line" ;;
    esac
  done
}
