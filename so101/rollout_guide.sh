# 다른 스크립트가 불러 쓰는 부분입니다(source). 모델을 팔에서 돌리는 프로그램(lerobot-rollout)이 찍는 영어 줄을 읽어,
# 단계가 바뀔 때 한글 한 줄로 바꿔 찍습니다. 나머지 정보 줄(INFO)은 화면에서 빼고(원문은 results 폴더의 파일에 남음),
# 경고와 오류, 그리고 Jetson에서 실행하는 명령(docker run 줄)은 원문 그대로 보여 줍니다. 실행 중에는 터미널이 날것(raw) 상태라 모든 줄을 CR+LF로 끝냅니다.
guide_the_rollout() {   # guide_the_rollout <최대 초>
  local seconds="$1" line inside_summary=no showing_everything=no
  local bold=$'\033[1m' plain=$'\033[0m'
  say() { printf '%s\r\n' "$1"; }
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line##*$'\r'}"
    if [ "$showing_everything" = yes ]; then say "$line"; continue; fi
    if [ "$inside_summary" = yes ]; then
      case "$line" in "  "*) continue ;; *) inside_summary=no ;; esac
    fi
    case "$line" in
      "") ;;
      "RESULT not_started "*) say "시작하지 못했습니다: ${line#RESULT not_started }" ;;
      "RESULT docker_command "*) say "  Jetson에서 실행하는 명령:"; say "  ${line#RESULT docker_command }" ;;
      "RESULT "*) ;;
      *"Building rollout context"*) say "  모델, 팔, 카메라를 준비합니다(20~40초). 팔은 아직 움직이지 않습니다." ;;
      *"Rollout setup complete"*) printf '%s\a\r\n' "${bold}▶ 팔이 스스로 움직입니다(최대 ${seconds}초).${plain} 이상하면 Ctrl+C." ;;
      *"Duration limit reached"*) say "${bold}■ 시간이 다 되었습니다.${plain}" ;;
      *"Interrupted by user"*) say "${bold}■ Ctrl+C를 받았습니다. 멈춥니다.${plain}" ;;
      *"Returning robot to initial position"*) say "  팔을 시작 자세로 돌립니다." ;;
      *"Rollout finished"*) printf '%s\a\r\n' "  끝났습니다." ;;
      *"Cadence summary"*) inside_summary=yes ;;
      "Traceback "*) showing_everything=yes; say "오류가 났습니다. 아래는 프로그램이 찍은 원문입니다."; say "$line" ;;
      "INFO "* | "DEBUG "*) ;;
      *) say "$line" ;;
    esac
  done
}
