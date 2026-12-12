# 다른 스크립트가 불러 쓰는 부분입니다(source). 빌린 학습 서버에 접속할 준비를 합니다.
#   - 처음에는 대여 콘솔이 보여 주는 SSH 접속 명령을 붙여넣게 하고, 거기서 주소, 포트, 사용자를 읽어 적어 둡니다
#     (~/so101_state/train_server.txt).
#   - 키 파일은 이름이 아니라 내용(개인 키의 첫 줄)으로 찾습니다: 접속 명령의 -i 경로, 윈도우 다운로드 폴더의
#     작은 파일, 홈 폴더(두 단계까지)의 .pem 파일. 후보를 최근 것부터 하나씩 서버에 대 보고, 맞는 것을 ~/so101_state/train_key.pem 으로
#     복사합니다(권한 400). 윈도우 폴더의 키는 권한이 열려 있어 ssh가 거부하므로 WSL 안으로 복사해 씁니다.
#   - 서버의 호스트 키는 이 대여 전용 파일(out/train_known_hosts)에 따로 적습니다.
# 지우는 것: 없습니다. 서버를 바꿀 때는 bash so101_train_run.sh forget 으로 적어 둔 접속 정보를 지웁니다.
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$KIT/out"
RESULTS="$KIT/results"
SERVER_FILE="$KIT/train_server.txt"
KEY_FILE="$KIT/train_key.pem"
LARGEST_KEY_FILE_BYTES=20000
MOST_KEY_FILES_TO_TRY=12
stop() { echo "멈춤: $*"; exit 1; }
command -v ssh > /dev/null 2>&1 || stop "이 터미널에 ssh가 없습니다. 실행한 것은 없습니다."
mkdir -p "$WORK" "$RESULTS" || stop "작업 폴더를 만들지 못했습니다. 실행한 것은 없습니다."
source "$KIT/windows_clipboard.sh"

begins_like_a_private_key() {   # begins_like_a_private_key <파일>: 작은 파일이고 첫 줄이 개인 키의 첫 줄인지
  [ -f "$1" ] && [ "$(wc -c < "$1")" -lt "$LARGEST_KEY_FILE_BYTES" ] && head -n 1 "$1" | tr -d '\r' | grep -q -E '^-----BEGIN ([A-Z0-9]+ )*PRIVATE KEY-----$'
}

if [ ! -s "$SERVER_FILE" ] || [ ! -s "$KEY_FILE" ]; then
  rm -f "$SERVER_FILE" "$KEY_FILE" "$WORK/train_known_hosts"
  echo "학습 서버의 접속 정보가 아직 없습니다. 대여 콘솔의 SSH 접속 명령(ssh 로 시작하는 한 줄)이 필요합니다."
  read -r -p "SSH 접속 명령을 붙여넣고 Enter: " pasted_command || stop "입력을 받지 못했습니다. 실행한 것은 없습니다."
  pasted_command="${pasted_command//$'\r'/}"
  server_port="22"
  server_target=""
  key_in_command=""
  # shellcheck disable=SC2086
  set -- $pasted_command
  [ "${1-}" = "ssh" ] || stop "ssh 로 시작하는 줄이 아닙니다. 실행한 것은 없습니다."
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      -p) server_port="${2-}"; shift ;;
      -p[0-9]*) server_port="${1#-p}" ;;
      -i) key_in_command="${2-}"; shift ;;
      -o) shift ;;
      -*) ;;
      *@*) server_target="$1" ;;
      *) [ -n "$server_target" ] || server_target="$1" ;;
    esac
    shift
  done
  set --
  server_user="${server_target%@*}"
  server_host="${server_target#*@}"
  [ "$server_user" != "$server_target" ] || server_user="root"
  case "$server_port" in '' | *[!0-9]*) stop "포트를 읽지 못했습니다. 실행한 것은 없습니다." ;; esac
  case "$server_host" in '' | *[!A-Za-z0-9.-]*) stop "서버 주소를 읽지 못했습니다. 실행한 것은 없습니다." ;; esac
  case "$server_user" in '' | *[!A-Za-z0-9_-]*) stop "서버 사용자 이름을 읽지 못했습니다. 실행한 것은 없습니다." ;; esac
  key_in_command="${key_in_command/#\~/$HOME}"
  key_in_command="${key_in_command//\"/}"

  tried=0
  key_was_found=no
  while IFS= read -r candidate; do
    begins_like_a_private_key "$candidate" || continue
    [ "$tried" -lt "$MOST_KEY_FILES_TO_TRY" ] || break
    tried=$((tried + 1))
    rm -f "$WORK/train_key_candidate"
    tr -d '\r' < "$candidate" > "$WORK/train_key_candidate" && chmod 600 "$WORK/train_key_candidate" || continue
    if ssh -i "$WORK/train_key_candidate" -p "$server_port" -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile="$WORK/train_known_hosts" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o LogLevel=ERROR "$server_user@$server_host" true 2> "$WORK/train_key_try_error.txt" < /dev/null; then
      mv "$WORK/train_key_candidate" "$KEY_FILE" && chmod 400 "$KEY_FILE" || stop "키 파일을 복사하지 못했습니다. 실행한 것은 없습니다."
      key_was_found=yes
      echo "키 파일을 찾았습니다: $(basename "$candidate") (후보 ${tried}번째)"
      break
    fi
    if ! grep -q -i 'permission denied' "$WORK/train_key_try_error.txt"; then
      rm -f "$WORK/train_key_candidate"
      stop "서버에 접속하지 못했습니다: $(tail -n 1 "$WORK/train_key_try_error.txt" | sed -e "s#${server_host//./\\.}#(서버 주소)#g" | cut -c1-200). 대여한 서버가 켜져 있는지, 붙여넣은 접속 명령이 맞는지 본 뒤 다시 실행합니다."
    fi
  done < <(
    if [ -n "$key_in_command" ]; then printf '%s\n' "$key_in_command"; fi
    {
      find /mnt/c/Users/*/Downloads -maxdepth 1 -type f -size -20k -printf '%T@ %p\n' 2> /dev/null
      find "$HOME" -maxdepth 2 -type f -name '*.pem' -size -20k -printf '%T@ %p\n' 2> /dev/null
    } | sort -rn | cut -d' ' -f2-
  )
  rm -f "$WORK/train_key_candidate"
  [ "$key_was_found" = yes ] || stop "맞는 키 파일을 찾지 못했습니다(대 본 키 파일 ${tried}개). 대여 콘솔에서 받은 키 파일(.pem)을 윈도우 다운로드 폴더에 둔 뒤 다시 실행합니다."
  printf '%s\n%s\n%s\n' "$server_host" "$server_port" "$server_user" > "$SERVER_FILE"
fi
server_host="$(sed -n 1p "$SERVER_FILE")"
server_port="$(sed -n 2p "$SERVER_FILE")"
server_user="$(sed -n 3p "$SERVER_FILE")"
train_ssh_options=(-i "$KEY_FILE" -p "$server_port" -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile="$WORK/train_known_hosts" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=30 -o LogLevel=ERROR)
train_target="$server_user@$server_host"
mask_server() {   # 서버 주소를 가려서 찍습니다
  sed -e "s#${server_host//./\\.}#(서버 주소)#g"
}
on_server() {   # on_server <명령>: 서버에서 명령을 실행합니다
  ssh "${train_ssh_options[@]}" "$train_target" "$@"
}
