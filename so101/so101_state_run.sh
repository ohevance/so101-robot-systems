#!/usr/bin/env bash
# Jetson에 접속해서 SO-101의 지금 상태를 읽고, 모터 버스의 읽기를 잽니다. 읽기만 합니다.
#   - 모터에는 ping, 읽기(READ), 동시 읽기(SYNC READ)만 보냅니다. 쓰기 명령은 보내지 않습니다. 팔은 움직이지 않습니다.
#   - Jetson에 파일을 만들지 않습니다(스크립트는 SSH로 흘려보내 메모리에서만 돕니다).
#   - Jetson 사용자가 시리얼 포트를 열 권한이 없으면, 이미 있는 LeRobot 이미지로 컨테이너를 잠깐 띄워 그 안에서 읽고,
#     끝나면 컨테이너를 지웁니다(docker run --rm). Jetson의 설정은 바꾸지 않습니다.
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널. Jetson은 켜져 있고 데스크톱과 같은 공유기에 연결되어 있어야 합니다.
# 쓰는 법: bash so101_state_run.sh          상태 + 읽기 측정(2분쯤)
#          bash so101_state_run.sh state    상태만(20초쯤)
# 지우는 것: 로그인이 거부되거나 적어 둔 이름을 쓸 수 없을 때 이 PC의 ~/so101_state/jetson_user.txt(적어 둔 Jetson 사용자 이름)만 지웁니다. 그 밖에는 없습니다.
# 남기는 것: 이 PC의 ~/so101_state/out(작업 파일, 덮어씀)과 ~/so101_state/results(실행마다 결과 2개: .json, .txt).
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$KIT/out"
RESULTS="$KIT/results"
USER_FILE="$KIT/jetson_user.txt"
ADDRESS_FILE="$KIT/last_found_address.txt"
stop() { echo "멈춤: $*"; exit 1; }
# Jetson의 주소는 저장소에 넣지 않습니다. 이 PC가 Jetson의 호스트 키를 저장할 때 쓴 주소(~/.ssh/known_hosts 안의 이름)를
# 이 폴더의 jetson_first_address.txt 에 적어 두고 읽습니다. 파일이 없으면 한 번 묻고 적어 둡니다.
# 주소가 바뀌었으면 아래에서 같은 호스트 키를 가진 장비를 다시 찾습니다.
FIRST_ADDRESS_FILE="$KIT/jetson_first_address.txt"
LAST_ADDRESS="$(head -n 1 "$FIRST_ADDRESS_FILE" 2> /dev/null | grep -E -x '[0-9]{1,3}(\.[0-9]{1,3}){3}')"
if [ -z "$LAST_ADDRESS" ]; then
  read -r -p "Jetson의 IP 주소(이 PC에서 Jetson에 처음 접속할 때 쓴 주소)를 입력하고 Enter: " LAST_ADDRESS || LAST_ADDRESS=""
  printf '%s\n' "$LAST_ADDRESS" | grep -E -q -x '[0-9]{1,3}(\.[0-9]{1,3}){3}' || stop "IP 주소가 아닙니다(예: 192.0.2.10). 실행한 것은 없습니다."
  printf '%s\n' "$LAST_ADDRESS" > "$FIRST_ADDRESS_FILE"
fi

case "${1-full}" in
  full) measure_reads="yes" ;;
  state) measure_reads="no" ;;
  *) stop "쓰는 법: bash so101_state_run.sh 또는 bash so101_state_run.sh state. 실행한 것은 없습니다." ;;
esac
command -v ssh > /dev/null 2>&1 || stop "이 터미널에 ssh가 없습니다. 실행한 것은 없습니다."
command -v python3 > /dev/null 2>&1 || stop "이 터미널에 python3이 없습니다. 실행한 것은 없습니다."
for needed_file in remote_read_state.py summarize_state.py; do
  [ -s "$KIT/$needed_file" ] || stop "준비물의 파일($needed_file)이 없습니다. zip을 다시 받아 같은 두 줄을 실행합니다. 실행한 것은 없습니다."
done
mkdir -p "$WORK" "$RESULTS" || stop "작업 폴더(~/so101_state/out, results)를 만들지 못했습니다. 실행한 것은 없습니다."

jetson_user=""
if [ -s "$USER_FILE" ]; then
  jetson_user="$(head -n 1 "$USER_FILE")"
fi
attempt=0
while [ -z "$jetson_user" ] && [ "$attempt" -lt 3 ]; do
  attempt=$((attempt + 1))
  read -r -p "Jetson에 로그인할 때 쓰는 사용자 이름을 입력하고 Enter: " jetson_user || break
done
case "$jetson_user" in
  '' | *[^A-Za-z0-9_-]*) rm -f "$USER_FILE"; stop "사용자 이름이 비었거나 쓸 수 없는 글자가 들어 있습니다. 실행한 것은 없습니다." ;;
esac

port_open() {   # port_open <주소>: 그 주소의 SSH 포트(22)가 3초 안에 열리면 0
  timeout 3 bash -c "exec 3<>/dev/tcp/$1/22" 2> /dev/null
}
stored_keys="$(ssh-keygen -F "$LAST_ADDRESS" 2> /dev/null | awk '$1 ~ /^#/ { next } NF >= 3 { print $2 " " $3 }' | sort -u)"
same_machine() {   # same_machine <주소>: 그 주소의 SSH 서버가 이 PC에 저장해 둔 Jetson의 키를 내놓으면 0
  ssh-keyscan -T 3 "$1" 2> /dev/null | awk 'NF >= 3 { print $2 " " $3 }' > "$WORK/scanned_keys.txt"
  grep -q -x -F -f <(printf '%s\n' "$stored_keys") "$WORK/scanned_keys.txt"
}
remembered_address=""
if [ -s "$ADDRESS_FILE" ]; then
  remembered_address="$(head -n 1 "$ADDRESS_FILE" | grep -E -x '[0-9]{1,3}(\.[0-9]{1,3}){3}')"
fi

address=""
first_connection="no"
if [ -n "$stored_keys" ]; then
  for candidate in $remembered_address "$LAST_ADDRESS"; do
    if [ -z "$address" ] && port_open "$candidate" && same_machine "$candidate"; then
      address="$candidate"
    fi
  done
  if [ -z "$address" ]; then
    echo "알던 주소에서 Jetson이 답하지 않습니다. 같은 공유기 안의 주소 254개에서 SSH 포트만 두드려 Jetson을 찾습니다(10초쯤)."
    network="${LAST_ADDRESS%.*}"
    for last_number in $(seq 1 254); do
      ( port_open "$network.$last_number" && echo "$network.$last_number" ) &
    done > "$WORK/open_addresses.txt"
    wait
    for candidate in $(sort -t . -k 4 -n "$WORK/open_addresses.txt"); do
      if same_machine "$candidate"; then
        address="$candidate"
        break
      fi
    done
    [ -n "$address" ] || stop "Jetson을 찾지 못했습니다. Jetson의 전원(꽂고 2분 뒤)과, 데스크톱과 같은 공유기에 연결되어 있는지를 본 뒤 같은 두 줄을 다시 실행합니다. 실행한 것은 없습니다."
    if [ "$address" != "$LAST_ADDRESS" ]; then
      echo "Jetson을 다른 주소에서 찾았습니다(이 PC에 저장해 둔 키와 같은 장비)."
    fi
  fi
else
  port_open "$LAST_ADDRESS" || stop "이 PC에는 Jetson에 접속한 기록이 없고, 예전 주소도 답하지 않습니다. Jetson의 전원(꽂고 2분 뒤)을 본 뒤, 전에 Jetson에 접속하던 PC에서 같은 두 줄을 실행합니다. 실행한 것은 없습니다."
  address="$LAST_ADDRESS"
  first_connection="yes"
  echo "이 PC에서 Jetson에 처음 접속합니다. ssh가 'Are you sure you want to continue connecting'이라고 물으면 yes 를 입력합니다."
fi

mask() {   # 사용자 이름과 주소를 가려서 찍습니다
  sed -E "s#/home/$jetson_user([^A-Za-z0-9_-]|\$)#/home/(사용자)\\1#g; s#(^|[[:space:]])$jetson_user([[:space:]]|\$)#\\1(사용자)\\2#g; s#$jetson_user@#(사용자)@#g; s#${address//./\\.}#(주소)#g"
}

ssh_options=(-o ConnectTimeout=10 -o ServerAliveInterval=15 -o LogLevel=ERROR -o HostKeyAlias="$LAST_ADDRESS")
if [ "$first_connection" = "no" ]; then
  ssh_options+=(-o StrictHostKeyChecking=yes)
fi
echo "Jetson에 접속합니다. 암호를 물으면 Jetson의 로그인 암호를 입력합니다(입력한 글자는 화면에 보이지 않습니다)."
if [ "$measure_reads" = "yes" ]; then
  echo "상태를 읽고 모터 버스의 읽기를 잽니다. 2분쯤 걸립니다. 진행 줄이 찍힙니다."
else
  echo "상태만 읽습니다. 20초쯤 걸립니다."
fi
: > "$WORK/stderr.txt"
exec 3>&1   # 진행 줄을 이 터미널에 찍을 길(결과 파일로 섞여 들어가지 않게 따로 둡니다)
# Jetson의 python3가 표준 입력으로 받은 스크립트를 실행합니다. 스크립트의 글 자체도 함께 넘겨, 포트를 열 권한이 없을 때
# 같은 스크립트를 LeRobot 컨테이너 안에서 다시 돌릴 수 있게 합니다.
starter='import sys; source_text = sys.stdin.read(); exec(compile(source_text, "remote_read_state.py", "exec"), {"__name__": "__main__", "SOURCE_TEXT": source_text})'
ssh "${ssh_options[@]}" "$jetson_user@$address" "SO101_MEASURE_READS=$measure_reads python3 -I -c '$starter'" \
  < "$KIT/remote_read_state.py" > "$WORK/state_raw.json" 2> >(tee "$WORK/stderr.txt" | sed -u -n 's/^PROGRESS /  진행: /p' >&3)
ssh_exit_code=$?
wait
exec 3>&-
grep -v '^PROGRESS ' "$WORK/stderr.txt" > "$WORK/stderr_without_progress.txt"

if [ "$ssh_exit_code" = 255 ]; then
  if grep -q "Permission denied" "$WORK/stderr_without_progress.txt"; then
    rm -f "$USER_FILE"
    stop "Jetson이 로그인을 받아 주지 않았습니다(사용자 이름이나 암호가 다름). 같은 두 줄을 다시 실행하면 사용자 이름부터 다시 묻습니다. Jetson에서 실행한 것은 없습니다."
  fi
  if grep -q "Host key verification failed" "$WORK/stderr_without_progress.txt"; then
    stop "답한 장비의 키가 이 PC에 저장해 둔 Jetson의 키와 다릅니다. 접속하지 않았습니다. Jetson에서 실행한 것은 없습니다."
  fi
  stop "Jetson에 접속하지 못했거나 접속이 끊겼습니다: $(tail -n 1 "$WORK/stderr_without_progress.txt" | mask | cut -c1-160)."
fi
printf '%s\n' "$jetson_user" > "$USER_FILE"
printf '%s\n' "$address" > "$ADDRESS_FILE"
if [ "$ssh_exit_code" != 0 ]; then
  echo "== 확인"
  echo "Jetson에서 읽는 스크립트가 끝까지 돌지 못했습니다(종료 값 $ssh_exit_code). 모터에 쓴 것은 없습니다. 마지막 줄들:"
  tail -n 12 "$WORK/stderr_without_progress.txt" | mask | cut -c1-300
  echo "== 끝"
  exit 1
fi
if ! python3 -I "$KIT/summarize_state.py" "$WORK/state_raw.json" > "$WORK/summary.txt" 2> "$WORK/summary_error.txt"; then
  echo "== 확인"
  echo "Jetson이 보낸 결과를 읽지 못했습니다(결과 $(wc -c < "$WORK/state_raw.json")바이트). 마지막 줄들:"
  tail -n 6 "$WORK/summary_error.txt" | mask | cut -c1-300
  tail -n 6 "$WORK/stderr_without_progress.txt" | mask | cut -c1-300
  echo "== 끝"
  exit 1
fi
stamp="$(date '+%Y%m%d_%H%M%S')"
cp "$WORK/state_raw.json" "$RESULTS/state_$stamp.json"
mask < "$WORK/summary.txt" > "$RESULTS/state_$stamp.txt"

echo "== 확인"
echo "SO-101 상태 ($(date '+%m-%d %H:%M'), 읽기만 함, Jetson 사용자 이름은 '(사용자)'로, 주소는 '(주소)'로 바꿔 찍음)"
cat "$RESULTS/state_$stamp.txt"
if [ -s "$WORK/stderr_without_progress.txt" ]; then
  echo "Jetson 쪽에서 나온 다른 말:"
  tail -n 6 "$WORK/stderr_without_progress.txt" | mask | cut -c1-300
fi
echo "== 끝"
