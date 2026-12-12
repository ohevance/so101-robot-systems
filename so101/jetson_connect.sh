# 다른 스크립트가 불러 쓰는 부분입니다(source). Jetson의 사용자 이름과 주소를 정하고, 접속을 하나 열어 둡니다.
#   - 사용자 이름: ~/so101_state/jetson_user.txt 에 적어 둔 것을 쓰고, 없으면 묻습니다.
#   - 주소: 적어 둔 주소 → 예전 주소 → 같은 공유기 안에서 찾기 순서로, 이 PC에 저장해 둔 호스트 키와 같은 장비만 고릅니다.
#   - 접속 하나를 열어 두고(8시간, 그동안 아무 접속이 없으면 스스로 닫힘) 그 뒤의 접속은 이것을 함께 씁니다.
#     그래서 암호는 처음 한 번만 묻습니다. 이 PC의 ~/so101_state/out 에 접속용 소켓 파일 1개가 생깁니다.
# 지우는 것: 로그인이 거부되거나 적어 둔 이름을 쓸 수 없을 때 jetson_user.txt, 끊어진 접속의 소켓 파일.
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

command -v ssh > /dev/null 2>&1 || stop "이 터미널에 ssh가 없습니다. 실행한 것은 없습니다."
command -v python3 > /dev/null 2>&1 || stop "이 터미널에 python3이 없습니다. 실행한 것은 없습니다."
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
    [ -n "$address" ] || stop "Jetson을 찾지 못했습니다. Jetson의 전원(꽂고 2분 뒤)과, 데스크톱과 같은 공유기에 연결되어 있는지를 본 뒤 다시 실행합니다. 실행한 것은 없습니다."
    if [ "$address" != "$LAST_ADDRESS" ]; then
      echo "Jetson을 다른 주소에서 찾았습니다(이 PC에 저장해 둔 키와 같은 장비)."
    fi
  fi
else
  port_open "$LAST_ADDRESS" || stop "이 PC에는 Jetson에 접속한 기록이 없고, 예전 주소도 답하지 않습니다. Jetson의 전원(꽂고 2분 뒤)을 본 뒤, 전에 Jetson에 접속하던 PC에서 실행합니다. 실행한 것은 없습니다."
  address="$LAST_ADDRESS"
  first_connection="yes"
  echo "이 PC에서 Jetson에 처음 접속합니다. ssh가 'Are you sure you want to continue connecting'이라고 물으면 yes 를 입력합니다."
fi

mask() {   # 사용자 이름과 주소를 가려서 찍습니다
  sed -E "s#/home/$jetson_user([^A-Za-z0-9_-]|\$)#/home/(사용자)\\1#g; s#(^|[[:space:]])$jetson_user([[:space:]]|\$)#\\1(사용자)\\2#g; s#$jetson_user@#(사용자)@#g; s#${address//./\\.}#(주소)#g"
}
readable() {   # 터미널 제어 글자, 줄 되돌림 글자, 글자가 아닌 바이트를 빼서, 붙여넣어도 읽히는 글로 만듭니다
    tr -d '\000' | sed -E $'s/\x1B\\[[0-9;?]*[A-Za-z]//g; s/\r//g' | iconv -f UTF-8 -t UTF-8 -c
}

ssh_options=(-o ConnectTimeout=10 -o ServerAliveInterval=15 -o LogLevel=ERROR -o HostKeyAlias="$LAST_ADDRESS")
if [ "$first_connection" = "no" ]; then
  ssh_options+=(-o StrictHostKeyChecking=yes)
fi
control_path="$WORK/shared-connection"
if ! ssh "${ssh_options[@]}" -o ControlPath="$control_path" -O check "$jetson_user@$address" > /dev/null 2>&1; then
  rm -f "$control_path"   # 끊어진 접속이 남긴 소켓 파일이 있으면 지웁니다
  echo "Jetson에 접속합니다. 암호를 물으면 Jetson의 로그인 암호를 입력합니다(입력한 글자는 화면에 보이지 않습니다)."
  ssh "${ssh_options[@]}" -o ControlPath="$control_path" -o ControlMaster=yes -o ControlPersist=8h "$jetson_user@$address" true 2> "$WORK/connect_error.txt"
  connect_exit_code=$?
  if [ "$connect_exit_code" != 0 ]; then
    if grep -q "Permission denied" "$WORK/connect_error.txt"; then
      rm -f "$USER_FILE"
      stop "Jetson이 로그인을 받아 주지 않았습니다(사용자 이름이나 암호가 다름). 다시 실행하면 사용자 이름부터 다시 묻습니다. Jetson에서 실행한 것은 없습니다."
    fi
    if grep -q "Host key verification failed" "$WORK/connect_error.txt"; then
      stop "답한 장비의 키가 이 PC에 저장해 둔 Jetson의 키와 다릅니다. 접속하지 않았습니다. Jetson에서 실행한 것은 없습니다."
    fi
    stop "Jetson에 접속하지 못했습니다: $(tail -n 1 "$WORK/connect_error.txt" | mask | cut -c1-160). Jetson에서 실행한 것은 없습니다."
  fi
fi
ssh_options+=(-o ControlPath="$control_path" -o ControlMaster=no)
printf '%s\n' "$jetson_user" > "$USER_FILE"
printf '%s\n' "$address" > "$ADDRESS_FILE"

# Jetson에서 돌릴 시작 스크립트(jetson_launch.py)를 접속 명령 안에 실어 보낼 준비를 합니다.
[ -s "$KIT/jetson_launch.py" ] || stop "준비물의 파일(jetson_launch.py)이 없습니다. zip을 다시 받아 실행합니다. Jetson에서 실행한 것은 없습니다."
launcher_b64="$(base64 -w0 "$KIT/jetson_launch.py")"
launcher_starter="import base64; source_b64 = '$launcher_b64'; exec(compile(base64.b64decode(source_b64).decode(), 'jetson_launch.py', 'exec'), {'__name__': '__main__', 'SOURCE_B64': source_b64})"

source "$KIT/windows_clipboard.sh"
