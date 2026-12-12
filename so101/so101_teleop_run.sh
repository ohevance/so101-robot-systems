#!/usr/bin/env bash
# 리더 팔로 팔로워 팔을 조작합니다(LeRobot의 lerobot-teleoperate를 Jetson의 컨테이너에서 실행). 팔이 움직입니다.
#   - 끝내는 법: 두 팔을 접힌 자세로 내려놓은 뒤 Ctrl+C. 끝나면 팔로워의 힘이 풀리고, 제어 주기 통계가 찍힙니다.
#   - Jetson에 남기는 것: 없습니다. 컨테이너는 끝나면 지워집니다(docker run --rm).
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널.
# 쓰는 법: bash so101_teleop_run.sh            팔만(카메라 없이)
#          bash so101_teleop_run.sh cameras    카메라 2대를 함께 읽으며(카메라 이름을 저장한 뒤에)
# 지우는 것: 없습니다.
case "${1-arm}" in
  arm) with_cameras="no" ;;
  cameras) with_cameras="yes" ;;
  *) echo "멈춤: 쓰는 법: bash so101_teleop_run.sh 또는 bash so101_teleop_run.sh cameras. 실행한 것은 없습니다."; exit 1 ;;
esac
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jetson_connect.sh"

roles="$(python3 -I "$KIT/roles_from_state.py" "$RESULTS" 2>&1)" || stop "어느 보드가 어느 팔의 것인지 정하지 못했습니다($(printf '%s' "$roles" | tail -n 1 | cut -c1-200)). bash ~/so101_state/so101_state_run.sh state 로 상태를 다시 읽은 뒤 실행합니다. Jetson에서 실행한 것은 없습니다."
follower_by_id="$(printf '%s\n' "$roles" | sed -n 's/^follower //p')"
leader_by_id="$(printf '%s\n' "$roles" | sed -n 's/^leader //p')"
case "$follower_by_id$leader_by_id" in
  '' | *[^A-Za-z0-9_.-]*) stop "보드 이름을 읽지 못했습니다. Jetson에서 실행한 것은 없습니다." ;;
esac
[ -n "$follower_by_id" ] && [ -n "$leader_by_id" ] || stop "보드 이름을 읽지 못했습니다. Jetson에서 실행한 것은 없습니다."

echo "리더 팔로 팔로워 팔을 조작합니다."
echo "  시작 전: 리더 팔을 팔로워 팔과 비슷한 자세로 잡습니다. 시작하면 팔로워가 리더의 자세로 움직입니다."
echo "  조작 중: 리더의 손잡이를 놓지 않습니다."
echo "  끝낼 때: 두 팔을 접힌 자세로 내려놓은 뒤 Ctrl+C를 누릅니다. 끝나면 팔로워의 힘이 풀립니다."
read -r -p "리더 팔을 잡았으면 Enter를 누릅니다(그만두려면 Ctrl+C): " _ || stop "입력을 받지 못했습니다. Jetson에서 실행한 것은 없습니다."
ssh -t "${ssh_options[@]}" "$jetson_user@$address" "SO101_ACTION=teleop SO101_FOLLOWER_BY_ID=$follower_by_id SO101_LEADER_BY_ID=$leader_by_id SO101_WITH_CAMERAS=$with_cameras python3 -I -c \"$launcher_starter\"" 2>&1 | tee "$WORK/teleop_session.txt"
session_exit_code="${PIPESTATUS[0]}"

stamp="$(date '+%Y%m%d_%H%M%S')"
readable < "$WORK/teleop_session.txt" | mask > "$RESULTS/teleop_$stamp.txt"
echo
echo "== 확인"
echo "조작 ($(date '+%m-%d %H:%M'), 카메라 함께: $with_cameras, 종료 값 $session_exit_code, Jetson 사용자 이름과 주소는 가려 찍음)"
grep -a '^RESULT ' "$RESULTS/teleop_$stamp.txt" | sed 's/^RESULT //' | cut -c1-600
if grep -a -q 'Cadence summary' "$RESULTS/teleop_$stamp.txt"; then
  grep -a -A 12 'Cadence summary' "$RESULTS/teleop_$stamp.txt" | grep -a -v 'Teleop loop time' | cut -c1-300
else
  echo "제어 주기 통계가 찍히지 않았습니다. 마지막 줄들:"
  grep -a -v 'Teleop loop time' "$RESULTS/teleop_$stamp.txt" | tail -n 20 | cut -c1-300
fi
echo "조작 중 찍힌 주기 줄 수: $(grep -a -c 'Teleop loop time' "$RESULTS/teleop_$stamp.txt")"
grep -a -E 'WARNING|ERROR|Traceback|Error' "$RESULTS/teleop_$stamp.txt" | grep -a -v 'Cadence summary' | sort | uniq -c | sort -rn | head -n 8 | cut -c1-300
echo "== 끝"
