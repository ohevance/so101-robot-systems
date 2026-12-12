#!/usr/bin/env bash
# 카메라 2대의 화면을 브라우저로 보여 주는 프로그램을 Jetson의 컨테이너에서 띄웁니다. 팔은 움직이지 않습니다.
#   - 화면을 보며 카메라의 위치를 맞추고, 손목 카메라의 화면 아래 단추를 누르면 두 카메라의 이름(손목, 위)이 저장되고 끝납니다.
#   - Jetson에 남기는 것: ~/so101/camera_roles.json(이름), ~/so101/camera_check/wrist.jpg 와 top.jpg(그때의 화면 2장).
#   - 컨테이너는 끝나면 지워집니다(docker run --rm). 화면은 같은 공유기 안에서만 열립니다(포트 8101).
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널. 쓰는 법: bash so101_cameras_run.sh
# 지우는 것: 없습니다(이름을 다시 저장하면 앞의 이름과 화면 2장을 덮어씁니다).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jetson_connect.sh"
[ -s "$KIT/camera_view_page.html" ] || stop "준비물의 파일(camera_view_page.html)이 없습니다. zip을 다시 받아 실행합니다. Jetson에서 실행한 것은 없습니다."
page_b64="$(base64 -w0 "$KIT/camera_view_page.html")"

echo "카메라 화면을 띄웁니다."
echo "  1) 아래에 'OPEN http://...' 줄이 찍히면 그 주소를 PC나 휴대폰의 브라우저로 엽니다(Jetson과 같은 Wi-Fi)."
echo "  2) 두 화면을 보며 카메라의 위치와 방향을 맞춥니다."
echo "  3) 손목에 달린 카메라의 화면 아래 단추를 누르면 이름이 저장되고 끝납니다."
echo "  저장하지 않고 끝내려면 이 터미널에서 Ctrl+C를 누릅니다."
ssh -t "${ssh_options[@]}" "$jetson_user@$address" "SO101_ACTION=cameras SO101_PAGE_B64=$page_b64 python3 -I -c \"$launcher_starter\"" 2>&1 | tee "$WORK/cameras_session.txt"
session_exit_code="${PIPESTATUS[0]}"

stamp="$(date '+%Y%m%d_%H%M%S')"
readable < "$WORK/cameras_session.txt" | mask > "$RESULTS/cameras_$stamp.txt"
echo "== 확인"
echo "카메라 보기 ($(date '+%m-%d %H:%M'), 종료 값 $session_exit_code, Jetson 사용자 이름과 주소는 가려 찍음)"
if grep -a -q '^RESULT ' "$RESULTS/cameras_$stamp.txt"; then
  grep -a '^RESULT ' "$RESULTS/cameras_$stamp.txt" | sed 's/^RESULT //'
else
  echo "결과 줄이 없습니다. 마지막 줄들:"
  grep -a -v '^OPEN ' "$RESULTS/cameras_$stamp.txt" | tail -n 15 | cut -c1-300
fi
echo "== 끝"
