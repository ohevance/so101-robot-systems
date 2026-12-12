#!/usr/bin/env bash
# Jetson에 기록한 데이터셋을 본인 데스크톱으로 복사하고, 두 쪽의 파일이 같은지 해시로 확인합니다.
#   - Jetson의 데이터셋은 그대로 둡니다(읽기만 합니다).
#   - 데이터셋의 파일은 Jetson의 컨테이너(root)가 만든 것이라, 영상 파일은 Jetson의 일반 사용자 계정으로 읽을 수 없습니다.
#     그래서 읽기(해시 계산, 묶어 보내기)도 데이터셋 폴더를 읽기 전용으로 붙인 컨테이너 안에서 합니다(docker run --rm).
#   - 이 PC에 남기는 것: ~/so101_data/ohevance/<데이터셋 이름> 폴더(복사본).
# 실행 위치: 본인 데스크톱의 Ubuntu(WSL) 터미널.
# 쓰는 법: bash so101_fetch_run.sh [데이터셋 이름]   (이름을 안 적으면 so101_block_in_box_v1)
# 지우는 것: 없습니다. 같은 이름의 복사본이 이미 있으면 바뀐 파일만 덮어씁니다.
dataset_name="${1-so101_block_in_box_v1}"
case "$dataset_name" in
  '' | *[!A-Za-z0-9_]*) echo "멈춤: 데이터셋 이름이 비었거나 쓸 수 없는 글자가 들어 있습니다. 실행한 것은 없습니다."; exit 1 ;;
esac
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jetson_connect.sh"
LEROBOT_IMAGE="lerobot-jetson:0.7.0-jp6.2"   # jetson_launch.py 의 LEROBOT_IMAGE 와 같은 이미지
destination="$HOME/so101_data/ohevance/$dataset_name"
folder_in_the_container="/so101/ohevance/$dataset_name"
read_on_jetson() {   # read_on_jetson <sh 명령(작은따옴표 없이)>: Jetson의 ~/so101 을 /so101 로 읽기 전용으로 붙인 컨테이너에서 실행합니다
  # 이미지의 시작 스크립트가 표준 출력에 글을 찍으면 해시 목록과 tar 묶음이 깨지므로, 시작 프로그램을 sh 로 바꿔 실행합니다.
  ssh "${ssh_options[@]}" "$jetson_user@$address" "docker run --rm --network none --entrypoint sh -v \"\$HOME/so101:/so101:ro\" $LEROBOT_IMAGE -c '$1'"
}

read_on_jetson "test -f $folder_in_the_container/meta/info.json && cd $folder_in_the_container && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum" > "$WORK/remote_hashes.txt" 2> "$WORK/fetch_error.txt"
if [ "$?" != 0 ] || [ ! -s "$WORK/remote_hashes.txt" ]; then
  stop "Jetson에 그 데이터셋이 없거나 읽지 못했습니다($dataset_name): $(tail -n 1 "$WORK/fetch_error.txt" | mask | cut -c1-160). 복사한 것은 없습니다."
fi
remote_file_count="$(wc -l < "$WORK/remote_hashes.txt")"
echo "Jetson의 데이터셋 $dataset_name: 파일 ${remote_file_count}개. 복사를 시작합니다."
mkdir -p "$destination" || stop "복사할 폴더를 만들지 못했습니다. 복사한 것은 없습니다."
read_on_jetson "tar -C /so101/ohevance -cf - $dataset_name" 2> "$WORK/copy_error.txt" | tar -C "$HOME/so101_data/ohevance" -xf - 2>> "$WORK/copy_error.txt"
copy_exit_codes="${PIPESTATUS[0]}/${PIPESTATUS[1]}"
( cd "$destination" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/local_hashes.txt"
stamp="$(date '+%Y%m%d_%H%M%S')"

hashes_are_the_same=no
if cmp -s "$WORK/remote_hashes.txt" "$WORK/local_hashes.txt"; then hashes_are_the_same=yes; fi
{
echo "== 확인"
echo "데이터셋 복사 ($(date '+%m-%d %H:%M'), $dataset_name, 복사 종료 값 $copy_exit_codes, Jetson 사용자 이름과 주소는 가려 찍음)"
echo "Jetson의 파일 수: $remote_file_count, 이 PC의 파일 수: $(wc -l < "$WORK/local_hashes.txt")"
if [ "$hashes_are_the_same" = yes ]; then
  echo "해시 비교: 모든 파일이 같습니다."
else
  echo "해시 비교: 다릅니다. 다른 줄(앞 10개):"
  diff "$WORK/remote_hashes.txt" "$WORK/local_hashes.txt" | head -n 10 | cut -c1-200
fi
echo "이 PC의 복사본: ~/so101_data/ohevance/$dataset_name, 크기 $(du -sm "$destination" | cut -f1)MB"
if [ "$copy_exit_codes" != "0/0" ]; then
  tail -n 5 "$WORK/copy_error.txt" | mask | cut -c1-300
fi
if command -v nvidia-smi > /dev/null 2>&1; then
  echo "이 PC의 GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null | head -n 2 | tr '\n' ';')"
else
  echo "이 PC의 GPU: nvidia-smi 없음"
fi
echo "== 끝"
} | tee "$WORK/last_result.txt"
cp "$WORK/local_hashes.txt" "$RESULTS/fetch_${dataset_name}_$stamp.sha256"
if [ "${SO101_CALLED_BY_ANOTHER_SCRIPT-no}" != yes ] && copy_to_windows_clipboard "$WORK/last_result.txt"; then
  echo "위의 '== 확인'부터 '== 끝'까지를 윈도우 클립보드에 넣었습니다. 채팅 창에서 Ctrl+V로 붙여넣으면 됩니다."
fi
[ "$hashes_are_the_same" = yes ] && [ "$copy_exit_codes" = "0/0" ]
