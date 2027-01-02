#!/usr/bin/env bash
# 사람의 모션 캡처 파일(BVH)을, 정해 둔 커밋으로 내려받는다.
#
# 데이터: 카네기멜런 대학의 모션 캡처(mocap.cs.cmu.edu). 연구와 상업적인 용도에 자유롭게 쓸 수 있다.
# Bruce Hahne(cgspeed)가 BVH로 변환했고, 그 사본이 있는 GitHub 저장소(una-dinosauria/cmu-mocap)에서 내려받는다.
# 내려받은 뒤 파일마다 sha256을 기록해 둔 값과 비교하고, 다르면 멈춘다.
# 내려받은 파일은 이 스크립트와 같은 폴더의 external/human_motions/에 두고 저장소에는 넣지 않는다(.gitignore).
#
# 실행:  bash fetch_human_motions.sh
set -u

script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
motion_directory="$script_directory/external/human_motions"
motion_url="https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/09a07f54f3bbb58797325f009282d0b2048a2871/data"

# 이름, 저장소 안의 폴더, sha256. 36_02는 걷다가 돌아서기, 13_29는 제자리 운동, 61_01은 살사 춤이다.
motions=(
  "36_02 036 2a6e9f62ee04428f9542f00f41439acc01a71b06acc24717c1b4a07e5d6ddf6a"
  "13_29 013 bdfcb61b78f4cc0c03c88f275de1e109fe94581a124dae604f1113dbb66691b7"
  "61_01 061 1c3b16c56e45d621b697ee08012ed2074f964c3953c3c11e1b739250b244c1a1"
)

print_line() {
  printf '%s\n' "$*"
}

stop_with_message() {
  print_line "멈춤: $*"
  exit 1
}

is_expected_file() {   # is_expected_file <파일> <sha256>
  [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d ' ' -f 1)" = "$2" ]
}

command -v curl >/dev/null || stop_with_message "curl이 없습니다."
mkdir -p "$motion_directory" || stop_with_message "폴더를 만들지 못했습니다: $motion_directory"
for motion in "${motions[@]}"; do
  read -r name folder sha256 <<<"$motion"
  file="$motion_directory/$name.bvh"
  if is_expected_file "$file" "$sha256"; then
    print_line "이미 있습니다(내려받지 않음): $name.bvh"
    continue
  fi
  curl -fsSL --retry 3 -o "$file" "$motion_url/$folder/$name.bvh" || stop_with_message "$name.bvh를 내려받지 못했습니다."
  is_expected_file "$file" "$sha256" || stop_with_message "$name.bvh가 기록해 둔 파일과 다릅니다(sha256)."
  print_line "내려받았습니다: $name.bvh"
done
