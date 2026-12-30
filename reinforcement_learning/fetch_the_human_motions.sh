#!/usr/bin/env bash
# 사람의 모션 캡처 파일(BVH)을, 정해 둔 커밋 그대로 받는다.
#
# 데이터: 카네기멜런 대학의 모션 캡처(mocap.cs.cmu.edu). 연구와 상업에 자유롭게 쓸 수 있다.
# BVH로 바꾼 것은 Bruce Hahne(cgspeed)이고, 받는 곳은 그 사본을 둔 GitHub 저장소(una-dinosauria/cmu-mocap)다.
# 받은 뒤 파일마다 sha256을 적어 둔 값과 견주어, 다른 파일이 들어오면 멈춘다.
# 받은 파일은 이 스크립트 옆의 external/human_motions/ 에 두고 저장소에는 넣지 않는다(.gitignore).
#
# 사용:  bash fetch_the_human_motions.sh
set -u

folder_of_this_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
folder_of_the_motions="$folder_of_this_script/external/human_motions"
address_of_the_motions="https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/09a07f54f3bbb58797325f009282d0b2048a2871/data"

# 이름, 저장소 안의 폴더, sha256. 36_02는 걷다가 돌아서기, 13_29는 제자리 운동, 61_01은 살사 춤이다.
motions=(
  "36_02 036 2a6e9f62ee04428f9542f00f41439acc01a71b06acc24717c1b4a07e5d6ddf6a"
  "13_29 013 bdfcb61b78f4cc0c03c88f275de1e109fe94581a124dae604f1113dbb66691b7"
  "61_01 061 1c3b16c56e45d621b697ee08012ed2074f964c3953c3c11e1b739250b244c1a1"
)

say() {
  printf '%s\n' "$*"
}

stop() {
  say "멈춤: $*"
  exit 1
}

is_the_right_file() {   # is_the_right_file <파일> <sha256>
  [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d ' ' -f 1)" = "$2" ]
}

command -v curl >/dev/null || stop "curl이 없습니다."
mkdir -p "$folder_of_the_motions" || stop "폴더를 만들지 못했습니다: $folder_of_the_motions"
for motion in "${motions[@]}"; do
  read -r name folder sha256 <<<"$motion"
  file="$folder_of_the_motions/$name.bvh"
  if is_the_right_file "$file" "$sha256"; then
    say "이미 있습니다(받지 않음): $name.bvh"
    continue
  fi
  curl -fsSL --retry 3 -o "$file" "$address_of_the_motions/$folder/$name.bvh" || stop "$name.bvh를 받지 못했습니다."
  is_the_right_file "$file" "$sha256" || stop "$name.bvh가 적어 둔 파일과 다릅니다(sha256)."
  say "받았습니다: $name.bvh"
done
