#!/usr/bin/env bash
# LEAP 손의 MuJoCo 모델(MJCF)을, 정해 둔 커밋 그대로 받는다. 받는 곳은 둘이다.
#
#   MuJoCo Playground(0.2.0): 손의 모델 파일. 정육면체 돌리기 과제에 맞춰 충돌 모양을 상자로 만든 것이다.
#   MuJoCo Menagerie: 손의 겉모습(메시). 영상을 만들 때만 쓴다.
#
# 저장소 전체가 아니라 쓰는 폴더만 받는다(sparse checkout). 받은 뒤 모델 파일의 sha256을 기록해 둔 값과 견주어,
# 다른 파일이 들어오면 멈춘다. 받은 폴더는 이 스크립트 옆의 external/ 아래에 두고 저장소에는 넣지 않는다(.gitignore).
#
# 사용:  bash fetch_leap_hand_model.sh
set -u

folder_of_this_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
folder_of_the_hand="$folder_of_this_script/external/leap_hand"

address_of_playground="https://github.com/google-deepmind/mujoco_playground.git"
commit_of_playground="124a73fa3303f75a62f8fe04d329b829ed0ebdfb"
folder_in_playground="mujoco_playground/_src/manipulation/leap_hand/xmls"
sha256_of_the_model_file="335cb3e2906067f02b49d62753e38a55dc4059f090c5adb9c8a62826749782a1"

address_of_menagerie="https://github.com/google-deepmind/mujoco_menagerie.git"
commit_of_menagerie="0b8773ab17a2472e819ac366cd9f73d4df352435"
folder_in_menagerie="leap_hand/assets"

model_file="$folder_of_the_hand/playground/$folder_in_playground/leap_rh_mjx.xml"
folder_of_the_looks="$folder_of_the_hand/menagerie/$folder_in_menagerie"

say() {
  printf '%s\n' "$*"
}

stop() {
  say "멈춤: $*"
  exit 1
}

sha256_of_the_model_file_on_this_pc() {
  sha256sum "$model_file" 2>/dev/null | cut -d ' ' -f 1
}

# 인자: 받을 곳, 주소, 커밋, 저장소 안의 폴더
fetch_one_folder() {
  local clone="$1" address="$2" commit="$3" folder="$4"
  mkdir -p "$clone" || stop "폴더를 만들지 못했습니다: $clone"
  if [ ! -d "$clone/.git" ]; then
    git init --quiet "$clone" || stop "git init이 실패했습니다."
    git -C "$clone" remote add origin "$address" || stop "원격 저장소를 등록하지 못했습니다."
  fi
  git -C "$clone" sparse-checkout set --no-cone "/$folder/" || stop "받을 폴더를 정하지 못했습니다(sparse-checkout)."
  git -C "$clone" fetch --quiet --depth 1 --filter=blob:none origin "$commit" \
    || stop "정해 둔 커밋을 받지 못했습니다. 네트워크를 확인하세요: $address"
  git -C "$clone" checkout --quiet FETCH_HEAD || stop "받은 커밋을 펼치지 못했습니다: $address"
}

if [ -d "$folder_of_the_looks" ] && [ "$(sha256_of_the_model_file_on_this_pc)" = "$sha256_of_the_model_file" ]; then
  say "모델이 이미 있습니다(받지 않음): $model_file"
  exit 0
fi

command -v git >/dev/null || stop "git이 없습니다."
command -v sha256sum >/dev/null || stop "sha256sum이 없습니다."

fetch_one_folder "$folder_of_the_hand/playground" "$address_of_playground" "$commit_of_playground" "$folder_in_playground"
fetch_one_folder "$folder_of_the_hand/menagerie" "$address_of_menagerie" "$commit_of_menagerie" "$folder_in_menagerie"

[ -f "$model_file" ] || stop "받은 폴더에 leap_rh_mjx.xml이 없습니다."
[ -d "$folder_of_the_looks" ] || stop "받은 폴더에 겉모습(leap_hand/assets)이 없습니다."
[ "$(sha256_of_the_model_file_on_this_pc)" = "$sha256_of_the_model_file" ] \
  || stop "받은 leap_rh_mjx.xml의 sha256이 기록해 둔 값과 다릅니다."

say "모델을 받았습니다: $model_file"
say "  Playground의 커밋: ${commit_of_playground:0:7}, Menagerie의 커밋: ${commit_of_menagerie:0:7}, sha256 일치"
