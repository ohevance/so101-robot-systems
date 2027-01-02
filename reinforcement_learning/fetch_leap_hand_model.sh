#!/usr/bin/env bash
# LEAP 손의 MuJoCo 모델(MJCF)을, 정해 둔 커밋으로 내려받는다. 내려받는 저장소는 2개다.
#
#   MuJoCo Playground(0.2.0): 손의 모델 파일. 정육면체 돌리기 과제에 맞춰 충돌 도형이 상자로 되어 있다.
#   MuJoCo Menagerie: 손의 겉모양(메시). 영상을 만들 때만 쓴다.
#
# 저장소 전체가 아니라 필요한 폴더만 내려받는다(sparse checkout). 내려받은 뒤 모델 파일의 sha256을 기록해 둔 값과
# 비교하고, 다르면 멈춘다. 내려받은 폴더는 이 스크립트와 같은 폴더의 external/에 두고 저장소에는 넣지 않는다(.gitignore).
#
# 실행:  bash fetch_leap_hand_model.sh
set -u

script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hand_directory="$script_directory/external/leap_hand"

playground_url="https://github.com/google-deepmind/mujoco_playground.git"
playground_commit="124a73fa3303f75a62f8fe04d329b829ed0ebdfb"
playground_directory="mujoco_playground/_src/manipulation/leap_hand/xmls"
expected_model_sha256="335cb3e2906067f02b49d62753e38a55dc4059f090c5adb9c8a62826749782a1"

menagerie_url="https://github.com/google-deepmind/mujoco_menagerie.git"
menagerie_commit="0b8773ab17a2472e819ac366cd9f73d4df352435"
menagerie_directory="leap_hand/assets"

model_file="$hand_directory/playground/$playground_directory/leap_rh_mjx.xml"
visual_mesh_directory="$hand_directory/menagerie/$menagerie_directory"

print_line() {
  printf '%s\n' "$*"
}

stop_with_message() {
  print_line "멈춤: $*"
  exit 1
}

compute_model_sha256() {
  sha256sum "$model_file" 2>/dev/null | cut -d ' ' -f 1
}

# 인자: 내려받을 폴더, 주소, 커밋, 저장소 안의 폴더
fetch_one_folder() {
  local clone="$1" address="$2" commit="$3" folder="$4"
  mkdir -p "$clone" || stop_with_message "폴더를 만들지 못했습니다: $clone"
  if [ ! -d "$clone/.git" ]; then
    git init --quiet "$clone" || stop_with_message "git init이 실패했습니다."
    git -C "$clone" remote add origin "$address" || stop_with_message "원격 저장소를 등록하지 못했습니다."
  fi
  git -C "$clone" sparse-checkout set --no-cone "/$folder/" || stop_with_message "내려받을 폴더를 정하지 못했습니다(sparse-checkout)."
  git -C "$clone" fetch --quiet --depth 1 --filter=blob:none origin "$commit" \
    || stop_with_message "정해 둔 커밋을 내려받지 못했습니다. 네트워크를 확인하세요: $address"
  git -C "$clone" checkout --quiet FETCH_HEAD || stop_with_message "내려받은 커밋의 파일을 꺼내지 못했습니다: $address"
}

if [ -d "$visual_mesh_directory" ] && [ "$(compute_model_sha256)" = "$expected_model_sha256" ]; then
  print_line "모델이 이미 있습니다(내려받지 않음): $model_file"
  exit 0
fi

command -v git >/dev/null || stop_with_message "git이 없습니다."
command -v sha256sum >/dev/null || stop_with_message "sha256sum이 없습니다."

fetch_one_folder "$hand_directory/playground" "$playground_url" "$playground_commit" "$playground_directory"
fetch_one_folder "$hand_directory/menagerie" "$menagerie_url" "$menagerie_commit" "$menagerie_directory"

[ -f "$model_file" ] || stop_with_message "내려받은 폴더에 leap_rh_mjx.xml이 없습니다."
[ -d "$visual_mesh_directory" ] || stop_with_message "내려받은 폴더에 겉모양(leap_hand/assets)이 없습니다."
[ "$(compute_model_sha256)" = "$expected_model_sha256" ] \
  || stop_with_message "내려받은 leap_rh_mjx.xml의 sha256이 기록해 둔 값과 다릅니다."

print_line "모델을 내려받았습니다: $model_file"
print_line "  Playground의 커밋: ${playground_commit:0:7}, Menagerie의 커밋: ${menagerie_commit:0:7}, sha256 일치"
