#!/usr/bin/env bash
# SO-101의 MuJoCo 모델(MJCF)을 MuJoCo Menagerie에서, 정해 둔 커밋으로 내려받는다.
#
# 저장소 전체가 아니라 robotstudio_so101 폴더 하나만 내려받는다(sparse checkout).
# 내려받은 뒤 so101.xml의 sha256을 기록해 둔 값과 비교하고, 다르면 멈춘다.
# 내려받은 폴더는 이 스크립트와 같은 폴더의 external/에 두고 저장소에는 넣지 않는다(.gitignore).
#
# 실행:  bash fetch_so101_model.sh
set -u

script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

menagerie_url="https://github.com/google-deepmind/mujoco_menagerie.git"
menagerie_commit="0b8773ab17a2472e819ac366cd9f73d4df352435"
menagerie_model_directory="robotstudio_so101"
expected_model_sha256="982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805"

menagerie_clone="$script_directory/external/mujoco_menagerie"
model_directory="$menagerie_clone/$menagerie_model_directory"
model_file="$model_directory/so101.xml"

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

if [ -f "$model_file" ] && [ "$(compute_model_sha256)" = "$expected_model_sha256" ]; then
  print_line "모델이 이미 있습니다(내려받지 않음): $model_file"
  exit 0
fi

command -v git >/dev/null || stop_with_message "git이 없습니다."
command -v sha256sum >/dev/null || stop_with_message "sha256sum이 없습니다."

mkdir -p "$menagerie_clone" || stop_with_message "폴더를 만들지 못했습니다: $menagerie_clone"
if [ ! -d "$menagerie_clone/.git" ]; then
  git init --quiet "$menagerie_clone" || stop_with_message "git init이 실패했습니다."
  git -C "$menagerie_clone" remote add origin "$menagerie_url" || stop_with_message "원격 저장소를 등록하지 못했습니다."
fi

git -C "$menagerie_clone" sparse-checkout set --no-cone "/$menagerie_model_directory/" \
  || stop_with_message "내려받을 폴더를 정하지 못했습니다(sparse-checkout)."
git -C "$menagerie_clone" fetch --quiet --depth 1 --filter=blob:none origin "$menagerie_commit" \
  || stop_with_message "정해 둔 커밋을 내려받지 못했습니다. 네트워크를 확인하세요."
git -C "$menagerie_clone" checkout --quiet FETCH_HEAD || stop_with_message "내려받은 커밋의 파일을 꺼내지 못했습니다."

[ -f "$model_file" ] || stop_with_message "내려받은 폴더에 so101.xml이 없습니다."
[ "$(compute_model_sha256)" = "$expected_model_sha256" ] \
  || stop_with_message "내려받은 so101.xml의 sha256이 기록해 둔 값과 다릅니다."

print_line "모델을 내려받았습니다: $model_file"
print_line "  커밋: ${menagerie_commit:0:7}, 크기: $(du -sh "$model_directory" | cut -f 1), sha256 일치"
