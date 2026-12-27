#!/usr/bin/env bash
# ALLEX의 MuJoCo 모델(MJCF)을 그 모델의 공개 저장소(아래의 주소)에서, 정해 둔 커밋 그대로 받는다.
#
# 받는 것은 저장소 전체가 아니라 mjcf, meshes 두 폴더와 라이선스 파일 둘이다(sparse checkout).
# 받은 뒤 ALLEX.xml의 sha256을 기록해 둔 값과 견주어, 다른 파일이 들어오면 멈춘다.
# 받은 폴더는 이 스크립트 옆의 external/ 아래에 두고 저장소에는 넣지 않는다(.gitignore).
# 메시 파일(meshes/)은 다시 나눠 줄 수 없다(받은 폴더의 MESHES-LICENSE). 그래서 쓰는 곳마다 이 스크립트로 직접 받는다.
#
# 사용:  bash fetch_allex_model.sh
set -u

folder_of_this_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

address_of_the_allex_model="https://github.com/wirobotics-rih/allex_model.git"
commit_of_the_allex_model="5e120529b106902898382fbd3eb9cec3188deaa2"
sha256_of_the_model_file="e9a722976b23a8777c328110bff3689174fd7ed4a7bce4cab3987f0e47e09c71"

clone_of_the_allex_model="$folder_of_this_script/external/allex_model"
model_file="$clone_of_the_allex_model/mjcf/ALLEX.xml"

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

if [ -f "$model_file" ] && [ "$(sha256_of_the_model_file_on_this_pc)" = "$sha256_of_the_model_file" ]; then
  say "모델이 이미 있습니다(받지 않음): $model_file"
  exit 0
fi

command -v git >/dev/null || stop "git이 없습니다."
command -v sha256sum >/dev/null || stop "sha256sum이 없습니다."

mkdir -p "$clone_of_the_allex_model" || stop "폴더를 만들지 못했습니다: $clone_of_the_allex_model"
if [ ! -d "$clone_of_the_allex_model/.git" ]; then
  git init --quiet "$clone_of_the_allex_model" || stop "git init이 실패했습니다."
  git -C "$clone_of_the_allex_model" remote add origin "$address_of_the_allex_model" \
    || stop "원격 저장소를 등록하지 못했습니다."
fi

git -C "$clone_of_the_allex_model" sparse-checkout set --no-cone "/mjcf/" "/meshes/" "/LICENSE" "/MESHES-LICENSE" \
  || stop "받을 폴더를 정하지 못했습니다(sparse-checkout)."
git -C "$clone_of_the_allex_model" fetch --quiet --depth 1 --filter=blob:none origin "$commit_of_the_allex_model" \
  || stop "정해 둔 커밋을 받지 못했습니다. 네트워크를 확인하세요."
git -C "$clone_of_the_allex_model" checkout --quiet FETCH_HEAD || stop "받은 커밋을 펼치지 못했습니다."

[ -f "$model_file" ] || stop "받은 폴더에 ALLEX.xml이 없습니다."
[ "$(sha256_of_the_model_file_on_this_pc)" = "$sha256_of_the_model_file" ] \
  || stop "받은 ALLEX.xml의 sha256이 기록해 둔 값과 다릅니다."

say "모델을 받았습니다: $model_file"
say "  커밋: ${commit_of_the_allex_model:0:7}, 크기: $(du -sh "$clone_of_the_allex_model" | cut -f 1), sha256 일치"
