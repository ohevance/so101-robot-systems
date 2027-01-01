#!/usr/bin/env bash
# ROS 2 Jazzy와 빌드 도구를 한 폴더 안에 설치한다. 시스템은 건드리지 않고 sudo도 쓰지 않는다. 폴더를 지우면 모두 없어진다.
#
#   bash teleop_eval/ros2/set_up.sh
#
# 폴더는 ~/.so101_ros2다. 다른 곳에 두려면 SO101_ROS2_FOLDER에 적는다. 받는 양은 약 1GB, 설치한 크기는 약 4.7GB다.
# 이미 설치한 것이 지금의 목록과 같으면 아무것도 하지 않는다.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
folder="${SO101_ROS2_FOLDER:-$HOME/.so101_ros2}"
lists=("$here/environment/linux-64.lock" "$here/environment/packages_of_python.txt")

# 설치하는 도구. 한 파일로 된 프로그램이고 conda의 꾸러미를 받아 푼다.
address_of_micromamba="https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64"
sha256_of_micromamba="73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d"

export MAMBA_ROOT_PREFIX="$folder/root"
micromamba="$folder/micromamba"
file_of_what_is_installed="$folder/installed.sha256"

refuse_another_kind_of_pc() {
  if [ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]; then
    echo "linux-64.lock은 x86_64 리눅스의 것이다. 이 PC는 $(uname -s)-$(uname -m)이다. wanted_packages.yml을 쓴다." >&2
    exit 1
  fi
}

sum_of_the_lists() {
  cat "${lists[@]}" | sha256sum | cut -d ' ' -f 1
}

is_already_installed() {
  [ -f "$file_of_what_is_installed" ] && [ "$(cat "$file_of_what_is_installed")" = "$(sum_of_the_lists)" ]
}

fetch_micromamba() {
  if [ -x "$micromamba" ]; then
    return
  fi
  curl --fail --silent --show-error --location --output "$micromamba.part" "$address_of_micromamba"
  echo "$sha256_of_micromamba  $micromamba.part" | sha256sum --check --quiet
  chmod +x "$micromamba.part"
  mv "$micromamba.part" "$micromamba"
}

install_the_packages() {
  "$micromamba" create --yes --quiet --name so101 --file "$here/environment/linux-64.lock"
  "$micromamba" run --name so101 python -m pip install --quiet --no-deps --requirement \
    "$here/environment/packages_of_python.txt"
  # 받은 압축 파일은 풀고 나면 쓰지 않는다.
  "$micromamba" clean --yes --quiet --tarballs
}

refuse_another_kind_of_pc
if is_already_installed; then
  echo "이미 설치되어 있다: $folder"
  exit 0
fi
mkdir -p "$folder"
fetch_micromamba
echo "ROS 2 Jazzy를 $folder 에 설치한다. 인터넷의 빠르기에 따라 5분에서 20분이 걸린다."
install_the_packages
sum_of_the_lists > "$file_of_what_is_installed"
echo "설치했다: $folder ($(du -sh "$folder" | cut -f 1))"
