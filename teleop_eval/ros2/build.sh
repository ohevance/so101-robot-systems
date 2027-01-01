#!/usr/bin/env bash
# 모터 버스의 C++ 라이브러리와 ROS 2의 꾸러미들을 colcon으로 빌드한다. 결과는 저장소 밖(~/.so101_ros2/workspace)에 둔다.
# 저장소의 사본이 둘이면 빌드한 것이 섞이지 않게 SO101_ROS2_WORKSPACE로 폴더를 따로 준다.
#
#   bash teleop_eval/ros2/build.sh                                    모두
#   bash teleop_eval/ros2/build.sh --packages-select so101_nodes      하나만(colcon의 인자를 그대로 준다)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="${SO101_ROS2_WORKSPACE:-${SO101_ROS2_FOLDER:-$HOME/.so101_ros2}/workspace}"

# C++ 파일 하나를 컴파일하는 데 메모리가 1.4GB까지 든다. 코어는 많고 메모리는 적은 PC에서 모자라지 않게, 지금 쓸 수 있는
# 메모리에 맞춰 함께 컴파일하는 수를 정하고 꾸러미를 하나씩 빌드한다.
megabytes_for_one_file=1500
free_megabytes="$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)"
files_at_once=$((free_megabytes / megabytes_for_one_file))
if [ "$files_at_once" -gt "$(nproc)" ]; then
  files_at_once="$(nproc)"
fi
if [ "$files_at_once" -lt 1 ]; then
  files_at_once=1
fi
echo "함께 컴파일하는 파일: ${files_at_once}개(코어 $(nproc)개, 쓸 수 있는 메모리 ${free_megabytes}MB)"
# colcon은 MAKEFLAGS에 -j가 있으면 스스로 정하지 않는다. 그러면 cmake가 CMAKE_BUILD_PARALLEL_LEVEL을 ninja에 넘긴다.
export MAKEFLAGS="-j$files_at_once" CMAKE_BUILD_PARALLEL_LEVEL="$files_at_once"

mkdir -p "$workspace"
cd "$workspace"
exec bash "$here/run.sh" colcon --log-base log build --executor sequential --base-paths "$here/../motor_bus" "$here" \
  --cmake-args -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -Wno-author -Wno-deprecated "$@"
