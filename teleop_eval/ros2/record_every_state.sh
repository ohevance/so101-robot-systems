#!/usr/bin/env bash
# 켜지는 때부터 기록하며 시스템이 다섯 상태를 모두 지나게 하고, 모두 끈다. 카메라의 그림도 기록한다.
#
#   bash teleop_eval/ros2/record_every_state.sh <결과를 둘 폴더> <student.pt>
#
# 폴더에 남는 것: recording/(MCAP), launch.txt(노드들이 낸 글). 30초쯤 걸린다.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  sed -n '2,6p' "${BASH_SOURCE[0]}" >&2
  exit 1
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/run_behind.sh"
mkdir -p "$1"
folder="$(cd "$1" && pwd)"
policy="$(realpath "$2")"

start_behind "$folder/recorder.txt" ros2 launch so101_bringup record.launch.py output:="$folder/recording"
# 기록하는 쪽이 먼저 기다리고 있어야 켜지는 동안의 소식이 남는다.
until grep -q 'Listening for topics' "$folder/recorder.txt"; do
  sleep 0.2
done
start_behind "$folder/launch.txt" ros2 launch so101_bringup arm.launch.py policy:="$policy"
bash "$here/run.sh" ros2 run so101_nodes go_through_every_state.py
