#!/usr/bin/env bash
# 시뮬레이션의 팔과 정책을 모두 켜고, 정책이 블록을 집는 도중에 고장을 내며 기록한 뒤, 모두 끈다.
#
#   bash teleop_eval/ros2/try_the_faults.sh <결과를 둘 폴더> <student.pt> <고장마다의 횟수> [try_the_faults.py의 인자...]
#
# 폴더에 남는 것: faults.csv(고장마다), faults.txt(요약과 판정), recording/(MCAP), launch.txt(노드들이 낸 글).
set -euo pipefail

if [ "$#" -lt 3 ]; then
  sed -n '2,7p' "${BASH_SOURCE[0]}" >&2
  exit 1
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/run_behind.sh"
mkdir -p "$1"
folder="$(cd "$1" && pwd)"
policy="$(realpath "$2")"
times="$3"
shift 3

start_behind "$folder/launch.txt" ros2 launch so101_bringup arm.launch.py policy:="$policy"
start_behind "$folder/recorder.txt" ros2 launch so101_bringup record.launch.py output:="$folder/recording" \
  with_pictures:="${SO101_RECORDS_PICTURES:-false}"
bash "$here/run.sh" ros2 run so101_nodes try_the_faults.py --ros-args -p times:="$times" -p folder:="$folder" "$@"
