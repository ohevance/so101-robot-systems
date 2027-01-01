#!/usr/bin/env bash
# 시뮬레이션의 팔과 정책을 모두 켜고, 여러 번 시험하며 기록한 뒤, 모두 끈다.
#
#   bash teleop_eval/ros2/measure_the_running_arm.sh <결과를 둘 폴더> <student.pt> <자리마다의 횟수> [launch의 인자...]
#
#   예: 지연을 모르는 정책으로   ... /tmp/before results/.../student.pt 10 looks_ahead:=false
#       앞을 내다보는 정책으로   ... /tmp/after  results/.../student.pt 10
#
# 폴더에 남는 것: trials.csv(시도마다), pictures_to_motors.csv(목표마다의 지연), stops.csv(멈추기까지), summary.txt(판정),
#   recording/(MCAP), launch.txt(노드들이 낸 글). 재는 동안에는 무거운 일을 함께 돌리지 않는다.
# 카메라의 장면까지 기록하려면 앞에 SO101_RECORDS_PICTURES=true를 붙인다. 판단을 다시 해 볼 때 든다.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  sed -n '2,8p' "${BASH_SOURCE[0]}" >&2
  exit 1
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/run_behind.sh"
mkdir -p "$1"
folder="$(cd "$1" && pwd)"
policy="$(realpath "$2")"
trials_on_each_place="$3"
shift 3

start_behind "$folder/launch.txt" ros2 launch so101_bringup arm.launch.py policy:="$policy" "$@"
start_behind "$folder/recorder.txt" ros2 launch so101_bringup record.launch.py output:="$folder/recording" \
  with_pictures:="${SO101_RECORDS_PICTURES:-false}"
bash "$here/run.sh" ros2 run so101_nodes run_the_trials.py --ros-args \
  -p trials_on_each_place:="$trials_on_each_place" -p folder:="$folder"
stop_the_last_one
bash "$here/run.sh" ros2 run so101_nodes time_the_stops.py --ros-args -p folder:="$folder"
