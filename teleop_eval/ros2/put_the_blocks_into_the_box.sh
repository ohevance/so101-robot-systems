#!/usr/bin/env bash
# 시뮬레이션의 팔과 정책을 모두 켜고, 행동 트리로 블록을 하나씩 상자에 넣으며 기록한 뒤, 모두 끈다.
#
#   bash teleop_eval/ros2/put_the_blocks_into_the_box.sh <결과를 둘 폴더> <student.pt> <블록 수> [launch의 인자...]
#
# 두 블록에 한 번씩 첫 시도의 도중에 고장을 내려면 앞에 SO101_BREAKS_SOMETHING=true를 붙인다.
# 폴더에 남는 것: blocks.csv(블록마다), broken.csv(낸 고장), summary.txt(판정), recording/(MCAP), launch.txt(노드들이 낸 글).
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
blocks="$3"
shift 3

bash "$here/run.sh" python "$here/../places_for_the_blocks.py" --blocks "$blocks" --table "$folder/places.csv"
start_behind "$folder/launch.txt" ros2 launch so101_bringup arm.launch.py policy:="$policy" "$@"
start_behind "$folder/recorder.txt" ros2 launch so101_bringup record.launch.py output:="$folder/recording" \
  with_pictures:="${SO101_RECORDS_PICTURES:-false}"
if [ "${SO101_BREAKS_SOMETHING:-false}" = true ]; then
  start_behind "$folder/breaker.txt" ros2 run so101_nodes break_something_now_and_then.py --ros-args \
    -p folder:="$folder"
fi
bash "$here/run.sh" ros2 run so101_task put_the_blocks_into_the_box --ros-args \
  -p blocks:="$blocks" -p places:="$folder/places.csv" -p table:="$folder/blocks.csv"
bash "$here/run.sh" python "$here/../outcomes_of_the_blocks.py" "$folder"
