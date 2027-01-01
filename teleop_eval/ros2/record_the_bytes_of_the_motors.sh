#!/usr/bin/env bash
# 드라이버와 모터 사이를 지나는 바이트를 적으며, 정책이 블록을 집는 도중에 모터 하나를 1초 조용하게 한다.
#
#   bash teleop_eval/ros2/record_the_bytes_of_the_motors.sh <결과를 둘 폴더> <student.pt>
#
# 폴더에 남는 것: recording/(MCAP), bytes.npz(지나간 바이트), faults.csv, 노드들이 낸 글. 1분쯤 걸린다.
# 4번 모터의 답은 150개마다 하나를 깨뜨린다. 선에서 바이트가 깨지는 일을 흉내 낸 것이다.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  sed -n '2,7p' "${BASH_SOURCE[0]}" >&2
  exit 1
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/run_behind.sh"
mkdir -p "$1"
folder="$(cd "$1" && pwd)"
policy="$(realpath "$2")"
port_of_the_motors="$folder/port_of_the_motors"
port_of_the_driver="$folder/port_of_the_driver"
calibration="$here/so101_description/config/follower_calibration.json"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
start_behind "$folder/simulation.txt" ros2 run so101_nodes simulation_of_the_arm.py --ros-args \
  -p port:="$port_of_the_motors" -p calibration:="$calibration"
until [ -e "$port_of_the_motors" ]; do
  sleep 0.2
done
start_behind "$folder/bytes.txt" python "$here/../write_down_the_bytes_of_the_motors.py" \
  --port "$port_of_the_motors" --link "$port_of_the_driver" --output "$folder/bytes.npz" \
  --spoil-the-answers-of 4 --one-in 150
until [ -e "$port_of_the_driver" ]; do
  sleep 0.2
done
start_behind "$folder/recorder.txt" ros2 launch so101_bringup record.launch.py output:="$folder/recording"
start_behind "$folder/launch.txt" ros2 launch so101_bringup arm.launch.py is_simulated:=false \
  port:="$port_of_the_driver" policy:="$policy"
bash "$here/run.sh" ros2 run so101_nodes try_the_faults.py --ros-args \
  -p times:=1 -p faults:='[motor_falls_silent]' -p folder:="$folder"
