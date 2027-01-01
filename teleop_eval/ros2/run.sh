#!/usr/bin/env bash
# set_up.sh로 설치한 ROS 2 안에서 명령을 돌린다. 빌드한 꾸러미가 있으면 함께 적용한다.
#
#   bash teleop_eval/ros2/run.sh ros2 topic list
#   bash teleop_eval/ros2/run.sh ros2 launch so101_bringup arm.launch.py policy:=<student.pt>
set -euo pipefail

folder="${SO101_ROS2_FOLDER:-$HOME/.so101_ros2}"
workspace="${SO101_ROS2_WORKSPACE:-$folder/workspace}"
export MAMBA_ROOT_PREFIX="$folder/root"
# 이 PC 안의 노드끼리만 이야기한다. 같은 공유기에 있는 다른 로봇의 토픽과 섞이지 않는다.
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
# ROS 2의 기본(Fast DDS)은 새 노드가 켜지거나 있던 노드가 죽을 때, 보내던 쪽을 0.33초에서 1.33초까지 세워 두는 일이
# 있다. 공유 메모리의 포트를 여는 동안 publish()가 기다린다. CycloneDDS는 그러지 않는다(결정 기록 0024).
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

if [ ! -x "$folder/micromamba" ]; then
  echo "ROS 2가 설치되어 있지 않다. 먼저 돌린다: bash teleop_eval/ros2/set_up.sh" >&2
  exit 1
fi
if [ "$#" -eq 0 ]; then
  echo "돌릴 명령을 적는다. 예: bash teleop_eval/ros2/run.sh ros2 topic list" >&2
  exit 1
fi

# 바깥 셸에 적용된 다른 Python과 다른 ROS는 버린다. 가상 환경(.venv)이 켜져 있으면 CMake가 그쪽의 Python을 골라 메시지의
# 코드가 컴파일되지 않고, 시스템에 설치한 ROS가 적용되어 있으면 두 ROS의 라이브러리가 섞인다.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH
# CMake는 Python3_ROOT_DIR이 가리키는 Python을 PATH의 것보다 먼저 고른다. GitHub의 actions/setup-python이 이 변수들을
# 넣는다. 그대로 두면 빌드는 되는데, launch 시험이 그 Python으로 돌다가 이 환경의 라이브러리를 찾지 못한다.
unset Python_ROOT_DIR Python2_ROOT_DIR Python3_ROOT_DIR PKG_CONFIG_PATH
exec "$folder/micromamba" run --name so101 bash -c '
  workspace="$1"
  shift
  if [ -f "$workspace/install/setup.bash" ]; then
    source "$workspace/install/setup.bash"
  fi
  exec "$@"
' run_in_ros "$workspace" "$@"
