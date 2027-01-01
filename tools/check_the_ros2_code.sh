#!/usr/bin/env bash
# ROS 2의 꾸러미(teleop_eval/ros2)를 빌드하고 시험한다. CI의 ros2 작업이 같은 명령을 한 단계씩 부른다.
#
#   bash tools/check_the_ros2_code.sh                 차례로 모두
#   bash tools/check_the_ros2_code.sh <단계의 이름>   하나만: build, static-checks, tests, recording, arm
#
# 먼저 두 가지를 해 둔다.
#   bash teleop_eval/ros2/set_up.sh                          ROS 2 Jazzy를 한 폴더에 설치한다
#   bash reinforcement_learning/fetch_so101_model.sh         로봇 모델을 받는다
# static-checks에는 clang-tidy도 있어야 한다: pip install -e ".[cpp]"
set -euo pipefail

repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
packages="$repository/teleop_eval/ros2"
folder="${SO101_ROS2_FOLDER:-$HOME/.so101_ros2}"
workspace="${SO101_ROS2_WORKSPACE:-$folder/workspace}"

# C++로 쓴 꾸러미들.
packages_in_cpp=(so101_controllers so101_hardware so101_supervisor so101_task)

in_ros() {
  bash "$packages/run.sh" "$@"
}

# 경고는 모두 오류다.
build_the_packages() {
  bash "$packages/build.sh"
}

# 정적 검사. 컴파일한 명령에는 ROS 2를 설치한 폴더의 헤더가 빠져 있어(conda의 컴파일러가 스스로 찾는다) 따로 알려 준다.
check_without_running() {
  for package in "${packages_in_cpp[@]}"; do
    find "$packages/$package" -name '*.cpp' -print0 \
      | xargs --null --max-procs="$(nproc)" --max-args=1 clang-tidy -p "$workspace/build/$package" --quiet \
        --extra-arg="-isystem$folder/root/envs/so101/include" \
        2> >(grep -v 'warnings generated' >&2 || true)
    echo "정적 검사: $package의 $(find "$packages/$package" -name '*.cpp' | wc -l)개 파일에 지적 없음"
  done
}

# 판단만 하는 부분(제어기, 감독, 행동 트리)과 드라이버의 시험(googletest), 시뮬레이션의 세계를 실제 시간으로 돌리는
# 시험(pytest).
test_the_parts() {
  cd "$workspace"
  # 실패해도 바로 끝내지 않는다. 어느 시험이 왜 실패했는지는 다음 줄이 찍고, 실패가 있으면 그 줄도 실패한다.
  in_ros colcon --log-base log test --base-paths "$packages" --packages-select "${packages_in_cpp[@]}"
  in_ros colcon test-result --verbose
  cd "$repository"
  in_ros python -m pytest tests/test_stand_in_motors.py tests/test_arm_in_real_time.py tests/test_time_the_publishing.py
}

# 저장소에 넣어 둔 기록을 검사하고, 같은 것을 보여 주며 정책이 다시 판단하게 해 그때와 견준다.
decide_again() {
  local recording="$repository/teleop_eval/baseline_of_the_running_arm"
  in_ros ros2 run so101_nodes check_the_recording.py --recording "$recording"
  in_ros ros2 run so101_nodes replay_the_decisions.py --recording "$recording" \
    --policy "$repository/results/2026-12-29/pick_student/students/both_seed_1/student.pt" --largest-difference 1e-6
}

# 모두 켜고 블록을 상자에 넣는지, 고장이 나면 멈추고 되살아나는지 본다(launch_testing). 2분쯤 걸린다.
test_the_whole_arm() {
  cd "$workspace"
  in_ros colcon --log-base log test --base-paths "$packages" --packages-select so101_bringup \
    --event-handlers console_direct+ --return-code-on-test-failure
}

do_the_step() {
  case "$1" in
    build) build_the_packages ;;
    static-checks) check_without_running ;;
    tests) test_the_parts ;;
    recording) decide_again ;;
    arm) test_the_whole_arm ;;
    *)
      echo "모르는 단계: $1" >&2
      exit 1
      ;;
  esac
}

if [ "$#" -gt 0 ]; then
  do_the_step "$1"
else
  for step in build static-checks tests recording arm; do
    echo "== $step"
    ( do_the_step "$step" )
  done
fi
