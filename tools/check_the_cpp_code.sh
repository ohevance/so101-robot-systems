#!/usr/bin/env bash
# ROS 없이 빌드하는 C++ 코드(장면의 링과 모터 버스)의 검사를 모두 돌린다. CI의 cpp 작업이 같은 명령을 한 단계씩 부른다.
# ROS 2의 꾸러미는 tools/check_the_ros2_code.sh가 본다. 서식만은 여기서 함께 본다.
#
#   bash tools/check_the_cpp_code.sh                 차례로 모두
#   bash tools/check_the_cpp_code.sh <단계의 이름>   하나만: format, tests, static-checks, address-and-undefined, thread, python
#
# 먼저 pip install -e ".[cpp,dev]"로 도구를 설치한다. 컴파일러(g++)는 따로 있어야 한다.
set -euo pipefail

repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ring="$repository/teleop_eval/picture_ring"
bus="$repository/teleop_eval/motor_bus"

# 폴더 아래의 파일을 이름의 꼴로 찾는다. 빌드한 것이 있는 폴더는 건너뛴다.
files_in() {
  local folder="$1"
  shift
  find "$folder" -name build -prune -o -type f \( "$@" \) -print
}

# 서식: 고칠 것이 있으면 어디인지 찍고 실패한다.
check_the_format() {
  local every_kind=(-name '*.cpp' -o -name '*.hpp' -o -name '*.h')
  files_in "$repository/teleop_eval" "${every_kind[@]}" | xargs clang-format --dry-run -Werror
  echo "서식: $(files_in "$repository/teleop_eval" "${every_kind[@]}" | wc -l)개 파일이 맞음"
}

# 빌드(경고는 모두 오류)와 테스트. TSan은 메모리의 자리를 섞는 기능(ASLR)과 부딪칠 수 있어 끄고 돌린다(setarch -R).
build_and_test() {
  local preset="$1"
  for folder in "$ring" "$bus"; do
    cd "$folder"
    cmake --preset "$preset"
    cmake --build --preset "$preset"
    setarch "$(uname -m)" -R ctest --preset "$preset" --parallel "$(nproc)"
  done
}

# 정적 검사: 컴파일하지 않고 코드를 읽어 찾는다. 파일마다 따로 돌므로 코어 수만큼 함께 돌린다.
check_without_running() {
  for folder in "$ring" "$bus"; do
    cd "$folder"
    cmake --preset development
    # 파일마다 "N warnings generated"를 찍는다. 시스템 헤더의 것까지 센 수라 지적의 수가 아니다. 그 줄만 뺀다.
    files_in "$folder" -name '*.cpp' \
      | xargs --max-procs="$(nproc)" --max-args=1 clang-tidy -p build/development --quiet \
        2> >(grep -v 'warnings generated' >&2 || true)
    echo "정적 검사: $(basename "$folder")의 $(files_in "$folder" -name '*.cpp' | wc -l)개 파일에 지적 없음"
  done
}

# Python에서 부르는 부분과, 두 프로세스가 장면을 주고받는 프로그램. 라이브러리가 없으면 건너뛰지 않고 실패하게 한다.
test_from_python() {
  for folder in "$ring" "$bus"; do
    cd "$folder"
    cmake --preset release
    cmake --build --preset release
  done
  cd "$repository"
  PICTURE_RING_BUILD="$ring/build/release" MOTOR_BUS_BUILD="$bus/build/release" python -m pytest \
    tests/test_shared_pictures.py tests/test_passing_of_pictures.py tests/test_stand_in_motors.py
}

do_the_step() {
  case "$1" in
    format) check_the_format ;;
    tests) build_and_test development ;;
    static-checks) check_without_running ;;
    address-and-undefined | thread) build_and_test "$1" ;;
    python) test_from_python ;;
    *)
      echo "모르는 단계: $1" >&2
      exit 1
      ;;
  esac
}

if [ "$#" -gt 0 ]; then
  do_the_step "$1"
else
  for step in format tests static-checks address-and-undefined thread python; do
    echo "== $step"
    ( do_the_step "$step" )
  done
fi
