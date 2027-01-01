#!/usr/bin/env bash
# 명령을 뒤에서 돌리고 끝에 모두 끄는 함수들. 다른 스크립트가 source로 불러 쓴다. here에 이 폴더가 적혀 있어야 한다.
groups_that_run=()

# 새 프로세스 묶음에서 뒤로 돌린다. 끌 때 묶음 전체에 Ctrl+C와 같은 신호를 보내, 노드들이 스스로 정리하고 끝나게 한다.
start_behind() {
  local screen="$1"
  shift
  setsid bash "$here/run.sh" "$@" > "$screen" 2>&1 < /dev/null &
  groups_that_run+=("$!")
}

stop_the_last_one() {
  local group="${groups_that_run[-1]}"
  unset 'groups_that_run[-1]'
  kill -INT -- "-$group" 2>/dev/null || true
  for _ in $(seq 100); do
    pgrep -g "$group" > /dev/null || return 0
    sleep 0.1
  done
  kill -KILL -- "-$group" 2>/dev/null || true
}

stop_everything() {
  while [ "${#groups_that_run[@]}" -gt 0 ]; do
    stop_the_last_one
  done
}
trap stop_everything EXIT
